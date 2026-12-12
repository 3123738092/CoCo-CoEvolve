"""Replay fixed TimesX candidates with one common noise seed per parent."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from coco_ts.model import normalize_history
from coco_ts.parsing import parse_forecast
from transformers import AutoTokenizer

from generate_judge_probe import frozen_forecaster
from grpo_online_sampler import adapter_hash
from run_coco import REVISIONS, checkpoint, read_lines, write_json


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def decode_group(row, group, tokenizer, history):
    trajectories, methods = [], []
    horizon = len(row['forecast_timestamps'])
    for index, item in enumerate(group['trajectories']):
        completion = tokenizer.decode(item['tokens'], skip_special_tokens=True)
        values, info = parse_forecast(completion, horizon, index, history)
        if not np.isfinite(values).all():
            values = [float(history[-1])] * horizon
            info['method'] = 'nonfinite_fallback'
        trajectories.append(values)
        methods.append(info['method'])
    return np.asarray(trajectories, dtype=np.float64), methods


@torch.inference_mode()
def replay_window(row, group, tokenizer, models):
    history, mean, std, reconstructed = normalize_history(row['history'])
    scale = std if std > 0 else 1.
    trajectories, methods = decode_group(row, group, tokenizer, reconstructed)
    if trajectories.shape != (8, 12):
        raise ValueError(f"Unexpected trajectory shape for {row['id']}")
    seed = int(sha256(row['id'].encode()).hexdigest()[:7], 16)
    forecasts = {f'{judge}_{mode}': [] for judge in models
                 for mode in ('single_m', 'ensemble_m', 'ensemble_mc')}
    medians, variances = [], []
    for candidate in trajectories[:4]:
        ensemble = np.vstack((candidate, trajectories[4:]))
        median = np.median(ensemble, axis=0)
        variance = np.var(ensemble, axis=0).astype(np.float32)
        medians.append(median.tolist())
        variances.append(variance.tolist())
        for mode, center, spread in (('single_m', candidate, None),
                                     ('ensemble_m', median, None),
                                     ('ensemble_mc', median, variance)):
            normalized = ((center - mean) / (scale + 1e-8)).astype(np.float32)
            for judge, model in models.items():
                result = model.predict_from_covariates(
                    history[None], normalized[None], None if spread is None else spread[None],
                    [scale], seed=seed, use_confidence=spread is not None,
                )[0]
                forecasts[f'{judge}_{mode}'].append((result * scale + mean).tolist())
    return dict(id=row['id'], series=row['series'], source=row['id'].split('/')[0],
                first_target_day=row['first_target_day'], last_target_day=row['last_target_day'],
                history_std=std, parse_methods=methods, candidate=trajectories[:4].tolist(),
                ensemble_median=medians, ensemble_variance=variances, **forecasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'roles', 'manifest', 'candidates', 'fitted', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_bytes())
    if manifest['validation_roles_sha256'] != digest(args.roles):
        raise ValueError('Frozen selection differs from validation roles')
    if manifest['inputs_sha256'] != digest(args.inputs):
        raise ValueError('Frozen selection differs from input dataset')
    roles = {r['id']: r['role'] for r in json.loads(args.roles.read_bytes())['rows']}
    ids = manifest['ids']
    if len(set(ids)) != len(ids) or any(roles.get(i) != 'dev' for i in ids):
        raise ValueError('Only distinct declared development parents are allowed')
    wanted = set(ids)
    rows = {r['id']: r for r in read_lines(args.inputs) if r['id'] in wanted}
    candidate_digest = digest(args.candidates)
    if manifest.get('candidates_sha256', candidate_digest) != candidate_digest:
        raise ValueError('Candidates differ from the frozen packet')
    answer = json.loads(args.candidates.read_bytes())['response']
    groups = {r['id']: r for r in answer['groups']}
    if set(rows) != wanted or set(groups) != wanted or len(groups) != len(answer['groups']):
        raise ValueError('Frozen candidates or inputs do not match the selected parents')
    if answer['adapter_sha256'] != manifest['reasoner_adapter_sha256']:
        raise ValueError('Candidates belong to another reasoner')
    fitted_hash = adapter_hash(args.fitted)
    if fitted_hash != manifest['f1_adapter_sha256']:
        raise ValueError('F1 weight digest differs from the frozen manifest')
    published = checkpoint('chronos_adapter')
    tokenizer = AutoTokenizer.from_pretrained(checkpoint('llm_base'), local_files_only=True)
    models = dict(f0=frozen_forecaster(args.device), f1=frozen_forecaster(args.device, args.fitted),
                  published=frozen_forecaster(args.device, published))
    packet = args.out / 'predictions.jsonl'
    with packet.with_suffix('.tmp').open('w', encoding='utf-8') as stream:
        for index, identity in enumerate(ids, 1):
            result = replay_window(rows[identity], groups[identity], tokenizer, models)
            stream.write(json.dumps(result, allow_nan=False) + '\n')
            if index % 8 == 0 or index == len(ids):
                print(f'Predicted {index}/{len(ids)}', flush=True)
    packet.with_suffix('.tmp').replace(packet)
    write_json(args.out / 'predictions_seal.json', dict(
        sha256=digest(packet), candidates_sha256=candidate_digest, manifest_sha256=digest(args.manifest),
        code_sha256=digest(Path(__file__)), f1_adapter_sha256=fitted_hash,
        published_adapter_sha256=adapter_hash(published), base_revision=REVISIONS['chronos_revision'],
        count=len(ids),
    ))


if __name__ == '__main__':
    main()
