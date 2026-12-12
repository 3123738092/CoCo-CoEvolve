"""Run the frozen four-condition TimesX evidence probe without loading targets."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from coco_ts.model import covariate_frames, normalize_history
from transformers import AutoTokenizer

from generate_judge_probe import frozen_forecaster
from grpo_online_sampler import adapter_hash
from grpo_timesx import OnlineSampler
from replay_judge_interface import decode_group, digest
from run_coco import REVISIONS, checkpoint, read_lines, write_json


def sample(args, manifest, prompts, reasoner):
    request = dict(policy_step=20, adapter=str(args.reasoner.resolve()), adapter_sha256=reasoner,
                   max_tokens=manifest['max_tokens'], group_size=manifest['group_size'], prompts=prompts)
    path = args.out / 'candidates.json'
    if path.exists():
        cached = json.loads(path.read_bytes())
        if cached['request'] != request:
            raise ValueError('Cached rollouts are bound to a different probe')
        response = cached['response']
    else:
        settings = SimpleNamespace(sampler_gpu=args.gpu, sampler_python=args.sampler_python,
                                   sampler_memory_utilization=.42)
        with OnlineSampler(settings, checkpoint('llm_base')) as worker:
            worker.send(request)
            response = worker.receive()
        if response['adapter_sha256'] != reasoner or response['policy_step'] != 20:
            raise ValueError('Sampler returned a mismatched adapter')
        print(f"Completed sampling {len(response['groups'])} groups", flush=True)
        write_json(path, dict(request=request, response=response))
    groups = response['groups']
    for prompt, group in zip(prompts, groups, strict=True):
        if prompt['id'] != group['id'] or len(group['trajectories']) != manifest['group_size']:
            raise ValueError('Partially sampled or reordered candidate groups')
    return groups


def chronos_input(history, normalized, spread, scale, seed):
    context, future = covariate_frames(history[None], normalized[None],
                                       None if spread is None else spread[None], [scale],
                                       seed=seed, use_confidence=spread is not None)
    past = {'llm_cov': context['llm_cov'].to_numpy()}
    known = {'llm_cov': future['llm_cov'].to_numpy()}
    if spread is not None:
        past['confidence'] = context['confidence'].to_numpy()
        known['confidence'] = future['confidence'].to_numpy()
    return dict(target=context['target'].to_numpy(), past_covariates=past, future_covariates=known)


def assert_same_m(a, b):
    np.testing.assert_array_equal(a['target'], b['target'])
    for key in ('past_covariates', 'future_covariates'):
        np.testing.assert_array_equal(a[key]['llm_cov'], b[key]['llm_cov'])
        if set(b[key]) - set(a[key]) != {'confidence'} or 'confidence' in a[key]:
            raise ValueError('Unexpected C ablation feature sets')


def model_predictions(model, items, scale, mean):
    forecasts, _ = model.chronos.predict_quantiles(
        items, prediction_length=12, quantile_levels=[.5], predict_batches_jointly=False,
    )
    return [(value.float().cpu().numpy().reshape(12) * scale + mean).tolist() for value in forecasts]


@torch.inference_mode()
def predict(row, group, models, tokenizer):
    history, mean, std, reconstructed = normalize_history(row['history'])
    scale = std if std > 0 else 1.
    seed = int(sha256(row['id'].encode()).hexdigest()[:7], 16)
    trajectories, methods = decode_group(row, group, tokenizer, reconstructed)
    if trajectories.shape != (8, 12):
        raise ValueError(f"Expected eight complete trajectories for {row['id']}")
    inputs = {mode: [] for mode in ('single_m', 'ensemble_m', 'ensemble_mc')}
    medians = []
    for candidate in trajectories[:4]:
        ensemble = np.vstack((candidate, trajectories[4:]))
        center = np.median(ensemble, axis=0)
        medians.append(center.tolist())
        variance = np.var(ensemble, axis=0).astype(np.float32)
        candidate_norm = ((candidate - mean) / (scale + 1e-8)).astype(np.float32)
        median_norm = ((center - mean) / (scale + 1e-8)).astype(np.float32)
        single = chronos_input(history, candidate_norm, None, scale, seed)
        median = chronos_input(history, median_norm, None, scale, seed)
        with_c = chronos_input(history, median_norm, variance, scale, seed)
        assert_same_m(median, with_c)
        inputs['single_m'].append(single)
        inputs['ensemble_m'].append(median)
        inputs['ensemble_mc'].append(with_c)
    forecasts = {f'{judge}_{mode}': model_predictions(models[judge], records, scale, mean)
                 for mode, records in inputs.items() for judge in ('f0', 'f1')}
    forecasts['published_ensemble_mc'] = model_predictions(models['published'], inputs['ensemble_mc'], scale, mean)
    return dict(history_std=std, parse_methods=methods, candidate=trajectories[:4].tolist(),
                finish_reasons=[item['finish_reason'] for item in group['trajectories']],
                ensemble_median=medians, **forecasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'roles', 'out', 'reasoner', 'fitted'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--gpu', required=True)
    parser.add_argument('--sampler-python', default='/path/to/research/venvs/kairos-rl/bin/python')
    args = parser.parse_args()
    manifest_path = args.out / 'manifest.json'
    prompts_path = args.out / 'prompts.json'
    manifest = json.loads(manifest_path.read_bytes())
    for path, key in ((args.inputs, 'inputs_sha256'), (args.roles, 'validation_roles_sha256'),
                      (prompts_path, 'prompts_sha256')):
        if digest(path) != manifest[key]:
            raise ValueError(f'Input no longer matches the freeze: {path}')
    ids = manifest['ids']
    roles = {r['id']: r['role'] for r in json.loads(args.roles.read_bytes())['rows']}
    panel = manifest.get('panel', 1)
    panel_sizes = {1: 48, 2: 36}
    count = panel_sizes[panel]
    wanted = set(ids)
    if len(ids) != count or len(wanted) != count or any(roles.get(i) != 'dev' for i in ids):
        raise ValueError(f'Expected precisely {count} declared development windows')
    rows = {r['id']: r for r in read_lines(args.inputs) if r['id'] in wanted}
    reasoner = adapter_hash(args.reasoner)
    published = checkpoint('chronos_adapter')
    for actual, key in ((reasoner, 'reasoner_adapter_sha256'),
                        (adapter_hash(args.fitted), 'f1_adapter_sha256'),
                        (adapter_hash(published), 'published_adapter_sha256')):
        if actual != manifest[key]:
            raise ValueError(f'Model does not match the freeze: {key}')
    prompts = json.loads(prompts_path.read_bytes())
    expected = [(identity, mode) for identity in ids for mode in manifest['modes']]
    if [r['id'] for r in prompts] != [f'{identity}|{mode}' for identity, mode in expected]:
        raise ValueError('Prompt IDs are not in the declared parent and text order')
    groups = sample(args, manifest, prompts, reasoner)
    device = 'cuda:0'
    tokenizer = AutoTokenizer.from_pretrained(checkpoint('llm_base'), local_files_only=True)
    models = dict(f0=frozen_forecaster(device), f1=frozen_forecaster(device, args.fitted),
                  published=frozen_forecaster(device, published))
    packet = args.out / 'predictions.jsonl'
    temporary = packet.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        for index, ((identity, mode), group) in enumerate(zip(expected, groups, strict=True), 1):
            result = predict(rows[identity], group, models, tokenizer)
            stream.write(json.dumps(dict(id=identity, mode=mode, **result), allow_nan=False) + '\n')
            if index % 16 == 0 or index == len(expected):
                print(f'Forecast {index}/{len(expected)}', flush=True)
    temporary.replace(packet)
    write_json(args.out / 'predictions_seal.json', dict(
        sha256=digest(packet), candidates_sha256=digest(args.out / 'candidates.json'),
        manifest_sha256=digest(manifest_path), predict_code_sha256=digest(Path(__file__)),
        sampler_code_sha256=digest(Path(__file__).with_name('grpo_online_sampler.py')),
        base_revision=REVISIONS['chronos_revision'], physical_gpu=args.gpu,
        panel=panel, parent_count=len(ids), condition_count=len(expected),
        rollouts=len(expected) * manifest['group_size'],
    ))


if __name__ == '__main__':
    main()
