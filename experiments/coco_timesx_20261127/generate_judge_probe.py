"""Generate and seal the TimesX F0/F1 judge probe before target scoring."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from chronos.chronos2 import Chronos2Model, Chronos2Pipeline
from coco_ts import CoCo
from coco_ts.adapters import load_adapter
from coco_ts.model import normalize_history
from coco_ts.parsing import parse_forecast
from transformers import AutoTokenizer

from grpo_online_sampler import adapter_hash
from grpo_timesx import OnlineSampler, prompt_for
from run_coco import checkpoint, read_lines, write_json


def selected_windows(inputs, roles_path, ids_path):
    protocol = json.loads(ids_path.read_text())
    if sha256(roles_path.read_bytes()).hexdigest() != protocol['role_manifest_sha256']:
        raise ValueError('Frozen probe and validation roles differ')
    roles = {row['id']: row['role'] for row in json.loads(roles_path.read_text())['rows']}
    ids = protocol['ids']
    rows = {row['id']: row for row in read_lines(inputs) if row['id'] in ids}
    if len(ids) != 24 or len(rows) != 24 or any(roles[item] != 'dev' for item in ids):
        raise ValueError('Expected the 24 frozen development parents')
    return [rows[item] for item in ids]


def generate_candidates(args, rows, tokenizer, fitted_receipt):
    base = checkpoint('llm_base')
    digest = adapter_hash(args.reasoner)
    if digest != fitted_receipt['adapter_sha256']:
        raise ValueError('Reasoner differs from the one that generated the F1 training covariates')
    prompts = [dict(id=row['id'], tokens=prompt_for(row, tokenizer).tolist(),
                    seed=int(sha256(f"r20-judge-probe-v1:{row['id']}".encode()).hexdigest()[:8], 16))
               for row in rows]
    request = dict(policy_step=20, adapter=str(args.reasoner.resolve()), adapter_sha256=digest,
                   max_tokens=256, group_size=8, prompts=prompts)
    path = args.out / 'candidates.json'
    if path.exists():
        output = json.loads(path.read_text())
        if request != output['request']:
            raise ValueError('Existing probe candidates belong to a different request')
        answer = output['response']
    else:
        settings = SimpleNamespace(sampler_gpu=args.sampler_gpu, sampler_python=args.sampler_python,
                                   sampler_memory_utilization=.5)
        with OnlineSampler(settings, base) as worker:
            worker.send(request)
            answer = worker.receive()
        if answer['policy_step'] != 20 or answer['adapter_sha256'] != digest:
            raise ValueError('Sampler loaded a different reasoner')
        write_json(path, dict(request=request, response=answer))
    for row, group in zip(rows, answer['groups'], strict=True):
        if group['id'] != row['id'] or len(group['trajectories']) != 8:
            raise ValueError('A frozen probe window has different sampling order or count')
    return answer


def frozen_forecaster(device, adapter=None):
    base = Chronos2Model.from_pretrained(checkpoint('chronos_base'), device_map=device,
                                         torch_dtype=torch.float32, local_files_only=True)
    if adapter is not None:
        base = load_adapter(base, str(adapter), local_files_only=True).merge_and_unload()
    return CoCo(None, None, Chronos2Pipeline(base.eval()))


@torch.inference_mode()
def predict_window(row, group, tokenizer, models):
    history, mean, std, reconstructed = normalize_history(row['history'])
    scale = std if std > 0 else 1.
    horizon = len(row['forecast_timestamps'])
    seed = int(sha256(row['id'].encode()).hexdigest()[:7], 16)
    trajectories, methods = [], []
    for index, item in enumerate(group['trajectories']):
        text = tokenizer.decode(item['tokens'], skip_special_tokens=True)
        values, info = parse_forecast(text, horizon, index, reconstructed)
        if not np.isfinite(values).all():
            values = [float(reconstructed[-1])] * horizon
            info['method'] = 'nonfinite_fallback'
        trajectories.append(values)
        methods.append(info['method'])
    trajectories = np.asarray(trajectories, dtype=np.float64)
    forecasts = {key: [] for key in ('f0_m', 'f1_m', 'f0_mc', 'f1_mc', 'published_mc')}
    for candidate in trajectories[:4]:
        ensemble = np.vstack((candidate, trajectories[4:]))
        median = np.median(ensemble, axis=0)
        variance = np.var(ensemble, axis=0).astype(np.float32)
        for key, model in models.items():
            use_confidence = key.endswith('_mc')
            centers = median if use_confidence else candidate
            centers = ((centers - mean) / (scale + 1e-8)).astype(np.float32)
            output = model.predict_from_covariates(history[None], centers[None],
                                                   variance[None] if use_confidence else None,
                                                   [scale], seed=seed, use_confidence=use_confidence)[0]
            forecasts[key].append((output * scale + mean).tolist())
    return dict(id=row['id'], history_std=std, parse_methods=methods, **forecasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'roles', 'ids', 'reasoner', 'fitted', 'branch', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--sampler-gpu', required=True)
    parser.add_argument('--sampler-python', default='/path/to/research/venvs/kairos-rl/bin/python')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    rows = selected_windows(args.inputs, args.roles, args.ids)
    branch = json.loads(args.branch.read_text())
    if sha256(args.roles.read_bytes()).hexdigest() != branch['validation_roles_sha256']:
        raise ValueError('F1 and probe use different validation roles')
    if sha256(args.inputs.read_bytes()).hexdigest() != branch['inputs_sha256']:
        raise ValueError('Probe inputs differ from the fitted cohort')
    receipt = json.loads((args.fitted.parent / 'fit_receipt.json').read_text())
    if receipt['inputs_sha256'] != branch['inputs_sha256'] or receipt['labels_sha256'] != branch['labels_sha256']:
        raise ValueError('F1 fit receipt differs from its upstream branch')
    tokenizer = AutoTokenizer.from_pretrained(checkpoint('llm_base'), local_files_only=True)
    answer = generate_candidates(args, rows, tokenizer, branch)
    base = frozen_forecaster(args.device)
    fitted = frozen_forecaster(args.device, args.fitted)
    published = frozen_forecaster(args.device, checkpoint('chronos_adapter'))
    models = dict(f0_m=base, f1_m=fitted, f0_mc=base, f1_mc=fitted, published_mc=published)
    packet = args.out / 'predictions.jsonl'
    temporary = packet.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        for index, (row, group) in enumerate(zip(rows, answer['groups'], strict=True), 1):
            result = predict_window(row, group, tokenizer, models)
            stream.write(json.dumps(result, allow_nan=False) + '\n')
            print(f'Predicted {index} of {len(rows)}', flush=True)
    temporary.replace(packet)
    write_json(args.out / 'seal.json', dict(predictions_sha256=sha256(packet.read_bytes()).hexdigest(),
                                            candidates_sha256=sha256((args.out/'candidates.json').read_bytes()).hexdigest(),
                                            reasoner_adapter_sha256=answer['adapter_sha256'],
                                            f1_adapter_sha256=adapter_hash(args.fitted),
                                            published_adapter_sha256=adapter_hash(checkpoint('chronos_adapter')),
                                            count=len(rows)))


if __name__ == '__main__':
    main()
