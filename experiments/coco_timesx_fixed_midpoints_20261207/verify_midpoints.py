"""Verify the fixed-F0 checkpoints and collect comparable midpoint scores."""

from hashlib import sha256
import json
import math
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
REFERENCE = RUNS / 'coco_timesx_r100_20261204' / 'fixed_f0'
TRAINING = RUNS / 'coco_multiround_ten_20261130' / 'prepared'
ROUTES = {60: (2, 3), 80: (3, 4)}
PANELS = {'development': 418, 'historical': 1010}
MEASURES = ('native/both', 'empty/both')


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(data, indent=2) + '\n')
    pending.replace(path)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def adapter_hash(adapter):
    h = sha256()
    for name in ('adapter_config.json', 'adapter_model.safetensors'):
        h.update(name.encode())
        h.update((adapter / name).read_bytes())
    return h.hexdigest()


def sealed_scores(folder, windows):
    seal_path = folder / 'seal.json'
    seal = read(seal_path)
    score = read(folder / 'scores.json')
    if (seal['windows'] != windows or seal['masks'] != ['both']
            or score['seal_sha256'] != digest(seal_path)
            or score['predictions_sha256'] != seal['predictions_sha256']
            or seal['predictions_sha256'] != digest(folder / 'predictions.json')):
        raise ValueError(f'Invalid sealed score: {folder}')
    return seal, score


def preflight():
    freeze = read(TRAINING / 'train_freeze.json')
    for file, role in (('train_inputs.jsonl', 'input_sha256'), ('train_labels.jsonl', 'labels_sha256')):
        if digest(TRAINING / file) != freeze[role]:
            raise ValueError(f'Training data changed: {file}')
    plan = {'train_freeze': freeze, 'routes': {}}
    for step, rounds in ROUTES.items():
        branch = REFERENCE / f'updates-{step}'
        raw_receipt = read(branch / f'step-{step:06d}.json')
        adapter = branch / f'checkpoint-{step:06d}' / 'adapter'
        if (raw_receipt['step'] != step or raw_receipt['judge'] != 'F0'
                or raw_receipt['adapter_sha256'] != digest(adapter / 'adapter_model.safetensors')):
            raise ValueError(f'Expected the fixed-F0 training lineage for R{step}')
        fingerprint = adapter_hash(adapter)
        panels = {}
        for panel, windows in PANELS.items():
            location = REFERENCE / f'R{step}' / panel
            seal, _ = sealed_scores(location / 'F0', windows)
            if seal['forecaster'] != 'F0' or set(seal['sources']) != {'native', 'empty'}:
                raise ValueError(f'Unexpected original F0 evaluation at {location}')
            for mode, source in seal['sources'].items():
                cache = location / 'cache' / mode
                if (source['sampling']['adapter_revision'] != fingerprint
                        or digest(cache / 'config.json') != source['config_sha256']
                        or sum(path.name != 'config.json' for path in cache.glob('*.json')) != windows):
                    raise ValueError(f'Wrong R{step} {panel}/{mode} cache')
            panels[panel] = {'baseline': str(location / 'F0'), 'cache': str(location / 'cache'),
                             'seal_sha256': digest(location / 'F0' / 'seal.json')}
        plan['routes'][str(step)] = dict(reasoner=str(adapter), reasoner_sha256=fingerprint,
                                        score_rounds=rounds, panels=panels)
    path = HERE / 'frozen_plan.json'
    if path.exists():
        # Compare the serialized representation so tuple/list conversion is immaterial.
        if read(path) != json.loads(json.dumps(plan)):
            raise ValueError('A different plan already exists')
    else:
        write(path, plan)
    print('Verified original fixed-F0 R60/R80 and four cached evaluation panels.', flush=True)


def collect(step):
    plan = read(HERE / 'frozen_plan.json')
    route = plan['routes'][str(step)]
    lane = HERE / f'R{step}'
    cache = lane / 'train_covariates' / 'config.json'
    training_cache = read(cache)
    sampling = training_cache['rollout_receipt']
    if (sampling['adapter_revision'] != route['reasoner_sha256'] or sampling['n'] != 5
            or training_cache['input_sha256'] != plan['train_freeze']['input_sha256']):
        raise ValueError('Unexpected training cache lineage or exposure')
    expected_fit = dict(train_freeze=plan['train_freeze'], cache_sha256=digest(cache),
                        rollout_receipt=sampling, seed=42, mode='both', epochs=1, updates=320,
                        batch_size=16, lr=1e-5, optimizer='fresh AdamW', train_windows=5110)
    parent = 'F0'
    midpoints = {}
    for round_index in range(1, max(ROUTES[step]) + 1):
        name = f'F{round_index}'
        trained = lane / name
        receipt = read(trained / 'fit_receipt.json')
        fingerprint = adapter_hash(trained / 'adapter')
        if (receipt['adapter_sha256'] != fingerprint or receipt['parent'] != parent
                or receipt['changed_tensors'] < 1 or any(receipt[k] != v for k, v in expected_fit.items())):
            raise ValueError(f'Invalid fixed-R{step} fit lineage at {name}')
        parent = fingerprint
        if round_index not in ROUTES[step]:
            continue
        row = dict(r_updates=step, f_updates=round_index * 320, forecaster_sha256=fingerprint, metrics={})
        for panel, windows in PANELS.items():
            baseline_folder = Path(route['panels'][panel]['baseline'])
            baseline, baseline_scores = sealed_scores(baseline_folder, windows)
            folder = lane / panel / name
            seal, scores = sealed_scores(folder, windows)
            keys = ('cohort_sha256', 'input_sha256', 'split', 'sources')
            if (digest(baseline_folder / 'seal.json') != route['panels'][panel]['seal_sha256']
                    or any(seal[key] != baseline[key] for key in keys) or seal['forecaster'] != fingerprint):
                raise ValueError(f'Midpoint evaluation differed from the frozen {panel} inputs')
            row['metrics'][panel] = {}
            row.setdefault('score_sha256', {})[panel] = digest(folder / 'scores.json')
            for measure in MEASURES:
                losses = scores['per_window'][measure]
                report = scores['metrics'][measure]['all']
                if (len(losses) != windows or losses.keys() != baseline_scores['per_window'][measure].keys()
                        or report['windows'] != windows or not all(map(math.isfinite, losses.values()))):
                    raise ValueError(f'Unexpected coverage in {name}/{panel}/{measure}')
                nmae = math.fsum(losses.values()) / windows
                if not math.isclose(nmae, report['nmae'], abs_tol=1e-12):
                    raise ValueError(f'Inconsistent nMAE in {name}/{panel}/{measure}')
                row['metrics'][panel][measure] = nmae
        midpoints[f'R{step}/{name}'] = row
    write(lane / 'midpoint_scores.json', midpoints)


if __name__ == '__main__':
    if sys.argv[1:] == ['preflight']:
        preflight()
    else:
        collect(int(sys.argv[1]))
