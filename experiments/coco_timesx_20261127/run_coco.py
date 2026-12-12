"""Generate CoCo forecasts from native TimesX context or a released CoCo-Eval slice."""
import argparse
from hashlib import sha256
from pathlib import Path
import json
import time

import numpy as np
import torch

from coco_ts import CoCo
from coco_ts.model import normalize_history
from chronos.chronos2 import Chronos2Pipeline
from huggingface_hub import snapshot_download

REVISIONS = dict(
    llm_revision='cdbee75f17c01a7cc42f958dc650907174af0554',
    chronos_revision='29ec3766d36d6f73f0696f85560a422f50e8498c',
    llm_adapter_revision='2a19df36ac0a95a6a3be226de6087d8144d6dcb4',
    chronos_adapter_revision='dba959d620b690d31f9a8378a2886c616ed77e44',
)


IDS = dict(llm_base='Qwen/Qwen3-4B-Instruct-2507', chronos_base='amazon/chronos-2',
           llm_adapter='SWARM-Lab/CoCo-Qwen3-4B-LoRA', chronos_adapter='SWARM-Lab/CoCo-Chronos2-LoRA')


def checkpoint(name):
    revision_key = name.removesuffix('_base') + '_revision'
    return snapshot_download(repo_id=IDS[name], revision=REVISIONS[revision_key], local_files_only=True)


def load_coco(device):
    return CoCo.from_pretrained(device=device, local_files_only=True,
                                **{name: checkpoint(name) for name in IDS})


def read_lines(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def write_json(path, row):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(row, f, ensure_ascii=False, allow_nan=False)
        f.write('\n')
    tmp.replace(path)


def context_texts(row, mode):
    if mode == 'official':
        return row['aligned_text']
    text = [None] * len(row['history'])
    if mode == 'native':
        fields = ('background', 'scenario', 'holiday_info', 'covariates_info')
        e = row['evidence']
        sections = [f'{name}: {e[name]}' for name in fields if e[name] not in (None, '', 'Unknown')]
        if sections:
            text[-1] = f"TimesX published context for forecast origin {row['first_target_day']}.\n" + '\n'.join(sections)
    return text


def public_rows(path):
    import pandas as pd

    data = pd.read_parquet(path)
    series = data[data['dataset_id'].str.casefold().str.endswith('/agriculture')].sort_values('timestamp')
    if len(series) < 14 or series['dataset_id'].nunique() != 1:
        raise ValueError('Expected the TimeMMD Agriculture series')
    dates = series['timestamp'].astype(str).tolist()
    values = series['target'].astype(float).tolist()
    text = [t if isinstance(t, str) and t.strip() not in ('', 'NA') else None for t in series['text']]
    for i in range(8, len(series) - 5, 6):
        yield dict(id=f'TimeMMD/Agriculture::{dates[i]}', history=values[i - 8:i],
                   aligned_text=text[i - 8:i], history_timestamps=dates[i - 8:i],
                   forecast_timestamps=dates[i:i + 6], observed=values[i:i + 6])


def run(args):
    if args.official is not None:
        rows = list(public_rows(args.official))
    else:
        rows = [r for r in read_lines(args.inputs) if r['split'] == args.split
                and (args.domain is None or r['domain'] == args.domain)]
    if args.limit is not None:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError('No windows selected')
    args.out.mkdir(parents=True, exist_ok=True)
    if all((args.out / f"{sha256(row['id'].encode()).hexdigest()}.json").is_file() for row in rows):
        print(f'All {len(rows)} predictions already exist', flush=True)
        return
    with load_coco(args.device) as model:
        baseline = Chronos2Pipeline.from_pretrained(checkpoint('chronos_base'), device_map=args.device,
                                                     local_files_only=True)
        for i, row in enumerate(rows):
            identity = sha256(row['id'].encode()).hexdigest()
            path = args.out / f'{identity}.json'
            if path.exists():
                continue
            start = time.monotonic()
            seed = int(identity[:7], 16) + 42
            h = len(row['forecast_timestamps'])
            scaled, mean, std, _ = normalize_history(row['history'])
            quantiles, _ = baseline.predict_quantiles([scaled], prediction_length=h, quantile_levels=[0.5])
            prediction = quantiles[0].detach().float().cpu().numpy().reshape(h) * std + mean
            result = model.predict(row['history'], context_texts(row, args.mode), prediction_length=h,
                                   timestamps=row['history_timestamps'], forecast_timestamps=row['forecast_timestamps'],
                                   seed=seed, max_new_tokens=args.max_new_tokens)
            median = ((result.llm_median - mean) / (std + 1e-8)).astype(np.float32)
            only_m = model.predict_from_covariates(scaled[None], median[None], None, [std], seed=seed,
                                                  use_confidence=False)[0] * std + mean
            record = dict(id=row['id'], seed=seed, mode=args.mode, revisions=REVISIONS,
                          max_new_tokens=args.max_new_tokens, history_std=std,
                          history_mean=mean, values=result.values.tolist(), baseline=prediction.tolist(),
                          only_m=only_m.tolist(), median=result.llm_median.tolist(),
                          variance=result.llm_variance.tolist(), rollouts=result.rollouts.tolist(),
                          prompt=result.prompt, responses=result.responses, parse_info=result.parse_info,
                          elapsed_seconds=round(time.monotonic() - start, 4))
            if args.official is not None:
                record['observed'] = row['observed']
            write_json(path, record)
            print(i + 1, len(rows), row['id'], record['elapsed_seconds'],
                  [p['method'] for p in result.parse_info], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--inputs', type=Path)
    source.add_argument('--official', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--split', choices=('train', 'validation', 'test'), default='validation')
    parser.add_argument('--domain')
    parser.add_argument('--mode', choices=('native', 'empty'), default='native')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--max-new-tokens', type=int, default=4096)
    args = parser.parse_args()
    if args.official is not None:
        args.mode = 'official'
    run(args)


if __name__ == '__main__':
    main()
