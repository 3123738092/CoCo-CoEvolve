"""Cache five TimesX rollouts for each admitted parent, without reading labels."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
from chronos.chronos2 import Chronos2Model, Chronos2Pipeline
from coco_ts import CoCo
from coco_ts.adapters import load_adapter
from coco_ts.model import covariate_frames, evaluation_prompt, normalize_history
from coco_ts.parsing import parse_forecast

from run_coco import REVISIONS, checkpoint, context_texts, load_coco, read_lines, write_json


def batches(rows, size):
    for offset in range(0, len(rows), size):
        yield rows[offset:offset + size]


def path_for(root, row):
    return root / f"{sha256(row['id'].encode()).hexdigest()}.json"


def build_inputs(tokenizer, prompts, device):
    conversations = [[{'role': 'user', 'content': prompt}] for prompt in prompts]
    return tokenizer.apply_chat_template(conversations, tokenize=True, add_generation_prompt=True,
                                         padding=True, return_dict=True, return_tensors='pt').to(device)


def batch_inputs(rows, mode):
    normalized = [normalize_history(row['history']) for row in rows]
    h = len(rows[0]['forecast_timestamps'])
    prompts = [evaluation_prompt(values.tolist(), context_texts(row, mode), h,
                                 row['history_timestamps'], row['forecast_timestamps'])
               for row, (_, _, _, values) in zip(rows, normalized, strict=True)]
    return normalized, h, prompts


@torch.inference_mode()
def forecast_batch(model, baseline, rows, mode, max_new_tokens, rollout_cache=None):
    normalized, h, prompts = batch_inputs(rows, mode)
    history = np.stack([r[0] for r in normalized])
    means = np.asarray([r[1] for r in normalized])
    stds = np.asarray([r[2] for r in normalized])
    seed = int(sha256('\n'.join(row['id'] for row in rows).encode()).hexdigest()[:7], 16) + 42
    if rollout_cache is None:
        inputs = build_inputs(model.tokenizer, prompts, model.llm.device)
        with torch.random.fork_rng(devices=[model.llm.device.index]), torch.autocast("cuda", dtype=torch.bfloat16):
            sequences = model.llm.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True,
                                           temperature=1., top_p=1., top_k=0, num_return_sequences=5,
                                           pad_token_id=model.tokenizer.pad_token_id, logits_to_keep=1)
        completions = model.tokenizer.batch_decode(sequences[:, inputs['input_ids'].shape[1]:],
                                                   skip_special_tokens=True)
        llm_seeds = [seed] * len(rows)
    else:
        cached = [json.loads(path_for(rollout_cache, row).read_text()) for row in rows]
        for row, prompt, item in zip(rows, prompts, cached, strict=True):
            if item['id'] != row['id'] or item['prompt'] != prompt or item['mode'] != mode or len(item['responses']) != 5:
                raise ValueError(f"Cached rollouts do not match {row['id']}")
        completions = [response for item in cached for response in item['responses']]
        llm_seeds = [item['seed'] for item in cached]
    rollouts, infos = [], []
    for i, (_, _, _, values) in enumerate(normalized):
        item, status = [], []
        for j, completion in enumerate(completions[i * 5:(i + 1) * 5]):
            nums, info = parse_forecast(completion, h, j, values)
            if not np.isfinite(nums).all():
                nums = [float(values[-1])] * h
                info = dict(parse_ok=False, method='nonfinite_fallback', error='Nonfinite numeric output')
            item.append(nums)
            status.append(info)
        rollouts.append(item)
        infos.append(status)
    rollouts = np.asarray(rollouts, dtype=np.float64)
    median = np.median(rollouts, axis=1)
    variance = np.var(rollouts, axis=1).astype(np.float32)
    scaled_median = ((median - means[:, None]) / (stds[:, None] + 1e-8)).astype(np.float32)
    values = model.predict_from_covariates(history, scaled_median, variance, stds, seed=seed)
    context, future = covariate_frames(history, scaled_median, variance, stds, seed=seed)
    context = context[['target', 'llm_cov', 'confidence']].to_numpy().reshape(len(rows), -1, 3)
    future = future[['llm_cov', 'confidence']].to_numpy().reshape(len(rows), h, 2)
    quantiles, _ = baseline.predict_quantiles(list(history), prediction_length=h, quantile_levels=[.5])
    baseline_values = np.stack([pred.float().cpu().numpy().reshape(h) for pred in quantiles])
    return [dict(id=row['id'], mode=mode, seed=seed, llm_seed=llm_seeds[i], batch_position=i, horizon=h,
                 history_mean=float(means[i]), history_std=float(stds[i]),
                 context=context[i].T.tolist(), future_covariates=future[i].T.tolist(),
                 values=(values[i] * stds[i] + means[i]).tolist(),
                 baseline=(baseline_values[i] * stds[i] + means[i]).tolist(),
                 median=median[i].tolist(), variance=variance[i].tolist(), rollouts=rollouts[i].tolist(),
                 responses=completions[i * 5:(i + 1) * 5], parse_info=infos[i], prompt=prompts[i])
            for i, row in enumerate(rows)]


def forecast_with_retry(model, baseline, rows, mode, max_new_tokens):
    try:
        return forecast_batch(model, baseline, rows, mode, max_new_tokens)
    except torch.OutOfMemoryError:
        if len(rows) == 1:
            raise
    torch.cuda.empty_cache()
    half = len(rows) // 2
    print(f'CUDA OOM on {len(rows)} windows, retrying as {half} + {len(rows) - half}', flush=True)
    left = forecast_with_retry(model, baseline, rows[:half], mode, max_new_tokens)
    return left + forecast_with_retry(model, baseline, rows[half:], mode, max_new_tokens)


def export_prompts(path, rows, mode):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as out:
        for group in batches(rows, 128):
            _, _, prompts = batch_inputs(group, mode)
            for row, prompt in zip(group, prompts, strict=True):
                seed = int(sha256(row['id'].encode()).hexdigest()[:7], 16) + 42
                out.write(json.dumps(dict(id=row['id'], mode=mode, prompt=prompt, seed=seed), ensure_ascii=False) + '\n')
    tmp.replace(path)
    print('prompt_count', len(rows), flush=True)


def load_covariate_forecaster(device):
    model = Chronos2Model.from_pretrained(checkpoint('chronos_base'), device_map=device,
                                          torch_dtype=torch.bfloat16, local_files_only=True)
    model = load_adapter(model, checkpoint('chronos_adapter'), local_files_only=True).merge_and_unload().eval()
    return CoCo(None, None, Chronos2Pipeline(model))


def wait_for_rollouts(directory, rows, producer_pid, timeout):
    if producer_pid is None:
        return
    missing = [path_for(directory, row) for row in rows if not path_for(directory, row).is_file()]
    if not missing:
        return
    deadline = time.monotonic() + timeout
    while missing:
        try:
            state = Path(f'/proc/{producer_pid}/stat').read_text().rsplit(')', 1)[1].split()[0]
        except FileNotFoundError:
            state = 'Z'
        if state == 'Z' or time.monotonic() >= deadline:
            missing = [path for path in missing if not path.is_file()]
            if missing:
                raise RuntimeError(f'{len(missing)} rollout files were never written by PID {producer_pid}')
            return
        time.sleep(2)
        missing = [path for path in missing if not path.is_file()]


def run(args):
    rows = [r for r in read_lines(args.inputs) if r['split'] in args.split]
    if args.limit is not None:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError('No eligible records')
    if args.prepare_prompts is not None:
        export_prompts(args.prepare_prompts, rows, args.mode)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    config = dict(mode=args.mode, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
                  input_sha256=sha256(args.inputs.read_bytes()).hexdigest(), revisions=REVISIONS,
                  splits=args.split, limit=args.limit, generation_dtype="bf16_autocast", oom_retry="bisect")
    if args.rollout_cache is not None:
        config["rollout_receipt"] = json.loads((args.rollout_cache / "config.json").read_text())
    receipt = args.out / 'config.json'
    if receipt.exists() and json.loads(receipt.read_text()) != config:
        raise ValueError('Output directory was bound to another inference configuration')
    write_json(receipt, config)
    loader = load_coco if args.rollout_cache is None else load_covariate_forecaster
    with loader(args.device) as model:
        base = Chronos2Pipeline.from_pretrained(checkpoint('chronos_base'), device_map=args.device,
                                               local_files_only=True)
        if model.tokenizer is not None:
            model.tokenizer.padding_side = 'left'
        for i, group in enumerate(batches(rows, args.batch_size)):
            if all(path_for(args.out, r).exists() for r in group):
                continue
            wait_for_rollouts(args.rollout_cache, group, args.follow_rollouts_pid, args.rollout_wait_seconds)
            start = time.monotonic()
            if args.rollout_cache is None:
                results = forecast_with_retry(model, base, group, args.mode, args.max_new_tokens)
            else:
                results = forecast_batch(model, base, group, args.mode, args.max_new_tokens, args.rollout_cache)
            for row, result in zip(group, results, strict=True):
                path = path_for(args.out, row)
                if not path.exists():
                    write_json(path, result)
            print('batch', i + 1, 'of', (len(rows) + args.batch_size - 1) // args.batch_size,
                  'seconds', round(time.monotonic() - start, 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument('--out', type=Path)
    output.add_argument('--prepare-prompts', type=Path)
    parser.add_argument('--rollout-cache', type=Path)
    parser.add_argument('--follow-rollouts-pid', type=int)
    parser.add_argument('--rollout-wait-seconds', type=int, default=600)
    parser.add_argument('--split', nargs='+', choices=('train', 'validation', 'test'), required=True)
    parser.add_argument('--mode', choices=('native', 'empty'), default='native')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_new_tokens < 1:
        parser.error('batch size and generation cap must be positive')
    if args.follow_rollouts_pid is not None and (args.rollout_cache is None or args.rollout_wait_seconds < 1):
        parser.error('Following a producer requires a rollout cache and positive wait limit')
    run(args)


if __name__ == '__main__':
    main()
