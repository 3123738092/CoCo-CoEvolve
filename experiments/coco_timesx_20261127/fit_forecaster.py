"""Fit a fresh Chronos-2 LoRA on cached CoCo covariates and score the frozen test split."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from chronos.chronos2 import Chronos2Model
from peft import LoraConfig, get_peft_model

from infer_timesx import batches, path_for
from run_coco import REVISIONS, checkpoint, read_lines, write_json


def blocks(rows, labels, cache):
    for row in rows:
        result = json.loads(path_for(cache, row).read_text())
        if result['id'] != row['id']:
            raise ValueError('Prediction cache identity does not match the frozen input')
        mean, std = result['history_mean'], result['history_std']
        # A flat training history carries no scale. Use one native unit for its loss.
        scale = std if std > 0 else 1.
        raw_future = np.asarray(labels[row['id']]['values'], dtype=np.float32)
        if labels[row['id']]['split'] != row['split']:
            raise ValueError('Label split does not match the frozen input')
        yield dict(row=row, result=result, history=np.asarray(result['context']),
                   future=np.vstack([np.full(12, np.nan), result['future_covariates']]),
                   y=(raw_future - mean) / (scale + 1e-8), raw_y=raw_future, mean=mean, std=scale)


def forecast(model, base, group):
    device = base.device
    horizon = 12
    history = torch.from_numpy(np.concatenate([r['history'] for r in group])).to(device, torch.float32)
    future = torch.from_numpy(np.concatenate([r['future'] for r in group])).to(device, torch.float32)
    group_ids = torch.arange(len(group), device=device).repeat_interleave(3)
    result = model(context=history, future_covariates=future, group_ids=group_ids,
                   num_output_patches=math.ceil(horizon / base.chronos_config.output_patch_size))
    median = base.chronos_config.quantiles.index(.5)
    return result.quantile_preds[::3, median, :horizon]


def mae(values, actual):
    return float(np.mean(np.abs(values - actual)))


@torch.inference_mode()
def evaluate(model, base, records, size):
    model.eval()
    for group in batches(records, size):
        values = forecast(model, base, group).float().cpu().numpy()
        for record, pred in zip(group, values, strict=True):
            row, result = record['row'], record['result']
            scale = record['std'] + 1e-8
            original = pred * record['std'] + record['mean']
            actual = record['raw_y']
            yield dict(id=row['id'], domain=row['domain'], series=row['series'],
                       exact_event_novel=not row.get('repeat_event_from_fit_or_validation', False),
                       lora_mae=mae(original, actual) / scale,
                       published_coco_mae=mae(np.asarray(result['values']), actual) / scale,
                       chronos_history_only_mae=mae(np.asarray(result['baseline']), actual) / scale,
                       lora_mae_raw=mae(original, actual), predictions=original.tolist(),
                       parse_methods=[p['method'] for p in result['parse_info']])


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups['all'].append(row)
        groups[row['domain']].append(row)
        groups[row['domain'].split('/')[0] + '/all'].append(row)
        if row['exact_event_novel']:
            groups['no_exact_earlier_event_repeat'].append(row)
    stats = {}
    for k, items in sorted(groups.items()):
        scores = ('lora_mae', 'published_coco_mae', 'chronos_history_only_mae')
        if 'lora_empty_mae' in items[0]:
            scores += ('lora_empty_mae', 'published_coco_empty_mae')
        stats[k] = dict(windows=len(items), series=len({r['series'] for r in items}),
                        mean_normalized_mae={s: float(np.mean([r[s] for r in items])) for s in scores},
                        parse_methods=dict(Counter(m for r in items for m in r['parse_methods'])))
    return stats


def load_labels(path, phases):
    return {row['id']: row for row in read_lines(path) if row['split'] in phases}


def data_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def select_windows(args):
    windows = read_lines(args.inputs)
    splits = {phase: [row for row in windows if row['split'] == phase]
              for phase in ('train', 'validation', 'test')}
    if args.limit_per_split:
        splits = {phase: rows[:args.limit_per_split] for phase, rows in splits.items()}
    if not splits['train'] or not splits['validation'] or (not args.fit_only and not splits['test']):
        raise ValueError('Expected train and validation partitions and a test partition for evaluation')
    return splits


def test_saved(args):
    from peft import PeftModel

    splits = select_windows(args)
    details = json.loads((args.out / 'fit_receipt.json').read_text())
    expected = dict(inputs_sha256=data_hash(args.inputs), labels_sha256=data_hash(args.labels),
                    counts={phase: len(rows) for phase, rows in splits.items()})
    if any(details[key] != value for key, value in expected.items()):
        raise ValueError('Evaluation inputs differ from the fitted cohort')
    base = Chronos2Model.from_pretrained(checkpoint('chronos_base'), device_map=args.device,
                                         torch_dtype=torch.float32, local_files_only=True)
    model = PeftModel.from_pretrained(base, args.out / 'adapter', is_trainable=False, local_files_only=True)
    evaluate_test(args, splits, model, base, details)


def evaluate_test(args, splits, model, base, details):
    test_labels = load_labels(args.labels, {'test'})
    test_cache = args.test_cache or args.cache
    metadata = {key: details[key] for key in ('seed', 'epochs', 'learning_rate', 'counts', 'validation_normalized_mae')}
    if args.evaluate_only:
        native_path = args.out / 'test_predictions_native.json'
        source_binding = dict(cache=str(test_cache.resolve()),
                              cache_config_sha256=data_hash(test_cache / 'config.json'),
                              adapter_sha256=data_hash(args.out / 'adapter' / 'adapter_model.safetensors'))
        native_receipt = args.out / 'test_native_receipt.json'
        if native_path.is_file() and native_receipt.is_file():
            if json.loads(native_receipt.read_text()) != source_binding:
                raise ValueError('Existing native predictions use a different model or cache')
            test = json.loads(native_path.read_text())
        else:
            test = list(evaluate(model, base, list(blocks(splits['test'], test_labels, test_cache)), args.batch_size))
            write_json(native_path, test)
            write_json(native_receipt, source_binding)
        if [row['id'] for row in test] != [row['id'] for row in splits['test']]:
            raise ValueError('Saved native test prediction IDs differ from the frozen cohort')
        if args.native_only:
            score = dict(**metadata, test=summarize(test))
            write_json(args.out / 'metrics_native.json', score)
            print(json.dumps(score['test']['all']), flush=True)
            return
    else:
        test = list(evaluate(model, base, list(blocks(splits['test'], test_labels, test_cache)), args.batch_size))
    if args.empty_test_cache is not None:
        empty = evaluate(model, base, list(blocks(splits['test'], test_labels, args.empty_test_cache)), args.batch_size)
        for raw, blank in zip(test, empty, strict=True):
            if raw['id'] != blank['id']:
                raise ValueError('Empty and native test windows do not align')
            raw['lora_empty_mae'] = blank['lora_mae']
            raw['predictions_empty'] = blank['predictions']
            raw['published_coco_empty_mae'] = blank['published_coco_mae']
    write_json(args.out / 'test_predictions.json', test)
    score = dict(**metadata, test=summarize(test))
    write_json(args.out / 'metrics.json', score)
    print(json.dumps(score['test']['all']), flush=True)


def train(args):
    splits = select_windows(args)
    labels = load_labels(args.labels, {'train', 'validation'})
    train_records = list(blocks(splits['train'], labels, args.cache))
    validation_records = list(blocks(splits['validation'], labels, args.cache))
    args.out.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    base = Chronos2Model.from_pretrained(checkpoint('chronos_base'),
                                         device_map=args.device, torch_dtype=torch.float32, local_files_only=True)
    target_modules = ['output_patch_embedding.output_layer'] + [f'self_attention.{p}' for p in ('q', 'k', 'v', 'o')]
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, target_modules=target_modules))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
    best_score, best_weights = float('inf'), None
    for epoch in range(args.epochs):
        random.shuffle(train_records)
        model.train()
        for step, group in enumerate(batches(train_records, args.batch_size), 1):
            optimizer.zero_grad(set_to_none=True)
            target = torch.from_numpy(np.stack([r['y'] for r in group])).to(args.device)
            prediction = forecast(model, base, group)
            loss = torch.mean((prediction.float() - target) ** 2)
            if not loss.isfinite():
                raise ValueError(f'Nonfinite loss at epoch {epoch + 1}, step {step}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if step == 1 or step % 20 == 0:
                print('epoch', epoch + 1, 'step', step, 'loss', float(loss.detach()), flush=True)
        score = float(np.mean([r['lora_mae'] for r in evaluate(model, base, validation_records, args.batch_size)]))
        print('validation', epoch + 1, score, flush=True)
        if score < best_score:
            best_score = score
            best_weights = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
    if best_weights is None:
        raise ValueError('No finite validation checkpoint')
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in best_weights:
                param.copy_(best_weights[name])
    adapter_dir = args.out / 'adapter'
    model.save_pretrained(adapter_dir)
    adapter_config = adapter_dir / 'adapter_config.json'
    metadata = json.loads(adapter_config.read_text())
    metadata.update(base_model_name_or_path='amazon/chronos-2', revision=REVISIONS['chronos_revision'])
    write_json(adapter_config, metadata)
    details = dict(seed=args.seed, epochs=args.epochs, learning_rate=args.learning_rate,
                   inputs_sha256=data_hash(args.inputs), labels_sha256=data_hash(args.labels),
                   counts={phase: len(rows) for phase, rows in splits.items()},
                   validation_normalized_mae=best_score)
    write_json(args.out / 'fit_receipt.json', details)
    if not args.fit_only:
        evaluate_test(args, splits, model, base, details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'labels', 'cache', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--fit-only', action='store_true')
    mode.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--native-only', action='store_true')
    parser.add_argument('--test-cache', type=Path)
    parser.add_argument('--empty-test-cache', type=Path)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--learning-rate', type=float, default=1e-5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--limit-per-split', type=int)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.native_only and not args.evaluate_only:
        parser.error('Native-only scoring requires --evaluate-only')
    (test_saved if args.evaluate_only else train)(args)


if __name__ == '__main__':
    main()
