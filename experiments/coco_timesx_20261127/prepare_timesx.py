"""Export a chronological split of the native TimesX release."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
import math
import re

FIELDS = ('background', 'scenario', 'holiday_info', 'covariates_info')
PHASES = ('train', 'validation', 'test', 'exclude_boundary')


def digest(content):
    return sha256(content).hexdigest()


def origin_day(timestamp):
    return timestamp[:10]


def assign(start, end, validation, test):
    if end < validation:
        return 'train'
    if validation <= start and end < test:
        return 'validation'
    if test <= start:
        return 'test'
    return 'exclude_boundary'


def cutoffs(rows):
    starts = sorted(row['first_target_day'] for row in rows)
    ends = sorted(row['last_target_day'] for row in rows)
    dates = sorted(set(starts))[1:]
    size = len(rows)
    best = None
    for i, valid in enumerate(dates[:-1]):
        train_count = bisect_left(ends, valid)
        if not train_count:
            continue
        valid_starts = bisect_left(starts, valid)
        spanning_valid_ends = sorted(
            row['last_target_day'] for row in rows
            if row['first_target_day'] < valid <= row['last_target_day']
        )
        for test in dates[i + 1:]:
            test_count = size - bisect_left(starts, test)
            valid_count = (bisect_left(ends, test) - train_count
                           - bisect_left(spanning_valid_ends, test))
            if not valid_count or not test_count:
                continue
            excluded = size - train_count - valid_count - test_count
            objective = (abs(10 * train_count - 8 * size) + abs(10 * valid_count - size)
                         + abs(10 * test_count - size) + 10 * excluded)
            candidate = (objective, excluded, abs(10 * valid_starts - 8 * size), valid, test)
            if best is None or candidate < best:
                best = candidate
    if best is None:
        raise ValueError('A domain has no valid three-way chronological cut')
    return best[-2:]


def inventory(root):
    domains = defaultdict(list)
    hashes, labels = {}, {}
    for path in sorted(root.rglob('*.json')):
        rel = path.relative_to(root)
        if rel.parts[0] not in {'CommodityPrice', 'Currency', 'SearchTrend'}:
            continue
        key = rel.as_posix()
        content = path.read_bytes()
        hashes[key] = digest(content)
        payload = json.loads(content)
        for source in payload['samples']:
            series = rel.with_suffix('').as_posix()
            sample_id = f"{series}::{source['idx']}"
            history, future = source['past_time'], source['future_time']
            hx, ft = history['timestamp'], future['timestamp']
            if (len(hx) != 96 or len(history['value']) != len(hx) or len(ft) != 12
                    or hx != sorted(set(hx)) or ft != sorted(set(ft)) or hx[-1] >= ft[0]
                    or source['date'] != origin_day(ft[0])
                    or not all(math.isfinite(x) for x in history['value'])):
                raise ValueError(f'Invalid history or time grid: {sample_id}')
            if sample_id in labels:
                raise ValueError(f'Duplicate parent: {sample_id}')
            labels[sample_id] = future['value']
            domains[rel.parent.as_posix()].append(dict(
                id=sample_id, domain=rel.parent.as_posix(), series=series, freq=source['freq'],
                first_target_day=origin_day(ft[0]), last_target_day=origin_day(ft[-1]),
                history_timestamps=hx, forecast_timestamps=ft, history=history['value'],
                evidence={k: source[k] for k in FIELDS}, event_count=source['metadata']['event_count'],
            ))
    if not domains:
        raise ValueError('No native TimesX series found')
    return domains, hashes, labels


def write_lines(path, rows):
    with path.open('x', encoding='utf-8') as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def event_fingerprints(row):
    scenario = row['evidence']['scenario']
    events = re.split(r'<\d+>', scenario)[1:] if isinstance(scenario, str) else []
    return {digest(' '.join(event.casefold().split()).encode()) for event in events if event.strip()}


def prepare(root, out, shared_cutoffs=None):
    domains, hashes, labels = inventory(root)
    totals = Counter()
    reports = {}
    assigned = []
    observations = {}
    for domain, rows in sorted(domains.items()):
        validation, test = shared_cutoffs or cutoffs(rows)
        counts = Counter()
        series = defaultdict(set)
        for row in rows:
            phase = assign(row['first_target_day'], row['last_target_day'], validation, test)
            row['split'] = phase
            counts[phase] += 1
            series[phase].add(row['series'])
            assigned.append(row)
            if phase != 'exclude_boundary':
                for timestamp in row['forecast_timestamps']:
                    key = (row['series'], timestamp)
                    if observations.setdefault(key, phase) != phase:
                        raise ValueError(f'Target crosses splits: {key}')
        totals.update(counts)
        reports[domain] = dict(validation_start=validation, test_start=test,
                               counts={p: counts[p] for p in PHASES},
                               series={p: len(series[p]) for p in PHASES},
                               test_series_seen_in_train=len(series['test'] & series['train']))
    earlier_events = set().union(*(event_fingerprints(row) for row in assigned
                                   if row['split'] in {'train', 'validation'}))
    novel_test = Counter()
    for row in assigned:
        events = event_fingerprints(row)
        row['event_fingerprints'] = sorted(events)
        if row['split'] == 'test':
            row['repeat_event_from_fit_or_validation'] = bool(events & earlier_events)
            novel_test[row['domain']] += not row['repeat_event_from_fit_or_validation']
        y = labels[row['id']]
        if len(y) != 12 or not all(math.isfinite(x) for x in y):
            raise ValueError(f"Invalid target values: {row['id']}")
    out.mkdir(parents=True, exist_ok=False)
    write_lines(out / 'inputs.jsonl', assigned)
    write_lines(out / 'labels.jsonl', (dict(id=row['id'], split=row['split'], values=labels[row['id']])
                                      for row in assigned))
    manifest = dict(
        protocol=('global_complete_target_chronology' if shared_cutoffs
                  else 'within_domain_complete_target_chronology'),
        test_without_exact_earlier_event_repeats=dict(novel_test),
        source_series=len(hashes), unique_target_timestamps=len(observations),
        counts={p: totals[p] for p in PHASES}, domains=reports,
        input_sha256=digest((out / 'inputs.jsonl').read_bytes()),
        labels_sha256=digest((out / 'labels.jsonl').read_bytes()), source_file_sha256=hashes,
    )
    (out / 'freeze.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({k: manifest[k] for k in ('source_series', 'counts', 'input_sha256')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--cuts', nargs=2, metavar=('VALIDATION_START', 'TEST_START'))
    args = parser.parse_args()
    if args.cuts and args.cuts[0] >= args.cuts[1]:
        parser.error('validation cutoff must precede test cutoff')
    prepare(args.source, args.out, args.cuts)


if __name__ == '__main__':
    main()
