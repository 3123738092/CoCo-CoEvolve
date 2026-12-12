"""Freeze development and acceptance roles inside the existing TimesX validation split."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re


def digest(content):
    return sha256(content).hexdigest()


def fingerprints(scenario):
    return {
        digest(' '.join(part.casefold().split()).encode())
        for part in re.split(r'<\d+>', scenario)[1:] if part.strip()
    }


def freeze(source, original):
    cutoff = '2025-07-01'
    validation_start = '2025-04-01'
    test_start = '2025-10-01'
    spec = json.loads(original.read_bytes())
    if spec['protocol'] != 'global_complete_target_chronology':
        raise ValueError('Unexpected source freeze protocol')
    for domain in spec['domains'].values():
        if (domain['validation_start'], domain['test_start']) != (validation_start, test_start):
            raise ValueError('Source freeze uses different dates')
    expected = spec['source_file_sha256']
    paths = sorted(source.rglob('*.json'))
    if {p.relative_to(source).as_posix() for p in paths} != set(expected):
        raise ValueError('Source file inventory differs from the original freeze')
    earlier_events = set()
    train_events = set()
    rows = []
    counts = Counter()
    for path in paths:
        key = path.relative_to(source)
        content = path.read_bytes()
        if digest(content) != expected[key.as_posix()]:
            raise ValueError(f'Source hash mismatch: {key}')
        for sample in json.loads(content)['samples']:
            times = sample['future_time']['timestamp']
            start, end = times[0][:10], times[-1][:10]
            if end < validation_start:
                counts['train'] += 1
                train_events.update(fingerprints(sample['scenario']))
            elif validation_start <= start and end < test_start:
                counts['validation'] += 1
                role = 'dev' if end < cutoff else 'acceptance' if start >= cutoff else 'exclude_boundary'
                events = fingerprints(sample['scenario'])
                if role == 'dev':
                    earlier_events.update(events)
                series = key.with_suffix('').as_posix()
                rows.append(dict(id=f"{series}::{sample['idx']}", source=key.parts[0],
                                 series=series, role=role, first=start, last=end, events=events))
            elif start >= test_start:
                counts['test'] += 1
            else:
                counts['exclude_boundary'] += 1
    if dict(counts) != spec['counts'] or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Count or identity mismatch')
    seen = train_events | earlier_events
    for row in rows:
        events = row.pop('events')
        if row['role'] == 'acceptance':
            row['no_exact_event_in_train_or_dev'] = bool(events) and events.isdisjoint(seen)
    rows.sort(key=lambda row: row['id'])
    dev = [row for row in rows if row['role'] == 'dev']
    acceptance = [row for row in rows if row['role'] == 'acceptance']
    if max(row['last'] for row in dev) >= min(row['first'] for row in acceptance):
        raise ValueError('Development and acceptance targets overlap in time')
    per_source = defaultdict(Counter)
    for row in rows:
        per_source[row['source']][row['role']] += 1
    return dict(original_freeze_sha256=digest(original.read_bytes()), validation_cutoff=cutoff,
                original_counts=counts, validation_roles=dict(Counter(r['role'] for r in rows)),
                validation_roles_by_source=per_source, acceptance_no_exact_event_in_train_or_dev=sum(
                    r['no_exact_event_in_train_or_dev'] for r in acceptance), rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('original_freeze', type=Path)
    args = parser.parse_args()
    print(json.dumps(freeze(args.source, args.original_freeze), indent=2))
