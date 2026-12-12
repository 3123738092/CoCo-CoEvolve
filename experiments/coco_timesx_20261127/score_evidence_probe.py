"""Score the sealed four-condition probe and apply its predeclared gates."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import fmean

from score_interface_replay import MODES, OFFICIAL_PARSE, errors, read_aligned, score_window, summary


CONTROLS = ('no_events', 'wrong_events', 'empty')


def group_rows(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return groups


def aggregate(rows, metric, weights):
    if weights == 'window':
        return fmean(metric(r) for r in rows)
    groups = group_rows(rows, 'source')
    if weights == 'source':
        return fmean(fmean(metric(r) for r in group) for group in groups.values())
    if weights == 'series':
        return fmean(fmean(fmean(metric(r) for r in group) for group in group_rows(source, 'series').values())
                     for source in groups.values())
    raise ValueError(f'Unknown weighting: {weights}')


def evidence_summary(rows, weights='source'):
    return {control: evidence_pair(rows, control, weights) for control in CONTROLS}


def evidence_pair(rows, control, weights):
    raw = aggregate(rows, lambda r: r['selected_without_y']['raw'], weights)
    comparison = aggregate(rows, lambda r: r['selected_without_y'][control], weights)
    return dict(raw_mae=raw, control_mae=comparison, control_minus_raw=comparison-raw,
                relative_gain=(comparison-raw)/comparison if comparison else None)


def credit_delta(row, condition='raw', mode='ensemble_mc'):
    return row['conditions'][condition]['comparisons'][mode]['delta']['published']


def primary_summary(rows, weights='source'):
    return dict(evidence=evidence_summary(rows, weights), credit={
        condition: {mode: aggregate(rows, lambda r: credit_delta(r, condition, mode), weights)
                    for mode in MODES}
        for condition in ('raw', *CONTROLS)
    })


def bootstrap(rows):
    rng = Random(1795961832)
    source_clusters = [list(group_rows(source, 'series').values())
                       for source in group_rows(rows, 'source').values()]
    samples = defaultdict(list)
    for _ in range(2000):
        replicate = [r for clusters in source_clusters for _ in clusters
                     for r in rng.choice(clusters)]
        for condition in CONTROLS[:2]:
            delta = evidence_pair(replicate, condition, 'source')['control_minus_raw']
            samples[condition].append(delta)
        samples['raw_credit'].append(aggregate(replicate, credit_delta, 'source'))
    return {key: [sorted(v)[49], sorted(v)[1949]] for key, v in samples.items()}


def gates(rows):
    pool = primary_summary(rows)
    strata = {source: primary_summary(group) for source, group in group_rows(rows, 'source').items()}
    masks = dict(window=primary_summary(rows, 'window'), series=primary_summary(rows, 'series'),
                 without_searchtrend=primary_summary([r for r in rows if r['source'] != 'SearchTrend']))
    deltas = {key: v['control_minus_raw'] for key, v in pool['evidence'].items()}
    gains = {key: v['relative_gain'] for key, v in pool['evidence'].items()}
    credit = pool['credit']['raw']['ensemble_mc']
    negative_credit_sources = sum(s['credit']['raw']['ensemble_mc'] < 0 for s in strata.values())
    positive_evidence_sources = sum(all(s['evidence'][mode]['control_minus_raw'] > 0 for mode in CONTROLS[:2])
                                    for s in strata.values())
    worst_leave_one_out = max(aggregate(rows[:i] + rows[i+1:], credit_delta, 'source')
                              for i in range(len(rows)))
    evidence_pass = (all(gains[k] is not None and gains[k] >= .005 for k in CONTROLS[:2])
                     and positive_evidence_sources >= 2)
    credit_pass = credit <= -.002 and negative_credit_sources >= 2 and worst_leave_one_out < 0
    stable_evidence = all(deltas[mode] * item['evidence'][mode]['control_minus_raw'] >= 0
                          for mode in CONTROLS[:2] for item in masks.values())
    stable_credit = all(credit * item['credit']['raw']['ensemble_mc'] >= 0 for item in masks.values())
    credit_specific = all(credit < pool['credit'][mode]['ensemble_mc'] for mode in CONTROLS[:2])
    return dict(primary=pool, by_source=strata, alternative_weights=masks,
                bootstrap_95_series_cluster=bootstrap(rows),
                evidence_pass=evidence_pass, credit_pass=credit_pass, evidence_stable=stable_evidence,
                credit_stable=stable_credit, credit_specific=credit_specific,
                positive_evidence_sources=positive_evidence_sources, negative_credit_sources=negative_credit_sources,
                worst_leave_one_out_credit=worst_leave_one_out,
                advance=evidence_pass and credit_pass and stable_evidence and stable_credit and credit_specific)


def label_subset(labels, ids):
    targets = {}
    for line in labels.open('rb'):
        prefix, separator, _ = line.partition(b', "values":')
        if not separator:
            raise ValueError('Unrecognized frozen label format')
        identity = json.loads(prefix + b'}')['id']
        if identity in ids:
            row = json.loads(line)
            if row['split'] != 'validation' or identity in targets:
                raise ValueError('Duplicate or non-development target')
            targets[identity] = dict(id=identity, values=row['values'])
    if set(targets) != set(ids):
        raise ValueError('Some probe targets are missing')
    return targets


def scoring_inputs(args, expected_count, expected_modes):
    manifest_path = args.directory / 'manifest.json'
    predictions = args.directory / 'predictions.jsonl'
    candidates = args.directory / 'candidates.json'
    seal = json.loads((args.directory / 'predictions_seal.json').read_bytes())
    for path, key in ((manifest_path, 'manifest_sha256'), (predictions, 'sha256'),
                      (candidates, 'candidates_sha256')):
        if sha256(path.read_bytes()).hexdigest() != seal[key]:
            raise ValueError(f'Hash mismatch: {path}')
    manifest = json.loads(manifest_path.read_bytes())
    if sha256(args.roles.read_bytes()).hexdigest() != manifest['validation_roles_sha256']:
        raise ValueError('Unexpected validation role manifest')
    roles = {r['id']: r['role'] for r in json.loads(args.roles.read_bytes())['rows']}
    ids = manifest['ids']
    rows = [json.loads(line) for line in predictions.read_bytes().splitlines()]
    modes = manifest['modes']
    pairs = {(r['id'], r['mode']): r for r in rows}
    if len(ids) != expected_count or len(set(ids)) != expected_count or any(roles.get(i) != 'dev' for i in ids):
        raise ValueError('Unexpected development IDs')
    if tuple(modes) != expected_modes or len(rows) != len(pairs) or set(pairs) != {(i, m) for i in ids for m in modes}:
        raise ValueError('Missing or duplicated text conditions')
    if [r['id'] for r in manifest['rows']] != ids:
        raise ValueError('Selection metadata identity order differs from the frozen IDs')
    output_targets = args.directory / 'probe_targets.jsonl'
    targets = label_subset(args.labels, ids)
    output_targets.write_text(''.join(json.dumps(targets[i]) + '\n' for i in ids), encoding='utf-8')
    targets = read_aligned(output_targets, ids)
    return seal, manifest, rows, pairs, targets, sha256(output_targets.read_bytes()).hexdigest()


def scoring_arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('directory', type=Path)
    parser.add_argument('roles', type=Path)
    parser.add_argument('labels', type=Path, help='F1 fit labels, used only to isolate the sealed development IDs')
    return parser.parse_args()


def main():
    args = scoring_arguments(__doc__)
    modes = ('raw', *CONTROLS)
    seal, manifest, rows, pairs, targets, targets_digest = scoring_inputs(args, 48, modes)
    results = []
    for meta in manifest['rows']:
        identity = meta['id']
        condition_scores = {}
        selected_without_y = {}
        for mode in modes:
            raw = pairs[identity, mode]
            row = dict(**raw, series=meta['series'], source=meta['source'],
                       first_target_day=meta['origin'], last_target_day=meta['target_end'])
            target = targets[identity]['values']
            condition_scores[mode] = score_window(row, target)
            scale = (row['history_std'] or 1.) + 1e-8
            selected_without_y[mode] = errors(row['published_ensemble_mc'], target, scale)[0]
        results.append(dict(id=identity, series=meta['series'], source=meta['source'],
                            donor_id=meta['donor_id'], conditions=condition_scores,
                            selected_without_y=selected_without_y))
    sensitivity = [r for r in results if all(set(c['parse_methods']) <= OFFICIAL_PARSE
                                              for c in r['conditions'].values())]
    print(json.dumps(dict(
        seal=seal, targets_sha256=targets_digest,
        decision=gates(results), all_valid_windows=len(sensitivity),
        all_valid_primary=primary_summary(sensitivity) if sensitivity else {},
        parse_methods=Counter(m for row in rows for m in row['parse_methods']),
        finish_reasons_by_condition={mode: Counter(reason for row in rows if row['mode'] == mode
                                                   for reason in row['finish_reasons']) for mode in modes},
        by_condition={m: summary([r['conditions'][m] for r in results]) for m in modes},
        rows=results,
    ), allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
