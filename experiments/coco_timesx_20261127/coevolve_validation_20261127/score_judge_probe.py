"""Score sealed native-unit predictions against the 24 development targets."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean
from itertools import combinations


def read_packet(path, expected):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    result = {row['id']: row for row in rows}
    if set(result) != expected or len(result) != len(rows):
        raise ValueError(f'{path} must contain precisely the 24 frozen parents, once each')
    return result


def errors(forecasts, target, scale):
    if len(forecasts) != 4 or len(target) != 12:
        raise ValueError('Expected four candidate forecasts and a 12-step target')
    losses = []
    for forecast in forecasts:
        if len(forecast) != 12 or not all(isfinite(v) for v in [*forecast, *target]):
            raise ValueError('Nonfinite or incomplete forecast or target')
        losses.append(fmean(abs(y - p) for y, p in zip(target, forecast)) / scale)
    return losses


def winners(losses):
    best = min(losses)
    return [i for i, value in enumerate(losses) if isclose(value, best, abs_tol=1e-10, rel_tol=1e-9)]


def relation(first, second):
    if first == second:
        return 'same'
    return 'partial' if set(first).intersection(second) else 'disjoint'


def order(value, other):
    if isclose(value, other, abs_tol=1e-10, rel_tol=1e-9):
        return 0
    return 1 if value > other else -1


def score(row, target):
    std = row['history_std']
    if not isfinite(std) or std < 0:
        raise ValueError('Invalid history scale')
    scale = (std if std > 0 else 1.) + 1e-8
    methods = row['parse_methods']
    if len(methods) != 8:
        raise ValueError('All eight original parse methods are required')
    names = ['f0_m', 'f1_m', 'f0_mc', 'f1_mc', 'published_mc']
    losses = {name: errors(row[name], target, scale) for name in names}
    external = losses['published_mc']
    result = dict(id=row['id'], source=row['id'].split('/')[0], losses=losses,
                  parse_methods=methods)
    for mode in ['m', 'mc']:
        old = winners(losses[f'f0_{mode}'])
        new = winners(losses[f'f1_{mode}'])
        old_loss = fmean(external[i] for i in old)
        new_loss = fmean(external[i] for i in new)
        result[mode] = dict(f0_selected=old, f1_selected=new, relation=relation(old, new),
                            f0_regret=old_loss-min(external), f1_regret=new_loss-min(external),
                            f1_minus_f0_external_mae=new_loss-old_loss)
    for judge in ['f0', 'f1']:
        single, ensemble = losses[judge + '_m'], losses[judge + '_mc']
        pairs = [(order(single[a], single[b]), order(ensemble[a], ensemble[b]))
                 for a, b in combinations(range(4), 2)]
        result[judge + '_m_vs_mc'] = dict(
            top_set_relation=relation(winners(single), winners(ensemble)),
            reversed_pairs=sum(a*b < 0 for a,b in pairs),
            tied_in_either=sum(a*b == 0 for a,b in pairs),
            concordant_pairs=sum(a*b > 0 for a,b in pairs))
    return result


def summarize(rows):
    return {mode: dict(count=len(rows), relations=Counter(r[mode]['relation'] for r in rows),
                       mean_f1_minus_f0_external_mae=fmean(r[mode]['f1_minus_f0_external_mae'] for r in rows))
            for mode in ['m', 'mc']} if rows else {}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('predictions', type=Path, help='Sealed JSONL in native units')
    p.add_argument('expected_sha256', help='SHA-256 committed before opening the targets')
    p.add_argument('probe_targets', type=Path, help='Isolated JSONL with id and values, only the 24 probe IDs')
    args = p.parse_args()
    if sha256(args.predictions.read_bytes()).hexdigest() != args.expected_sha256:
        p.error('Prediction packet differs from the sealed hash')
    ids = json.loads(Path(__file__).with_name('judge_probe_ids.json').read_bytes())['ids']
    predictions = read_packet(args.predictions, set(ids))
    targets = read_packet(args.probe_targets, set(ids))
    rows = [score(predictions[k], targets[k]['values']) for k in ids]
    usable = {'last_line_csv', 'regex_last_k'}
    valid = [r for r in rows if all(m in usable for m in r['parse_methods'])]
    sources = sorted({r['source'] for r in rows})
    print(json.dumps(dict(predictions_sha256=args.expected_sha256, rows=rows, all=summarize(rows),
                          by_source={s:summarize([r for r in rows if r['source']==s]) for s in sources},
                          all_eight_valid=summarize(valid), parse_methods=Counter(
                              m for r in rows for m in r['parse_methods'])), allow_nan=False))


if __name__ == '__main__':
    main()
