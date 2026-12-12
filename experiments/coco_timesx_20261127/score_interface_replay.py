"""Measure which TimesX candidates each frozen interface selects."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import fmean
import sys

sys.path.insert(0, str(Path(__file__).with_name('coevolve_validation_20261127')))
from score_judge_probe import errors, order, relation, winners


MODES = ('single_m', 'ensemble_m', 'ensemble_mc')
OFFICIAL_PARSE = {'last_line_csv', 'regex_last_k'}


def score_window(row, target):
    scale = (row['history_std'] or 1.) + 1e-8
    losses = {f'{judge}_{mode}': errors(row[f'{judge}_{mode}'], target, scale)
              for judge in ('f0', 'f1') for mode in MODES}
    references = dict(published=errors(row['published_ensemble_mc'], target, scale),
                      trajectory=errors(row['candidate'], target, scale),
                      median=errors(row['ensemble_median'], target, scale))
    selections = {key: winners(values) for key, values in losses.items()}
    distribution = {}
    for key, best in selections.items():
        distribution[key] = dict(indices=best, judge_spread=max(losses[key]) - min(losses[key]),
                                 regret={ref: fmean(values[i] for i in best) - min(values)
                                         for ref, values in references.items()})
    comparisons = {}
    for mode in MODES:
        before, after = distribution[f'f0_{mode}'], distribution[f'f1_{mode}']
        comparisons[mode] = dict(
            relation=relation(before['indices'], after['indices']),
            delta={ref: after['regret'][ref] - before['regret'][ref] for ref in references},
        )
    for judge in ('f0', 'f1'):
        for before, after in zip(MODES[:-1], MODES[1:], strict=True):
            key = f'{judge}:{before}->{after}'
            left, right = losses[f'{judge}_{before}'], losses[f'{judge}_{after}']
            flips = [order(left[a], left[b]) * order(right[a], right[b])
                     for a, b in combinations(range(4), 2)]
            comparisons[key] = dict(relation=relation(winners(left), winners(right)),
                                    reversed_pairs=flips.count(-1), comparable_pairs=6 - flips.count(0))
    metadata = {key: row[key] for key in ('id', 'series', 'source', 'first_target_day',
                                         'last_target_day', 'parse_methods')}
    return dict(**metadata, selections=distribution, comparisons=comparisons)


def summary(rows):
    if not rows:
        return {}
    scores = {}
    for metric in rows[0]['comparisons']:
        values = [row['comparisons'][metric] for row in rows]
        result = dict(relations=Counter(v['relation'] for v in values))
        if metric in MODES:
            result['delta'] = {key: fmean(v['delta'][key] for v in values)
                               for key in values[0]['delta']}
            result['published_wins_ties_losses'] = [
                sum(order(v['delta']['published'], 0.) == outcome for v in values)
                for outcome in (-1, 0, 1)
            ]
            result['mean_regret'] = {
                judge: {key: fmean(r['selections'][f'{judge}_{metric}']['regret'][key] for r in rows)
                        for key in values[0]['delta']}
                for judge in ('f0', 'f1')
            }
        else:
            result.update(reversed_pairs=sum(v['reversed_pairs'] for v in values),
                          comparable_pairs=sum(v['comparable_pairs'] for v in values))
        scores[metric] = result
    return dict(windows=len(rows), series=len({r['series'] for r in rows}),
                target_blocks=len({(r['first_target_day'], r['last_target_day']) for r in rows}),
                comparisons=scores)


def read_aligned(path, ids):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    data = {row['id']: row for row in rows}
    if len(rows) != len(data) or set(data) != set(ids):
        raise ValueError(f'{path}: incorrect or duplicated development IDs')
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('predictions', 'seal', 'manifest', 'targets'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    seal = json.loads(args.seal.read_bytes())
    for key, path in (('sha256', args.predictions), ('manifest_sha256', args.manifest)):
        if sha256(path.read_bytes()).hexdigest() != seal[key]:
            raise ValueError(f'File does not match the frozen seal: {path}')
    ids = json.loads(args.manifest.read_bytes())['ids']
    if len(ids) != len(set(ids)) or len(ids) != seal['count']:
        raise ValueError('Manifest does not match the sealed row count')
    predictions = read_aligned(args.predictions, ids)
    targets = read_aligned(args.targets, ids)
    rows = [score_window(predictions[identity], targets[identity]['values']) for identity in ids]
    sources = sorted({r['source'] for r in rows})
    print(json.dumps(dict(
        prediction_seal=seal, all=summary(rows),
        by_source={s: summary([r for r in rows if r['source'] == s]) for s in sources},
        without_searchtrend=summary([r for r in rows if r['source'] != 'SearchTrend']),
        all_eight_valid=summary([r for r in rows if set(r['parse_methods']) <= OFFICIAL_PARSE]),
        parse_methods=Counter(m for r in rows for m in r['parse_methods']), rows=rows,
    ), allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
