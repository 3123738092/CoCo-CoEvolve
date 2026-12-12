"""Score sealed forecast quantiles for the CiK and TimeMMD embedding panels."""
import argparse
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean
import sys

import numpy as np
import pyarrow.parquet as pq

from data import digest, read_json, read_rows, save
from freeze_panels import CIK_SHA, SCORER_SHA


def aligned(panel, run):
    seal = read_json(run / "prediction_seal.json")
    frozen = read_json(Path("data/freeze.json"))["panels"][panel]
    pred_path = run / "predictions.jsonl"
    if (seal["panel"], seal["inputs_sha256"], seal["predictions_sha256"]) != (
            panel, frozen["hashes"]["inputs"], digest(pred_path)):
        raise ValueError("Prediction seal is detached from frozen benchmark inputs")
    inputs = Path("data/inputs") / f"{panel}.jsonl"
    targets = Path("data/labels") / f"{panel}.jsonl"
    if digest(inputs) != frozen["hashes"]["inputs"] or digest(targets) != frozen["hashes"]["labels"]:
        raise ValueError("Frozen evaluation panel changed")
    levels = np.asarray(seal["quantile_levels"], dtype=float)
    if (levels.ndim != 1 or not np.isfinite(levels).all() or len(levels) < 2
            or np.any(np.diff(levels) <= 0) or not (0 < levels[0] < .5 < levels[-1] < 1)):
        raise ValueError("Need ordered predictive quantile levels covering the median")
    result, seen = [], set()
    for x, y, row in zip(read_rows(inputs), read_rows(targets), read_rows(pred_path), strict=True):
        if row["id"] != x["id"] or row["id"] != y["id"] or row["id"] in seen:
            raise ValueError("Prediction row order or identity differs")
        q = np.asarray(row["quantiles"], dtype=float)
        if q.shape != (len(levels), len(y["values"])) or not np.isfinite(q).all():
            raise ValueError(f"Invalid quantile forecast for {row['id']}")
        result.append((x, np.asarray(y["values"], dtype=float), np.sort(q, axis=0)))
        seen.add(row["id"])
    if len(result) != frozen["windows"]:
        raise ValueError("Incomplete prediction denominator")
    return levels, result


def draw(levels, quantiles, probabilities):
    return np.stack([np.interp(probabilities, levels, col) for col in quantiles.T], axis=1)


def score_cik(levels, records):
    source = Path("public/cik_test.parquet")
    scorer = Path("public/cik_rcrps.py")
    if digest(source) != CIK_SHA or digest(scorer) != SCORER_SHA:
        raise ValueError("CiK release or scorer changed")
    sys.path.insert(0, str(scorer.parent.resolve()))
    import cik_rcrps
    # The author script documents that the variance term can be skipped. The point score is unchanged.
    cik_rcrps.weighted_sum_crps_variance = lambda **_: 0.0
    entries = {f"cik/{e['name']}::{e['seed']}": e for e in pq.read_table(source).to_pylist()}
    probabilities = (np.arange(51) + 0.5) / 51
    per_window, by_task = {}, defaultdict(list)
    weighted_sum, total_weight = 0.0, Fraction(0)
    for x, _, q in records:
        e = entries[x["id"]]
        result = cik_rcrps.roi_crps(entry=e, forecast=draw(levels, q, probabilities))
        raw = float(result["metric"])
        if not np.isfinite(raw):
            raise ValueError(f"Nonfinite CiK scorer at {x['id']}")
        capped, weight = min(raw, 5.0), Fraction(e["weight"])
        per_window[x["id"]] = capped
        by_task[x["domain"]].append(capped)
        total_weight += weight
        weighted_sum += float(weight) * capped
    return dict(rcrps=weighted_sum / float(total_weight), samples=51,
                tasks={key: mean(vals) for key, vals in sorted(by_task.items())},
                per_window=per_window)


def score_timemmd(levels, records):
    by_domain, per_window = defaultdict(list), {}
    for x, y, q in records:
        pred = draw(levels, q, np.array([.5]))[0]
        std = float(np.std(x["history"], dtype=np.float64)) or 1.0
        raw = float(np.mean(np.abs(y - pred)))
        loss = dict(mae=raw, nmae=raw / std)
        by_domain[x["domain"]].append(loss)
        per_window[x["id"]] = loss
    domains = {domain: dict(windows=len(vals), nmae=mean(v["nmae"] for v in vals),
                            mae=mean(v["mae"] for v in vals))
               for domain, vals in sorted(by_domain.items())}
    return dict(nmae_series_equal=mean(v["nmae"] for v in domains.values()),
                nmae_window_equal=mean(v["nmae"] for v in per_window.values()),
                domains=domains, per_window=per_window)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("cik", "timemmd"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    levels, records = aligned(args.panel, args.run)
    score = score_cik if args.panel == "cik" else score_timemmd
    result = score(levels, records)
    result.update(window_count=len(records),
                  prediction_seal_sha256=digest(args.run / "prediction_seal.json"))
    save(args.run / "scores.json", result)
    metric = result.get("rcrps", result.get("nmae_series_equal"))
    print(args.panel, "windows", len(records), "score", metric, flush=True)


if __name__ == "__main__":
    main()
