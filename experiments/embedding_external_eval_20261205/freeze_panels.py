"""Freeze author-released external test inputs and separate score-only targets."""
from collections import Counter
from io import StringIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data import digest, save, save_rows

CIK_SHA = "f04bebe14b792bb47acfd3dccacb8469ac49f98eb601880e640407e177caad60"
SCORER_SHA = "635bbc46f49d980ae96b07b45dc7b0241b5771822ff20d39d4f6e976d4acf78b"
TIME_REV = "b0445d0bec3916ff37dce051fe258fac370d2c92"
TIME_SOURCE = Path("/path/to/research/kairos/runs/coco_timesx_20261127/hf/hub") / (
    f"datasets--SWARM-Lab--CoCo-Eval/snapshots/{TIME_REV}/data/timemmd/test.parquet")
GEOMETRY = {
    "agriculture": (8, 6), "climate": (36, 12), "economy": (8, 6), "energy": (36, 12),
    "environment": (96, 48), "security": (8, 6), "socialgood": (8, 6), "traffic": (8, 6),
}


def normalize_dates(index):
    return [pd.Timestamp(t).isoformat() for t in index]


def frame(history, future, annotations, identity, domain):
    if not history.index.is_monotonic_increasing or not future.index.is_monotonic_increasing:
        raise ValueError(f"Unordered timestamps: {identity}")
    if not history.index.is_unique or not future.index.is_unique or history.index[-1] >= future.index[0]:
        raise ValueError(f"Invalid forecast split: {identity}")
    x, y = history.to_numpy(dtype=float), future.to_numpy(dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"Nonfinite {identity}")
    dates, future_dates = normalize_dates(history.index), normalize_dates(future.index)
    row = dict(id=identity, domain=domain, history=x.tolist(), history_timestamps=dates,
               forecast_timestamps=future_dates, native_annotations=annotations)
    return row, dict(id=identity, values=y.tolist())


def cik(data):
    for entry in pd.read_parquet(data).to_dict("records"):
        xs = pd.read_json(StringIO(entry["past_time"])).iloc[:, -1]
        ys = pd.read_json(StringIO(entry["future_time"])).iloc[:, -1]
        key = f"cik/{entry['name']}::{entry['seed']}"
        parts = [f"{k.capitalize()}: {entry[k]}" for k in ("background", "scenario", "constraints")
                 if isinstance(entry[k], str) and entry[k].strip()]
        yield frame(xs, ys, [None] * (len(xs) - 1) + ["\n".join(parts)], key, entry["name"])


def timemmd(data):
    tbl = pd.read_parquet(data)
    if {name.split("/")[-1] for name in tbl.dataset_id} != GEOMETRY.keys():
        raise ValueError("TimeMMD source domains changed")
    for key, series in tbl.groupby("dataset_id", sort=True):
        series = series.set_index(pd.to_datetime(series.timestamp, format="mixed")).sort_index()
        domain = key.split("/")[-1]
        past, horizon = GEOMETRY[domain]
        offset = (len(series) - past) % horizon
        for origin in range(past + offset, len(series) - horizon + 1, horizon):
            h, f = series.iloc[origin - past:origin], series.iloc[origin:origin + horizon]
            text = [x if isinstance(x, str) and x.strip() and x.strip().lower() not in {"none", "na", "nan"}
                    else None for x in h.text]
            sid = f"{key}::{f.index[0].date()}"
            yield frame(h.target, f.target, text, sid, domain)


def main():
    source = Path("public/cik_test.parquet")
    if digest(source) != CIK_SHA or digest(Path("public/cik_rcrps.py")) != SCORER_SHA:
        raise ValueError("Pinned CiK artifacts changed")
    panels = {}
    for name, data, draft in (("cik", source, cik), ("timemmd", TIME_SOURCE, timemmd)):
        examples = list(draft(data))
        inputs, labels = zip(*examples, strict=True)
        if len(inputs) != len({r["id"] for r in inputs}) or (name == "cik" and len(inputs) != 355):
            raise ValueError(f"Invalid {name} denominators")
        paths = {part: Path("data") / part / f"{name}.jsonl" for part in ("inputs", "labels")}
        for path, rows in zip(paths.values(), (inputs, labels), strict=True):
            save_rows(path, rows)
        panels[name] = dict(windows=len(inputs), source_sha256=digest(data),
                            domain_counts=dict(Counter(row["domain"] for row in inputs)),
                            geometry_counts=dict(Counter(f'{len(row["history"])}->{len(row["forecast_timestamps"])}'
                                                       for row in inputs)),
                            hashes={part: digest(path) for part, path in paths.items()})
    manifest = dict(cik_release="32da467ade142a16d099675e78b1129745c5ef7d/test",
                    timemmd_release=TIME_REV, timemmd_stride="native horizon, end-aligned",
                    evaluation_scope="embedding comparison",
                    test_only=True, panels=panels)
    save(Path("data/freeze.json"), manifest)
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
