"""Commit every formal A checkpoint, then forecast and score held-out TimesX panels."""
import argparse
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from data import digest, labels, read_json, save
from fit_interface import Forecaster, attach_embeddings, predictions, score, source_rows

GROUPS = {"history": ("a_native/history", "native"), "text_native": ("a_native/text", "native"),
          "numeric_native": ("a_native/numeric", "native"), "text_no_events": ("a_no_events/text", "no_events"),
          "numeric_no_events": ("a_no_events/numeric", "no_events")}


def lock(root):
    slots = {}
    for name, (group, condition) in GROUPS.items():
        final_path = root / group / "final_lock.json"
        selection = root / group / "selection.json"
        final = read_json(final_path)
        if (digest(selection) != final["selection_sha256"] or final["condition"] != condition
                or final["interface"] != name.split("_")[0]):
            raise ValueError(f"Formal group seal changed for {name}")
        slots[name] = dict(condition=condition, interface=final["interface"],
                           final_lock_sha256=digest(final_path), checkpoints=final["checkpoints"])
        for points in final["checkpoints"].values():
            for point in points.values():
                path = Path(point["home"]) / point["checkpoint"]
                if digest(path) != point["checkpoint_sha256"]:
                    raise ValueError(f"Formal checkpoint changed at {path}")
    body = dict(groups=slots)
    path = root / "formal_lock.json"
    if path.exists() and read_json(path) != body:
        raise ValueError("Formal checkpoint lock already exists with different content")
    save(path, body)


def seal_predictions(root, data, panel):
    lock_path = root / "formal_lock.json"
    formal = read_json(lock_path)
    output = root / "heldout" / panel
    output.mkdir(parents=True, exist_ok=True)
    manifests = {}
    for name, group in formal["groups"].items():
        source = root / "text_data" if group["interface"] == "text" else data
        path, rows = source_rows(source, panel, group["condition"])
        if group["interface"] == "text":
            attach_embeddings(source, path, rows, "cuda:0")
        prediction_cache = {}
        for endpoint, seeds in group["checkpoints"].items():
            for seed, point in seeds.items():
                ckpt = Path(point["home"]) / point["checkpoint"]
                expected = point["checkpoint_sha256"]
                if digest(ckpt) != expected:
                    raise ValueError(f"Checkpoint changed: {ckpt}")
                out = output / f"{name}__{endpoint}__{seed}.json"
                if expected not in prediction_cache:
                    archived = torch.load(ckpt, map_location="cpu", weights_only=True)
                    model = Forecaster(group["interface"], int(seed), "cuda:0")
                    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
                    if trainable != set(archived["weights"]):
                        raise ValueError("The checkpoint does not contain the required trainable layers")
                    model.load_state_dict(archived["weights"], strict=False)
                    prediction_cache[expected] = predictions(model, rows)
                    del model
                body = dict(group=name, stage=endpoint, seed=seed, condition=group["condition"],
                            checkpoint_sha256=expected, source_sha256=digest(path), values=prediction_cache[expected])
                if out.exists() and read_json(out) != body:
                    raise ValueError(f"Existing predictions differ for {out}")
                save(out, body)
                manifests[out.name] = digest(out)
    save(output / "prediction_seal.json", dict(formal_sha256=digest(lock_path), files=manifests))


def paired_summary(a, b, rows, seed):
    ids = list(a)
    if set(ids) != set(b) or set(ids) != {r["id"] for r in rows}:
        raise ValueError("Paired denominators differ")
    diff = {sid: a[sid] - b[sid] for sid in ids}
    by_cluster = {}
    for row in rows:
        key = row["series"]
        by_cluster.setdefault(key, []).append(diff[row["id"]])
    aggregates = np.array([(sum(v), len(v)) for v in by_cluster.values()])
    rng = np.random.default_rng(seed)
    sample = aggregates[rng.integers(0, len(aggregates), size=(2000, len(aggregates)))].sum(1)
    return dict(delta=mean(diff.values()), lower_95=float(np.quantile(sample[:, 0] / sample[:, 1], .025)),
                upper_95=float(np.quantile(sample[:, 0] / sample[:, 1], .975)),
                series=len(aggregates), windows=len(ids))


def score_panel(root, data, panel):
    output = root / "heldout" / panel
    seal_path = output / "prediction_seal.json"
    seal = read_json(seal_path)
    formal = root / "formal_lock.json"
    if seal["formal_sha256"] != digest(formal):
        raise ValueError("Held-out predictions are detached from the locked experiment")
    files = {}
    for name, expected in seal["files"].items():
        path = output / name
        if digest(path) != expected:
            raise ValueError(f"Prediction seal changed at {name}")
        files[name] = read_json(path)
    _, native_rows = source_rows(data, panel, "native")
    _, none_rows = source_rows(data, panel, "no_events")
    if [r["id"] for r in native_rows] != [r["id"] for r in none_rows]:
        raise ValueError("Held-out evidence arms lack identical windows")
    target = labels(panel, {r["id"] for r in native_rows}, predictions=seal_path)
    scores, by_stage = {}, {}
    for name, record in files.items():
        rows = native_rows if record["condition"] == "native" else none_rows
        scores[name] = score(record["values"], rows, target)
        by_stage.setdefault(record["stage"], {}).setdefault(record["seed"], {})[record["group"]] = scores[name]["per_window"]
    comparisons = {}
    for stage, versions in by_stage.items():
        comparisons[stage] = {}
        for evidence in ("native", "no_events"):
            for name, panel_rows in (("all", native_rows), ("without_SearchTrend", [r for r in native_rows if not r["id"].startswith("SearchTrend/")])):
                ids = [r["id"] for r in panel_rows]
                values = [dict((sid, mean(v[f"{interface}_{evidence}"][sid] for v in versions.values()))
                               for sid in ids) for interface in ("numeric", "text")]
                comparisons[stage][f"{evidence}/{name}"] = paired_summary(*values, panel_rows, 42)
    save(output / "scores.json", dict(prediction_seal_sha256=digest(seal_path), scores=scores,
                                      numeric_minus_text=comparisons))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("lock", "predict", "score"))
    parser.add_argument("--panel", choices=("historical", "acceptance"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    if args.step == "lock":
        lock(args.root)
    elif args.panel is None:
        parser.error("--panel is required for predictions or scoring")
    elif args.step == "predict":
        seal_predictions(args.root, args.data, args.panel)
    else:
        score_panel(args.root, args.data, args.panel)
