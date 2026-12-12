"""Freeze predictions before scoring the declared TimesX evaluation split."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean

import numpy as np
import torch
from chronos.chronos2 import Chronos2Model
from coco_ts.adapters import load_adapter

from grpo_online_sampler import adapter_hash
from matched_readout import predict
from history_q50 import forecast_history
from infer_timesx import batches
from prepare import digest, save
from run_coco import checkpoint, read_lines


def mask(rows, which):
    dropped = {"history": ([1, 2], [1, 2]), "M": ([2], [2]), "C": ([1], [1]),
               "both": ([], []), "C_past": ([], [2]), "C_future": ([2], [])}
    past, future = dropped[which]
    for row in rows:
        record = dict(row, history=row["history"].copy(), future=row["future"].copy())
        record["history"][past] = np.nan
        record["future"][future] = np.nan
        yield record


def load_cache(folder, rows, mode, expected_sha):
    config = json.loads((folder / "config.json").read_text())
    if (config["input_sha256"] != expected_sha or config["batch_size"] != 8
            or config["mode"] != mode):
        raise ValueError("Evaluation cache differs from the frozen input protocol")
    records = []
    content = sha256()
    for row in rows:
        sid = row["id"]
        path = folder / (sha256(sid.encode()).hexdigest() + ".json")
        payload = path.read_bytes()
        content.update(sha256(payload).digest())
        item = json.loads(payload)
        if (item["id"] != sid or item["mode"] != mode or len(item["rollouts"]) != 5):
            raise ValueError(f"Evaluation cache identity changed for {sid}")
        history = np.asarray(item["context"], dtype=np.float32)
        future = np.asarray(item["future_covariates"], dtype=np.float32)
        if history.shape != (3, 96) or future.shape != (2, 12) or not (np.isfinite(history).all() and np.isfinite(future).all()):
            raise ValueError(f"Invalid M/C for {sid}")
        records.append(dict(id=sid, history=history, future=np.vstack([np.full(12, np.nan), future]).astype(np.float32),
                            mean=item["history_mean"], scale=item["history_std"] or 1.))
    return records, dict(content_sha256=content.hexdigest(), config_sha256=digest(folder / "config.json"),
                         sampling=config["rollout_receipt"])


@torch.inference_mode()
def predict_history(model, base, group):
    result = {}
    for batch in batches(group, 16):
        values = forecast_history(model, base, batch).float().cpu().numpy()
        for row, vector in zip(batch, values, strict=True):
            native = vector.astype(np.float64) * row["scale"] + row["mean"]
            if not np.isfinite(native).all():
                raise ValueError(f"Nonfinite prediction for {row['id']}")
            result[row["id"]] = {"values": native.tolist(), "scale": row["scale"]}
    return result


def score(predicts, rows, labels, novel=None):
    ids = {row["id"] for row in rows}
    by_source = {"all": ids}
    for row in rows:
        by_source.setdefault(row["id"].split("/")[0], set()).add(row["id"])
    if novel is not None:
        by_source["no_exact_earlier_event_repeat"] = novel
    series_map = {row["id"]: row["series"] for row in rows}
    errors, metrics = {}, {}
    for mode, by_id in predicts.items():
        if set(by_id) != ids:
            raise ValueError("Prediction coverage differs")
        per_window = {sid: mean(abs(y - p) for y, p in zip(labels[sid], value["values"], strict=True)) / value["scale"]
                      for sid, value in by_id.items()}
        errors[mode] = per_window
        metrics[mode] = {}
        for source, subset in by_source.items():
            series = defaultdict(list)
            for sid in sorted(subset):
                series[series_map[sid]].append(per_window[sid])
            metrics[mode][source] = dict(windows=len(subset), series=len(series),
                                        nmae=mean(per_window[sid] for sid in sorted(subset)),
                                        series_equal_nmae=mean(map(mean, series.values())))
    return dict(metrics=metrics, per_window=errors)


def run(args):
    roles = json.loads(args.freeze.read_text())
    input_sha = digest(args.inputs)
    if input_sha != roles["input_sha256"]:
        raise ValueError("Evaluation inputs changed")
    rows = [row for row in read_lines(args.inputs) if row["split"] == args.split]
    expected = 418 if args.split == "validation" else 1010
    ids = {row["id"] for row in rows}
    if len(rows) != expected or len(ids) != expected:
        raise ValueError("Incorrect frozen evaluation denominator")
    if args.split == "validation" and ids != {r["id"] for r in roles["rows"] if r["role"] == "dev"}:
        raise ValueError("Evaluation would include non-development roles")
    predictions, records, sources = {}, {}, {}
    for mode in args.modes:
        records[mode], sources[mode] = load_cache(args.cache / mode, rows, mode, input_sha)
        if args.reasoner and sources[mode]["sampling"]["adapter_revision"] != adapter_hash(args.reasoner):
            raise ValueError("Evaluation sampling checkpoint does not match")
    arguments = dict(cohort_sha256=digest(args.freeze), input_sha256=input_sha, split=args.split,
                     masks=list(args.mask), windows=expected, forecaster=adapter_hash(args.adapter) if args.adapter else "F0",
                     sources=sources)
    args.out.mkdir(parents=True, exist_ok=True)
    seal, path = args.out / "seal.json", args.out / "predictions.json"
    if seal.is_file():
        if json.loads(seal.read_text()) != {**arguments, "predictions_sha256": digest(path)}:
            raise ValueError("Archived predictions do not match this run")
        predictions = json.loads(path.read_text())
    else:
        base = Chronos2Model.from_pretrained(checkpoint("chronos_base"), device_map="cuda:0",
                                             dtype=torch.float32, local_files_only=True).eval().requires_grad_(False)
        model = load_adapter(base, args.adapter, local_files_only=True).eval() if args.adapter else base
        for which in args.mask:
            if which == "history":
                predictions["history"] = predict_history(model, base, next(iter(records.values())))
                continue
            predictions.update(predict(model, base, {f"{mode}/{which}": list(mask(group, which))
                                                     for mode, group in records.items()}))
        save(path, predictions)
        save(seal, {**arguments, "predictions_sha256": digest(path)})
    # This is the first read of scoring targets.
    if digest(args.labels) != args.label_sha:
        raise ValueError("Evaluation label digest changed")
    label_role = re.compile(r'"split"\s*:\s*"' + re.escape(args.split) + r'"')
    labels = {}
    with args.labels.open() as stream:
        for line in stream:
            if not label_role.search(line):
                continue
            row = json.loads(line)
            if row["id"] not in ids or row["split"] != args.split or row["id"] in labels:
                raise ValueError("Unexpected scoring label identity or role")
            labels[row["id"]] = row["values"]
    if set(labels) != ids or any(len(v) != 12 for v in labels.values()):
        raise ValueError("Sealed predictions and target windows differ")
    novel = None
    if args.novel_panel:
        table = json.loads(args.novel_panel.read_text())
        if {row["id"] for row in table} != ids:
            raise ValueError("Novel-event panel identity differs")
        novel = {row["id"] for row in table if row["exact_event_novel"]}
        if len(novel) != 652:
            raise ValueError("Unexpected novel-event denominator")
    output = score(predictions, rows, labels, novel)
    output["predictions_sha256"] = digest(path)
    output["seal_sha256"] = digest(seal)
    save(args.out / "scores.json", output)
    print(args.out, {key: val["all"] for key, val in output["metrics"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "freeze", "labels", "cache", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--novel-panel", type=Path)
    parser.add_argument("--reasoner", type=Path)
    parser.add_argument("--label-sha", required=True)
    parser.add_argument("--split", required=True, choices=("validation", "test"))
    parser.add_argument("--modes", nargs="+", choices=("native", "empty"), default=("native", "empty"))
    parser.add_argument("--mask", nargs="+", choices=("history", "M", "C", "both", "C_past", "C_future"), default=("both",))
    run(parser.parse_args())
