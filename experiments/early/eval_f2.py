"""Seal 418-window predictions with fixed R40/R20 and F1/F2 weights."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np
import torch
from chronos.chronos2 import Chronos2Model
from coco_ts.adapters import load_adapter

from grpo_online_sampler import adapter_hash
from matched_readout import predict
from prepare import digest, save
from run_coco import checkpoint


def read(path):
    return json.loads(path.read_text())


def main(r40_run, f1_run, f2_run, out):
    evaluation = r40_run / "evaluation"
    cohort_path = evaluation / "prepared/dev_freeze.json"
    cohorts = {r["id"]: r for r in read(cohort_path)["rows"]}
    pinned = read(evaluation / "matched418/seal.json")
    f2_receipt = read(f2_run / "fit_receipt.json")
    source_r40 = read(r40_run / "reward_F1/step-000040.json")
    adapters = {"F1": f1_run / "forecaster/adapter", "F2": f2_run / "adapter"}
    hashes = {f: adapter_hash(path) for f, path in adapters.items()}
    if (len(cohorts) != 418 or any(r["role"] != "dev" for r in cohorts.values())
            or hashes["F1"] != pinned["f1_adapter_sha256"] or hashes["F1"] != f2_receipt["f1_adapter_sha256"]
            or hashes["F2"] != f2_receipt["f2_adapter_sha256"]
            or f2_receipt["r40_weights_sha256"] != source_r40["adapter_sha256"]):
        raise ValueError("F2 evaluation does not match the development cohort or its training lineage")
    records, source_hashes = {}, {}
    for arm, folder in (("R20", "R20"), ("R40", "reward_F1")):
        for mode in ("native", "empty"):
            group = []
            for sid in cohorts:
                path = Path("predictions") / folder / mode / (sha256(sid.encode()).hexdigest() + ".json")
                full = evaluation / path
                source_hashes[str(path)] = digest(full)
                if source_hashes[str(path)] != pinned["covariate_packets"][str(path)]:
                    raise ValueError(f"Frozen development packet changed: {path}")
                item = read(full)
                x = np.asarray(item["context"], dtype=np.float32)
                future = np.asarray(item["future_covariates"], dtype=np.float32)
                if item["id"] != sid or x.shape != (3, 96) or future.shape != (2, 12):
                    raise ValueError(f"Malformed development covariates: {path}")
                group.append(dict(id=sid, history=x, future=np.vstack([np.full(12, np.nan), future]),
                                  mean=item["history_mean"], scale=item["history_std"] or 1.0))
            records[f"{arm}/{mode}"] = group
    out.mkdir(exist_ok=True)
    answers = {}
    for f, path in adapters.items():
        base = Chronos2Model.from_pretrained(checkpoint("chronos_base"), device_map="cuda:0",
                                            dtype=torch.float32, local_files_only=True)
        model = load_adapter(base, path, local_files_only=True)
        answers[f] = predict(model, base, records)
        del model, base
        torch.cuda.empty_cache()
    result_path = out / "predictions.json"
    save(result_path, answers)
    seal = dict(predictions_sha256=digest(result_path), adapters=hashes, windows=len(cohorts),
                dev_freeze_sha256=digest(cohort_path), covariate_packets_sha256=source_hashes)
    save(out / "seal.json", seal)
    labels = {}
    for row in map(json.loads, (f1_run / "fit_labels.jsonl").open()):
        if row["id"] in cohorts:
            if row["split"] != "validation" or row["id"] in labels or len(row["values"]) != 12:
                raise ValueError("Invalid development target")
            labels[row["id"]] = row["values"]
    if labels.keys() != cohorts.keys():
        raise ValueError("Subject IDs in the sealed predictions and development targets differ")
    errors, stats, paired = {}, {}, {}
    for f, predictions in answers.items():
        for condition, data in predictions.items():
            errors[f"{f}/{condition}"] = {
                sid: mean(abs(y - yhat) for y, yhat in zip(labels[sid], row["values"], strict=True)) / row["scale"]
                for sid, row in data.items()
            }
    sources = sorted({row["source"] for row in cohorts.values()})
    for condition, data in errors.items():
        stats[condition] = {}
        for source in ("all", *sources):
            chosen = [data[sid] for sid, row in cohorts.items() if source in ("all", row["source"])]
            stats[condition][source] = dict(windows=len(chosen), normalized_mae=mean(chosen))
    for condition in records:
        a, b = errors["F2/" + condition], errors["F1/" + condition]
        diffs = [a[sid] - b[sid] for sid in cohorts]
        paired[condition] = dict(F2_minus_F1=mean(diffs), wins=sum(x < 0 for x in diffs),
                                 ties=sum(x == 0 for x in diffs), losses=sum(x > 0 for x in diffs))
    save(out / "scores.json", dict(metrics=stats, paired=paired, per_window=errors,
                                  predictions_sha256=seal["predictions_sha256"]))
    print(json.dumps({condition: source["all"] for condition, source in stats.items()}), flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
