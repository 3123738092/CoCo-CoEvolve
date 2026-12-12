"""Read out R20 and both R30 policies through frozen F0 and F1."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from chronos.chronos2 import Chronos2Model
from coco_ts.adapters import load_adapter

from fit_forecaster import forecast
from grpo_online_sampler import adapter_hash
from infer_timesx import batches
from prepare import digest, save
from run_coco import checkpoint


ARMS = ("R20", "reward_F0", "reward_F1")
MODES = ("native", "empty")


def packet_records(run, ids):
    records = {}
    files = {}
    original_seal = run / "dev_predictions_seal.json"
    existing = json.loads(original_seal.read_text())["source_predictions"] if original_seal.exists() else {}
    for arm in ARMS:
        for mode in MODES:
            group = []
            for identity in ids:
                path = run / "predictions" / arm / mode / (sha256(identity.encode()).hexdigest() + ".json")
                key = str(path.relative_to(run))
                files[key] = digest(path)
                if existing and files[key] != existing[key]:
                    raise ValueError(f"Existing covariate packet changed: {key}")
                packet = json.loads(path.read_text())
                history = np.asarray(packet["context"], dtype=np.float32)
                future = np.asarray(packet["future_covariates"], dtype=np.float32)
                if (packet["id"] != identity or packet["mode"] != mode or packet["horizon"] != 12
                        or history.shape != (3, 96) or future.shape != (2, 12)
                        or len(packet["rollouts"]) != 5 or not np.isfinite(history).all()
                        or not np.isfinite(future).all()):
                    raise ValueError(f"Invalid frozen M/C packet: {key}")
                group.append(dict(id=identity, history=history, future=np.vstack([np.full(12, np.nan), future]),
                                  mean=packet["history_mean"], scale=packet["history_std"] or 1.0))
            records[arm + "/" + mode] = group
    return records, files


@torch.inference_mode()
def predict(model, base, records):
    values = {}
    for name, rows in records.items():
        values[name] = {}
        for group in batches(rows, 16):
            prediction = forecast(model, base, group).float().cpu().numpy()
            for row, vector in zip(group, prediction, strict=True):
                native = vector.astype(np.float64) * row["scale"] + row["mean"]
                if not np.isfinite(native).all():
                    raise ValueError(f"Nonfinite prediction for {row['id']}")
                values[name][row["id"]] = {"values": native.tolist(), "scale": row["scale"]}
    return values


def score(predictions, cohorts, labels):
    results, per_window = {}, {}
    for judge, conditions in predictions.items():
        for condition, by_id in conditions.items():
            arm, mode = condition.split("/")
            key = f"{arm}/{judge}/{mode}"
            errors = {sid: mean(abs(y - p) for y, p in zip(labels[sid], value["values"], strict=True)) / value["scale"]
                      for sid, value in by_id.items()}
            per_window[key] = errors
            sources = sorted({row["source"] for row in cohorts.values()})
            results[key] = {}
            for source in ("all", *sources):
                chosen = [errors[sid] for sid, row in cohorts.items() if source in ("all", row["source"])]
                results[key][source] = dict(windows=len(chosen), normalized_mae=mean(chosen))
    comparisons = {}
    for mode in MODES:
        for lhs, rhs in ((f"reward_F0/F0/{mode}", f"R20/F0/{mode}"),
                         (f"reward_F1/F1/{mode}", f"R20/F1/{mode}"),
                         (f"reward_F1/F1/{mode}", f"reward_F0/F0/{mode}")):
            a, b = per_window[lhs], per_window[rhs]
            diffs = [a[sid] - b[sid] for sid in cohorts]
            comparisons[lhs + " vs " + rhs] = dict(delta=mean(diffs), wins=sum(x < 0 for x in diffs),
                                                    ties=sum(x == 0 for x in diffs), losses=sum(x > 0 for x in diffs))
    return dict(metrics=results, paired=comparisons, per_window=per_window)


def main(args):
    frozen = json.loads((args.run / "prepared/dev_freeze.json").read_text())
    if digest(args.run / "prepared/dev_inputs.jsonl") != frozen["input_sha256"]:
        raise ValueError("Development input digest changed")
    cohorts = {row["id"]: row for row in frozen["rows"]}
    if len(cohorts) != len(frozen["rows"]) or any(row["role"] != "dev" for row in cohorts.values()):
        raise ValueError("Unexpected development identities or roles")
    roles_file = args.reference / "coevolve_validation_20261127/validation_roles.json"
    if digest(roles_file) != frozen["roles_sha256"]:
        raise ValueError("Development role map changed")
    adapter = args.reference / "r20_f1_dev_20261127/forecaster/adapter"
    bound = json.loads((args.training / "reward_F1/branch.json").read_text())
    f1_sha = adapter_hash(adapter)
    if f1_sha != bound["f1_adapter_sha256"]:
        raise ValueError("F1 differs from the reward checkpoint")
    args.out.mkdir(exist_ok=True)
    records, source_hashes = packet_records(args.run, cohorts)
    base = Chronos2Model.from_pretrained(checkpoint("chronos_base"), device_map=args.device, dtype=torch.float32,
                                         local_files_only=True).eval().requires_grad_(False)
    predictions = {"F0": predict(base, base, records)}
    fitted = load_adapter(base, adapter, local_files_only=True)
    predictions["F1"] = predict(fitted, base, records)
    path = args.out / "predictions.json"
    save(path, predictions)
    seal = dict(predictions_sha256=digest(path), covariate_packets=source_hashes, f1_adapter_sha256=f1_sha,
                windows=len(cohorts), precision="float32", forecasts="five-rollout M/C")
    save(args.out / "seal.json", seal)
    label_path = args.reference / "r20_f1_dev_20261127/fit_labels.jsonl"
    labels = {}
    for row in map(json.loads, label_path.open()):
        if row["id"] in cohorts:
            if row["split"] != "validation" or len(row["values"]) != 12 or row["id"] in labels:
                raise ValueError("Unexpected development label")
            labels[row["id"]] = row["values"]
    if labels.keys() != cohorts.keys():
        raise ValueError("Missing development labels")
    result = score(predictions, cohorts, labels)
    result["predictions_sha256"] = seal["predictions_sha256"]
    save(args.out / "scores.json", result)
    print(json.dumps({name: data["all"] for name, data in result["metrics"].items()}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "training", "run", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    main(parser.parse_args())
