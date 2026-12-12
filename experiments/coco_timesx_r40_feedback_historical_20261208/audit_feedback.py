"""Verify the original matched R40 weights and compare their historical readouts."""

from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import mean
import sys


ARMS = ("reward_F0", "reward_F1")
WINDOWS = 1010


def read(path):
    return json.loads(path.read_text())


def write(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n")
    temp.replace(path)


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def adapter_hash(path):
    h = sha256()
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        h.update(name.encode())
        h.update((path / name).read_bytes())
    return h.hexdigest()


def freeze(root, prompts, inputs, f1):
    source = root.parent / "coco_multiround_twenty_20261130"
    branches = [read(source / arm / "branch.json") for arm in ARMS]
    keys = ("start_step", "steps", "protocol", "r20_weights_sha256", "optimizer_sha256", "f1_adapter_sha256")
    if any(branches[0][key] != branches[1][key] for key in keys):
        raise ValueError("The R40 policies do not have a matched training history")
    branch = branches[0]
    if (branch["start_step"], branch["steps"]) != (20, 20) or adapter_hash(f1) != branch["f1_adapter_sha256"]:
        raise ValueError("Unexpected training budget or frozen F1")
    windows = []
    for step in range(21, 41):
        receipts = [read(source / arm / f"step-{step:06d}.json") for arm in ARMS]
        ids = [[group["id"] for group in rec["groups"]] for rec in receipts]
        if ids[0] != ids[1] or len(ids[0]) != 4:
            raise ValueError(f"Training-window mismatch at {step}")
        for rec, judge in zip(receipts, ("F0", "F1")):
            if (rec["judge"], rec["step"], rec["sampling"]["policy_step"]) != (judge, step, step - 1):
                raise ValueError(f"Reward or policy step mismatch at {step}")
            if any(len(group["rewards"]) != 8 for group in rec["groups"]):
                raise ValueError(f"Training candidate budget changed at {step}")
        if step == 21 and receipts[0]["sampling"]["initial_groups_sha256"] != receipts[1]["sampling"]["initial_groups_sha256"]:
            raise ValueError("The first paired update used different samples")
        windows.extend(ids[0])
    adapters = {}
    for arm in ARMS:
        policy = source / arm / "checkpoint-000040" / "adapter"
        if digest(policy / "adapter_model.safetensors") != read(source / arm / "step-000040.json")["adapter_sha256"]:
            raise ValueError(f"Invalid terminal checkpoint in {arm}")
        adapters[arm] = dict(path=str(policy), sha256=adapter_hash(policy))
    if len({r["sha256"] for r in adapters.values()}) != 2:
        raise ValueError("The two R40 policies have identical weights")
    ids = [json.loads(line)["id"] for line in prompts.open()]
    if len(set(ids)) != len(ids) or len(ids) != WINDOWS:
        raise ValueError("Unexpected historical request cohort")
    plan = dict(adapters=adapters, r20_weights_sha256=branch["r20_weights_sha256"],
                parent_optimizer_sha256=branch["optimizer_sha256"], training_windows=windows,
                prior_r_updates_per_arm=20, prior_r_candidates_per_arm=640,
                new_r_updates=0, new_f_updates=0, historical_windows=WINDOWS, rollouts_per_window=5,
                primary_readout="F1", secondary_readout="F0", evidence="native", masks=["both"],
                f1_sha256=branch["f1_adapter_sha256"], prompt_sha256=digest(prompts), input_sha256=digest(inputs))
    path = root / "plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError("The frozen plan changed")
    write(path, plan)


def compare(root, inputs):
    plan = read(root / "plan.json")
    if digest(inputs) != plan["input_sha256"]:
        raise ValueError("Frozen historical input changed")
    series = {}
    for line in inputs.open():
        row = json.loads(line)
        if row["split"] == "test":
            series[row["id"]] = row["series"]
    if len(series) != WINDOWS:
        raise ValueError("Wrong historical denominator")
    panels = {}
    for head in ("F1", "F0"):
        losses = {}
        for arm in ARMS:
            path = root / arm / head
            score, seal = (read(path / name) for name in ("scores.json", "seal.json"))
            if (score["seal_sha256"] != digest(path / "seal.json")
                    or score["predictions_sha256"] != seal["predictions_sha256"]
                    or seal["predictions_sha256"] != digest(path / "predictions.json")
                    or seal["sources"]["native"]["sampling"]["adapter_revision"] != plan["adapters"][arm]["sha256"]
                    or seal["forecaster"] != (plan["f1_sha256"] if head == "F1" else "F0")):
                raise ValueError(f"Unexpected prediction seal in {arm}/{head}")
            losses[arm] = score["per_window"]["native/both"]
            if losses[arm].keys() != series.keys():
                raise ValueError(f"Unexpected evaluation IDs in {arm}/{head}")
        control, treatment = (losses[arm] for arm in ARMS)
        gains = [control[sid] - treatment[sid] for sid in sorted(series)]
        by_series = {}
        for sid, gain in zip(sorted(series), gains):
            by_series.setdefault(series[sid], []).append(gain)
        clusters = [(sum(values), len(values)) for values in by_series.values()]
        rng = random.Random(42)
        bootstrap = sorted(sum(s for s, _ in draw) / sum(n for _, n in draw)
                           for draw in (rng.choices(clusters, k=len(clusters)) for _ in range(4000)))
        panels[head] = dict(windows=len(gains), series=len(clusters), fixed_F0_nmae=mean(control.values()),
                            refreshed_F1_nmae=mean(treatment.values()), refresh_gain=mean(gains),
                            refresh_gain_series_bootstrap_95=[bootstrap[100], bootstrap[3899]],
                            wins=sum(d > 0 for d in gains), ties=sum(d == 0 for d in gains),
                            losses=sum(d < 0 for d in gains))
    write(root / "comparison.json", dict(plan_sha256=digest(root / "plan.json"), panels=panels))


if __name__ == "__main__":
    action, root, *parameters = sys.argv[1:]
    {"freeze": freeze, "compare": compare}[action](Path(root), *map(Path, parameters))
