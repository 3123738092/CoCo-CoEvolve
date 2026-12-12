"""Audit the matched first step, full lineages, and paired R100/F5 endpoints."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys

from run_queue import MODES, ROOT, ROUTES, write_json


def read(path):
    return json.loads(path.read_text())


def digest(path):
    total = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            total.update(block)
    return total.hexdigest()


def adapter_hash(path):
    total = hashlib.sha256()
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        total.update(name.encode())
        with (path / name).open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                total.update(block)
    return total.hexdigest()


def checked_step(folder, step, judge):
    row = read(folder / f"step-{step:06d}.json")
    if row["step"] != step or row["judge"] != judge or len(row["groups"]) != 4:
        raise ValueError(f"Unexpected judge, update, or window count at {folder}/{step}")
    for group in row["groups"]:
        if any(len(group[field]) != 8 for field in ("advantages", "parse_methods", "anchor_parse_methods")):
            raise ValueError(f"Expected 8 candidates and 8 anchors at {folder}/{step}")
    return row


def check_double_anchor(row):
    for group in row["groups"]:
        anchor = group["anchor_mae"]
        if len(anchor) != 2 or len(anchor[0]) != 8 or len(anchor[1]) != 8:
            raise ValueError("Incomplete double-anchor readout")
        for a, b, realized in zip(*anchor, group["rollout_mae"], strict=True):
            if not math.isclose((a+b)/2, realized, abs_tol=1.e-12, rel_tol=0.):
                raise ValueError("The GRPO readout differed from the mean of the two anchor errors")


def first():
    r0 = read(ROOT / "start/r0_receipt.json")
    state = read(ROOT / "start/shared_first_samples.json")
    groups = {}
    for mode in MODES:
        folder = ROOT / "prefix" / mode / "updates-20"
        branch = read(folder / "branch.json")
        if (branch["start_step"] != 0 or branch["reward"] != mode or branch["judge"] != "F0"
                or branch["judge_adapter_sha256"] is not None
                or branch["parent_weights_sha256"] != r0["r0_weights_sha256"]
                or branch["optimizer_sha256"] != r0["state_sha256"]):
            raise ValueError(f"The first-step lineage changed for {mode}")
        row = checked_step(folder, 1, "F0")
        if digest(folder / "checkpoint-000001/adapter/adapter_model.safetensors") != row["adapter_sha256"]:
            raise ValueError("R1 checkpoint does not match its receipt")
        groups[mode] = row
    a, b = (groups[mode] for mode in MODES)
    keys = ("id", "samples_sha256", "anchor_samples_sha256")
    if a["sampling"] != b["sampling"] or a["sampling"] != state["sampling"]:
        raise ValueError("Initial on-policy sample receipts differ")
    if any(x[k] != y[k] for x, y in zip(a["groups"], b["groups"], strict=True) for k in keys):
        raise ValueError("First-step treatments saw different candidates or anchors")
    if len({r0["r0_weights_sha256"], a["adapter_sha256"], b["adapter_sha256"]}) != 3:
        raise ValueError("Expected two real, different R updates from the untouched R0")
    check_double_anchor(a)
    proof = dict(r0=r0, judge="F0", windows=4, candidates_per_window=8, anchors_per_window=8,
                 r1_weights={name: row["adapter_sha256"] for name, row in groups.items()},
                 sample_sha256=digest(ROOT / "start/shared_first_samples.json"))
    write_json(ROOT / "first_step_audit.json", proof)


def verify_f(path, parent, reasoner):
    receipt = read(path / "fit_receipt.json")
    if receipt["parent"] != parent or receipt["rollout_receipt"]["adapter_revision"] != reasoner:
        raise ValueError(f"Incorrect F parent or upstream reasoner at {path}")
    if receipt["updates"] != 320 or receipt["train_windows"] != 5110:
        raise ValueError(f"Unexpected F training budget at {path}")
    fingerprint = adapter_hash(path / "adapter")
    if receipt["adapter_sha256"] != fingerprint:
        raise ValueError(f"F weights differ from their fit receipt at {path}")
    return fingerprint


def verify_r_block(folder, start, end, parent, judge, mode):
    branch = read(folder / "branch.json")
    if (branch["start_step"] != start or branch["target_step"] != end or branch["reward"] != mode
            or branch["parent_weights_sha256"] != digest(parent / "adapter/adapter_model.safetensors")
            or branch["optimizer_sha256"] != digest(parent / "state.pt")
            or branch["judge_adapter_sha256"] != (judge if judge != "F0" else None)):
        raise ValueError(f"Wrong R lineage at {folder}")
    schedule = []
    for step in range(start + 1, end + 1):
        row = checked_step(folder, step, judge)
        if mode == "group_mc":
            check_double_anchor(row)
        elif any("anchor_mae" in group for group in row["groups"]):
            raise ValueError("Single-trajectory control used group scoring")
        schedule.append([group["id"] for group in row["groups"]])
    end_path = folder / f"checkpoint-{end:06d}"
    if digest(end_path / "adapter/adapter_model.safetensors") != row["adapter_sha256"]:
        raise ValueError("Final R weights differ from their receipt")
    return end_path, schedule


def verify_route_training(route, mode, shared, first_schedule):
    path = ROOT / route / mode
    r, f = shared, "F0"
    plan = list(first_schedule)
    for round in range(1, 6):
        end = 20 * round
        if round > 1:
            r, windows = verify_r_block(path / f"updates-{end}", end-20, end, r,
                                        f if route == "alternating" else "F0", mode)
            plan.extend(windows)
        if route == "alternating":
            f = verify_f(path / f"F{round}", f, adapter_hash(r / "adapter"))
    if route == "sequential":
        r100 = adapter_hash(r / "adapter")
        for round in range(1, 6):
            f = verify_f(path / f"F{round}", f, r100)
    return r, f, plan


def training(route, mode):
    if route not in ROUTES or mode not in MODES:
        raise ValueError(f"Unknown experiment arm: {route}/{mode}")
    r0 = ROOT / "start/checkpoint-000000"
    shared, schedule = verify_r_block(ROOT / "prefix" / mode / "updates-20", 0, 20, r0, "F0", mode)
    return verify_route_training(route, mode, shared, schedule)


def final():
    first()
    r0 = ROOT / "start/checkpoint-000000"
    arms, metrics, schedule = {}, {}, None
    for mode in MODES:
        shared, first_schedule = verify_r_block(ROOT / "prefix" / mode / "updates-20", 0, 20, r0, "F0", mode)
        for route in ROUTES:
            arm = f"{route}-{mode}"
            path = ROOT / route / mode
            r, f, plan = verify_route_training(route, mode, shared, first_schedule)
            if schedule is not None and schedule != plan:
                raise ValueError("Training-window draws differ across the four arms")
            schedule = plan
            arms[arm] = dict(reasoner=adapter_hash(r / "adapter"), forecaster=f,
                             r_updates=100, f_updates=1600, training_windows=5110)
            for panel, denominator in (("development", 418), ("historical", 1010)):
                for head in ("F0", "F5"):
                    location = path / "evaluation" / panel / head
                    scores = read(location / "scores.json")
                    seal = read(location / "seal.json")
                    if (scores["predictions_sha256"] != digest(location / "predictions.json")
                            or scores["seal_sha256"] != digest(location / "seal.json")
                            or seal["forecaster"] != (f if head == "F5" else "F0")
                            or seal["sources"]["native"]["sampling"]["adapter_revision"] != arms[arm]["reasoner"]):
                        raise ValueError(f"Unsealed {arm} evaluation")
                    for name in ("native/both", "native/M"):
                        values = scores["per_window"][name]
                        if len(values) != denominator:
                            raise ValueError(f"Wrong panel denominator for {arm}/{panel}/{head}")
                        metrics.setdefault((panel, head, name), {})[arm] = values
    panels = {}
    for (panel, head, mask), values in metrics.items():
        identifiers = set(values["alternating-group_mc"])
        if any(set(part) != identifiers for part in values.values()):
            raise ValueError(f"Unmatched evaluation windows at {panel}/{head}/{mask}")
        contrasts = {}
        for a, b in (("alternating-group_mc", "alternating-single_matched"),
                     ("sequential-group_mc", "sequential-single_matched"),
                     ("alternating-group_mc", "sequential-group_mc"),
                     ("alternating-single_matched", "sequential-single_matched")):
            d = [values[b][sid] - values[a][sid] for sid in sorted(identifiers)]
            contrasts[f"{a}_gain_over_{b}"] = dict(nmae_gain=mean(d), win=sum(z > 0 for z in d),
                                                   tie=sum(z == 0 for z in d), loss=sum(z < 0 for z in d))
        interaction = [(values["alternating-single_matched"][sid] - values["alternating-group_mc"][sid])
                       - (values["sequential-single_matched"][sid] - values["sequential-group_mc"][sid])
                       for sid in sorted(identifiers)]
        panels[f"{panel}/{head}/{mask}"] = dict(windows=len(identifiers),
                                                nmae={arm: mean(v.values()) for arm, v in values.items()},
                                                contrasts=contrasts,
                                                reward_by_schedule_interaction=mean(interaction))
    write_json(ROOT / "final_comparison.json", dict(arms=arms, panels=panels, window_draws=schedule))


if __name__ == "__main__":
    {"first": first, "training": training, "final": final}[sys.argv[1]](*sys.argv[2:])
