"""Bind TimesX examples and preserve one reversible judgment for both interfaces."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re

import numpy as np

RUNS = Path(os.environ.get("FUSION_RUNS", "/path/to/research/kairos/runs"))
REF = RUNS / "coco_timesx_20261127"
OLDER = RUNS / "coco_timesx_r100_20261204"
A_PARENT = OLDER / "fixed_f0"
TRAIN = RUNS / "coco_multiround_ten_20261130/prepared"
DEV = RUNS / "coco_multiround_matched_readout_20261130/prepared"
TRAIN_Y = TRAIN / "train_labels.jsonl"
DEV_Y = REF / "r20_f1_dev_20261127/fit_labels.jsonl"
GLOBAL = REF / "freeze_global"
Y_SHA = {"train": "3f4958293642b3643d18e716ad499855ea6bb3641945c664ef25d863bea9df34",
         "dev": "39c9dd6df07beacc6492ae211878c9ba54df04fc3c58652e87cbab29a0809fed",
         "heldout": "05dbe37101e1725e6288dc45674b3226439e8b03c6ce184dd93c629dd0f3f0a6"}
JUDGMENT_SCALE = 100
BOUND_SD = 16
LINE = re.compile(r"Step (\d\d): forecast ([+-]\d+\.\d\d) sigma; variance (\d+\.\d\d) sigma squared\.")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def identity_hash(sid):
    return sha256(sid.encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def read_rows(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n")
    temp.replace(path)


def save_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def panel_rows(panel):
    if panel == "train":
        path = TRAIN / "train_inputs.jsonl"
        assert digest(path) == read_json(TRAIN / "train_freeze.json")["input_sha256"]
        rows = list(read_rows(path))
        assert len(rows) == 5110 and {r["split"] for r in rows} == {"train"}
    elif panel == "dev":
        path = DEV / "dev_inputs.jsonl"
        freeze = read_json(DEV / "dev_freeze.json")
        assert digest(path) == freeze["input_sha256"]
        rows = list(read_rows(path))
        assert len(rows) == 418 and {r["id"] for r in rows} == {r["id"] for r in freeze["rows"] if r["role"] == "dev"}
    elif panel == "historical":
        path = GLOBAL / "inputs.jsonl"
        assert digest(path) == read_json(GLOBAL / "freeze.json")["input_sha256"]
        rows = [r for r in read_rows(path) if r["split"] == "test"]
        assert len(rows) == 1010
    elif panel == "acceptance":
        path = GLOBAL / "inputs.jsonl"
        assert digest(path) == read_json(GLOBAL / "freeze.json")["input_sha256"]
        roles = json.loads((REF / "coevolve_validation_20261127/validation_roles.json").read_text())
        ids = {r["id"] for r in roles["rows"] if r["role"] == "acceptance"}
        rows = [r for r in read_rows(path) if r["id"] in ids and r["split"] == "validation"]
        assert len(rows) == 438
    else:
        raise ValueError(panel)
    assert len({r["id"] for r in rows}) == len(rows)
    return path, rows


def labels(panel, ids, *, predictions=None):
    if panel not in ("train", "dev"):
        if predictions is None or not predictions.is_file():
            raise ValueError("Held-out prediction seal is required before opening labels")
    source = {"train": TRAIN_Y, "dev": DEV_Y}.get(panel, GLOBAL / "labels.jsonl")
    assert digest(source) == Y_SHA.get(panel, Y_SHA["heldout"])
    split = {"train": "train", "dev": "validation", "historical": "test", "acceptance": "validation"}[panel]
    selected = {}
    for row in read_rows(source):
        sid = row["id"]
        if sid not in ids:
            continue
        if row["split"] != split or sid in selected or len(row["values"]) != 12:
            raise ValueError(f"Invalid label role or shape for {sid}")
        selected[sid] = row["values"]
    if set(selected) != set(ids):
        raise ValueError("Missing labels for frozen IDs")
    return selected


def render(judgment):
    return "\n".join(f"Step {i:02d}: forecast {m / 100:+.2f} sigma; variance {c / 100:.2f} sigma squared."
                     for i, (m, c) in enumerate(zip(*judgment, strict=True), 1))


def parse_render(text):
    values = [[], []]
    for index, line in enumerate(text.splitlines(), 1):
        match = LINE.fullmatch(line)
        if match is None or int(match[1]) != index:
            raise ValueError("Text loses step identity or numeric precision")
        for dest, value in zip(values, match.groups()[1:], strict=True):
            dest.append(int(round(float(value) * JUDGMENT_SCALE)))
    if any(len(row) != 12 for row in values):
        raise ValueError("Text does not represent twelve steps")
    return values


def judgment(trajectories, center, scale):
    z = (np.asarray(trajectories, dtype=np.float64) - center) / scale
    bounded = np.clip(z, -BOUND_SD, BOUND_SD)
    values = [np.median(bounded, axis=0), np.var(bounded, axis=0)]
    return np.rint(np.asarray(values) * JUDGMENT_SCALE).astype(int).tolist(), int(np.sum(z != bounded))


def native_paths(panel):
    ready = A_PARENT / "R100"
    if panel == "train":
        return (RUNS / "coco_multiround_f2_20261130/prompts/native_train.jsonl",
                ready / "train_raw/native_train")
    if panel == "dev":
        return (RUNS / "coco_multiround_matched_readout_20261130/prompts/native.jsonl",
                ready / "development/raw/native")
    if panel == "historical":
        return (OLDER / "imports/coco_timesx_history1010_matched_20261202/prompts/native.jsonl",
                ready / "historical/raw/native")
    raise ValueError(f"No archived native requests for {panel}")


def export_requests(out, panel, condition):
    from freeze_evidence_probe import scenario_parts, with_mode
    from infer_timesx import batch_inputs

    _, rows = panel_rows(panel)
    source = dict((r["id"], r) for r in read_rows(native_paths(panel)[0])) if panel != "acceptance" else {}
    records = []
    for row in rows:
        sid = row["id"]
        edited = row
        if condition == "no_events":
            edited = with_mode(row, row, "no_events")
            if scenario_parts(edited)[1]:
                raise ValueError(f"Event deletion failed for {sid}")
        normalized, _, prompts = batch_inputs([edited], "native")
        if normalized[0][0].shape != (96,):
            raise ValueError(f"Unexpected history for {sid}")
        if condition == "native" and source and source[sid]["prompt"] != prompts[0]:
            raise ValueError(f"Native prompt changed for {sid}")
        records.append(dict(id=sid, mode=condition, prompt=prompts[0],
                            seed=source[sid]["seed"] if source else int(identity_hash(sid)[:7], 16) + 42))
    save_rows(out, records)


def prepare(out, panel, condition, requests, raw):
    from coco_ts.model import normalize_history
    from coco_ts.parsing import parse_forecast
    from grpo_online_sampler import adapter_hash
    from run_coco import REVISIONS

    path, rows = panel_rows(panel)
    requests = Path(requests)
    config = read_json(raw / "config.json")
    reasoner = adapter_hash(A_PARENT / "updates-100/checkpoint-000100/adapter")
    expected = (digest(requests), reasoner, REVISIONS["llm_revision"], 5, 256, 1.0)
    if tuple(config[k] for k in ("input_sha256", "adapter_revision", "base_revision", "n", "max_tokens", "temperature")) != expected:
        raise ValueError(f"Wrong frozen sampler configuration, {raw}")
    prompted = {r["id"]: r for r in read_rows(requests)}
    result, methods, clamped, raw_hash = [], Counter(), 0, sha256()
    if set(prompted) != {r["id"] for r in rows}:
        raise ValueError("Prompt IDs differ from the requested panel")
    for row in rows:
        sid = row["id"]
        request = prompted[sid]
        payload = (raw / f"{identity_hash(sid)}.json").read_bytes()
        raw_hash.update(sha256(payload).digest())
        record = json.loads(payload)
        if any(record.get(k) != v for k, v in request.items()) or len(record["responses"]) != 5:
            raise ValueError(f"Rollout identity changed for {sid}")
        hist, center, scale, values = normalize_history(row["history"])
        draws = []
        for index, response in enumerate(record["responses"]):
            track, parser = parse_forecast(response, 12, index, values)
            method = parser["method"]
            if not np.isfinite(track).all():
                track, method = [float(values[-1])] * 12, "nonfinite_fallback"
            draws.append(track)
            methods[method] += 1
        common, changed = judgment(draws, center, scale or 1.0)
        clamped += changed
        if parse_render(render(common)) != common:
            raise ValueError(f"Encoding round trip failed for {sid}")
        result.append(dict(id=sid, series=row["series"], history=hist.tolist(),
                           center=float(center), scale=float(scale or 1), common=common))
    save_rows(out, result)
    save(out.with_suffix(".seal.json"), dict(panel=panel, condition=condition, input_sha256=digest(path),
         request_sha256=digest(requests), raw_content_sha256=raw_hash.hexdigest(),
         sampler=config, windows=len(result), parse_methods=dict(methods),
         clamped_positions=clamped, data_sha256=digest(out)))
    print(panel, condition, len(result), clamped, methods, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "prepare"))
    parser.add_argument("panel", choices=("train", "dev", "historical", "acceptance"))
    parser.add_argument("condition", choices=("native", "no_events"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--requests", type=Path)
    parser.add_argument("--raw", type=Path)
    args = parser.parse_args()
    if args.action == "export":
        export_requests(args.out, args.panel, args.condition)
    else:
        req, raw = (args.requests, args.raw) if args.requests else native_paths(args.panel)
        prepare(args.out, args.panel, args.condition, req, raw)
