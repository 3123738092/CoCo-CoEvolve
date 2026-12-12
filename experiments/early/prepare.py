"""Freeze the train-only fork and the matched TimesX development panel."""

from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def save(path, obj):
    data = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != data:
            raise ValueError(f"Frozen artifact changed: {path}")
    else:
        path.write_text(data)


def subset(src, dest, ids, field):
    result = []
    seen = set()
    with src.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row[field] in ids:
                if row[field] in seen:
                    raise ValueError(f"Duplicate source ID in {src}")
                seen.add(row[field])
                result.append(line)
    if seen != ids:
        raise ValueError(f"Source did not cover the frozen IDs: {src}")
    data = "".join(result)
    if dest.exists():
        if dest.read_text() != data:
            raise ValueError(f"Frozen subset changed: {dest}")
    else:
        dest.write_text(data)


def main(reference, output, prior_panel=None):
    output.mkdir(exist_ok=True)
    source = reference / "freeze_global"
    roles_path = reference / "coevolve_validation_20261127/validation_roles.json"
    roles = json.loads(roles_path.read_text())
    freeze = json.loads((source / "freeze.json").read_text())
    if (digest(source / "inputs.jsonl") != freeze["input_sha256"]
            or digest(source / "labels.jsonl") != freeze["labels_sha256"]
            or digest(source / "freeze.json") != roles["original_freeze_sha256"]):
        raise ValueError("Original TimesX freeze or development role map changed")
    probe = reference / "coevolve_validation_20261127/judge_probe_ids.json"
    probe_text = probe.read_text()
    excluded = {row["id"] for row in json.loads(prior_panel.read_text())["rows"]} if prior_panel else set()
    groups = defaultdict(list)
    for row in roles["rows"]:
        if (row["role"] == "dev" and row["id"] not in excluded
                and json.dumps(row["id"], ensure_ascii=False) not in probe_text):
            groups[row["source"]].append(row)
    cohort = []
    for source_name, rows in sorted(groups.items()):
        rows.sort(key=lambda row: sha256(("coevolve-m0:" + row["id"]).encode()).digest())
        chosen = set()
        for row in rows:
            if row["series"] not in chosen:
                chosen.add(row["series"])
                cohort.append(row)
            if len(chosen) == 8:
                break
        if len(chosen) != 8:
            raise ValueError(f"Insufficient distinct development series for {source_name}")
    if len(cohort) != 24:
        raise ValueError("Expected 24 development windows")
    train_ids = set()
    with (source / "inputs.jsonl").open() as stream:
        for row in map(json.loads, stream):
            if row["split"] == "train":
                train_ids.add(row["id"])
    dev_ids = {row["id"] for row in cohort}
    if len(train_ids) != freeze["counts"]["train"] or len(dev_ids) != 24 or train_ids & dev_ids:
        raise ValueError("Unexpected train/development separation")
    subset(source / "inputs.jsonl", output / "train_inputs.jsonl", train_ids, "id")
    # The F1 fit export contains only train and the preassigned development role.
    subset(reference / "r20_f1_dev_20261127/fit_labels.jsonl",
           output / "train_labels.jsonl", train_ids, "id")
    subset(source / "inputs.jsonl", output / "dev_inputs.jsonl", dev_ids, "id")
    save(output / "train_freeze.json", dict(input_sha256=digest(output / "train_inputs.jsonl"),
                                           labels_sha256=digest(output / "train_labels.jsonl"),
                                           counts={"train": len(train_ids)}))
    save(output / "dev_freeze.json", dict(input_sha256=digest(output / "dev_inputs.jsonl"),
                                         roles_sha256=digest(roles_path), excluded_probe_sha256=digest(probe),
                                         previous_panel_sha256=digest(prior_panel) if prior_panel else None,
                                         by_source=dict(Counter(row["source"] for row in cohort)), rows=cohort))
    print("frozen", len(train_ids), "train;", len(dev_ids), "development", flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
