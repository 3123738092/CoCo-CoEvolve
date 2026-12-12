"""Freeze all 418 preassigned TimesX development windows for matched readout."""

from collections import Counter
from hashlib import sha256
from os import link
from pathlib import Path
import json
import sys

from prepare import digest, save, subset


reference, output = map(Path, sys.argv[1:3])
output.mkdir(exist_ok=True)
roles_file = reference / "coevolve_validation_20261127/validation_roles.json"
roles = json.loads(roles_file.read_text())
source = reference / "freeze_global"
freeze = json.loads((source / "freeze.json").read_text())
if (digest(source / "freeze.json") != roles["original_freeze_sha256"]
        or digest(source / "inputs.jsonl") != freeze["input_sha256"]):
    raise ValueError("TimesX data or role map differs from its freeze")
rows = [row for row in roles["rows"] if row["role"] == "dev"]
ids = {row["id"] for row in rows}
if len(rows) != len(ids) or len(ids) != 418:
    raise ValueError("Expected exactly 418 unique development parents")
subset(source / "inputs.jsonl", output / "dev_inputs.jsonl", ids, "id")
save(output / "dev_freeze.json", dict(input_sha256=digest(output / "dev_inputs.jsonl"),
                                      roles_sha256=digest(roles_file), rows=rows,
                                      by_source=dict(Counter(row["source"] for row in rows))))
print("Frozen", len(rows), "development windows", flush=True)

if len(sys.argv) == 4:
    previous = Path(sys.argv[3])
    old_rows = json.loads((previous / "prepared/dev_freeze.json").read_text())["rows"]
    old_ids = {row["id"] for row in old_rows}
    if len(old_ids) != 24 or not old_ids <= ids:
        raise ValueError("Previous panel is not contained in the expanded cohort")
    old_seal = json.loads((previous / "dev_predictions_seal.json").read_text())["source_predictions"]
    for mode in ("native", "empty"):
        prompts = {row["id"]: row for row in map(json.loads, Path(f"prompts/{mode}.jsonl").open())}
        for arm in ("R20", "reward_F0", "reward_F1"):
            for identity in old_ids:
                name = sha256(identity.encode()).hexdigest() + ".json"
                rollout = Path("rollouts", arm, mode, name)
                prediction = Path("predictions", arm, mode, name)
                source_record = json.loads((previous / rollout).read_text())
                if any(source_record.get(k) != v for k, v in prompts[identity].items()):
                    raise ValueError(f"Existing rollout differs from frozen prompt for {identity}")
                if digest(previous / prediction) != old_seal[str(prediction)]:
                    raise ValueError(f"Existing covariate packet changed: {prediction}")
                for target in (rollout, prediction):
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists():
                        link(previous / target, target)
                    elif digest(target) != digest(previous / target):
                        raise ValueError(f"An inherited packet differs: {target}")
    print("Retained the exact sampled and converted packets for all 24 prior windows", flush=True)
