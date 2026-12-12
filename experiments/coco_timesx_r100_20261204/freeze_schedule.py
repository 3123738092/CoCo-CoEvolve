"""Verify the unchanged CPU sampler can reproduce the same R updates after both transfers."""
import json
from pathlib import Path
import random

import torch


def future_order(checkpoint, ids, stop):
    state = torch.load(checkpoint / "state.pt", map_location="cpu", weights_only=True)
    initial = random.Random()
    initial.setstate(state["sampler"])
    first = state["step"] + 1
    del state
    return {str(step): initial.sample(ids, 4) for step in range(first, stop + 1)}


def main():
    from prepare import digest, save

    root = Path.cwd()
    imports = root / "imports"
    r60 = imports / "coco_r60_f2_server27_20261202/reward_F2/checkpoint-000060"
    r40 = imports / "coco_r0_r40_f0_f2_single_a40_20261202/reasoner/checkpoint-000040"
    train = root.parent / "coco_multiround_ten_20261130/prepared/train_inputs.jsonl"
    if digest(train) != "11b9ad0bc5344eba700c89d69e3598eba4efbc162737b2b8fefc4515c7ea0916":
        raise ValueError("Unexpected training pool and ordering")
    ids = [json.loads(line)["id"] for line in train.open()]
    a = future_order(r60, ids, 100)
    b = future_order(r40, ids, 100)
    if any(b[step] != selected for step, selected in a.items()):
        raise ValueError("Transferred sampler states disagree after step 60")
    save(root / "window_schedule.json", dict(train_inputs_sha256=digest(train), steps=b,
                                              pool=5110, parallel_matched_steps=40, rollouts_per_window=8,
                                              train_targets_loaded=0))
    print("CPU sampler states match on steps 61--100", flush=True)


if __name__ == "__main__":
    main()
