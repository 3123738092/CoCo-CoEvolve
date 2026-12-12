"""Fit Chronos-2 F2 by continuing F1 on the frozen F1-judge R40 rollouts."""

import argparse
import json
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
from chronos.chronos2 import Chronos2Model
from peft import PeftModel, get_peft_model_state_dict
from safetensors import safe_open

from fit_forecaster import batches, blocks, forecast, load_labels, read_lines
from grpo_online_sampler import adapter_hash
from prepare import digest, save
from run_coco import REVISIONS, checkpoint, write_json


def run(args):
    parent = json.loads((args.r40_run / "reward_F1/branch.json").read_text())
    config = json.loads((args.cache / "config.json").read_text())
    r40_step = json.loads((args.r40_run / "reward_F1/step-000040.json").read_text())
    cache_source = config["rollout_receipt"]["r40_weights_sha256"]
    if adapter_hash(args.f1) != parent["f1_adapter_sha256"] or cache_source != r40_step["adapter_sha256"]:
        raise ValueError("Invalid F1 or R40 training lineage")
    cohort = [row for row in read_lines(args.inputs) if row["split"] == "train"]
    labels = load_labels(args.labels, {"train"})
    if len(cohort) != 5110 or {r["id"] for r in cohort} != set(labels):
        raise ValueError("The fitting cohort is not the frozen 5,110 training windows")
    config_receipt = dict(inputs_sha256=digest(args.inputs), labels_sha256=digest(args.labels),
                          f1_adapter_sha256=adapter_hash(args.f1), r40_weights_sha256=cache_source,
                          cache_config_sha256=digest(args.cache / "config.json"),
                          epochs=1, seed=42, batch_size=16, learning_rate=1e-5,
                          optimizer="fresh AdamW", train_windows=len(cohort))
    if args.out.exists():
        receipt = json.loads((args.out / "fit_receipt.json").read_text())
        if (any(receipt[k] != value for k, value in config_receipt.items())
                or receipt["f2_adapter_sha256"] != adapter_hash(args.out / "adapter")):
            raise ValueError("Existing F2 receipt does not match the current experiment")
        return
    random.seed(42)
    torch.manual_seed(42)
    base = Chronos2Model.from_pretrained(checkpoint("chronos_base"), device_map="cuda:0",
                                         dtype=torch.float32, local_files_only=True)
    model = PeftModel.from_pretrained(base, args.f1, is_trainable=True, local_files_only=True)
    initial = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
    with safe_open(str(args.f1 / "adapter_model.safetensors"), framework="pt", device="cpu") as reference:
        if set(initial) != set(reference.keys()) or any(
                not torch.equal(v, reference.get_tensor(k).to(v.dtype)) for k, v in initial.items()):
            raise ValueError("The loaded initialization is not the exact F1 weights")
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-5)
    rows = list(blocks(cohort, labels, args.cache))
    random.shuffle(rows)
    model.train()
    steps = 0
    for step, group in enumerate(batches(rows, 16), 1):
        optimizer.zero_grad(set_to_none=True)
        actual = torch.from_numpy(np.stack([r["y"] for r in group])).to("cuda:0")
        prediction = forecast(model, base, group)
        loss = (prediction.float() - actual).square().mean()
        if not loss.isfinite():
            raise ValueError(f"Nonfinite F2 loss at update {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        steps = step
        if step == 1 or step % 20 == 0:
            print("F2 train update", step, "loss", float(loss.detach()), flush=True)
    updated = sum(not torch.equal(initial[k], v.detach().cpu())
                  for k, v in get_peft_model_state_dict(model).items())
    if steps != 320 or not updated:
        raise ValueError("Incomplete or unchanged F2 training")
    with tempfile.TemporaryDirectory(prefix=".fit_f2_", dir=args.out.parent) as parent:
        temporary = Path(parent) / "fitted"
        temporary.mkdir()
        adapter = temporary / "adapter"
        model.save_pretrained(adapter)
        path = adapter / "adapter_config.json"
        metadata = json.loads(path.read_text())
        metadata.update(base_model_name_or_path="amazon/chronos-2", revision=REVISIONS["chronos_revision"])
        write_json(path, metadata)
        torch.save({"updates": steps, "optimizer": optimizer.state_dict(),
                    "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()},
                   temporary / "optimizer.pt")
        save(temporary / "fit_receipt.json", dict(**config_receipt, updates=steps,
                                                 updated_lora_tensors=updated,
                                                 f2_adapter_sha256=adapter_hash(adapter)))
        temporary.rename(args.out)
    print("F2 complete", steps, "updates", updated, "changed adapter tensors", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("f1", "r40-run", "inputs", "labels", "cache", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
