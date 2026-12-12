"""Fit exactly one 320-step Chronos-2 round from the declared parent."""
import argparse
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
import torch
from chronos.chronos2 import Chronos2Model
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict

from fit_forecaster import batches, blocks, forecast, load_labels, read_lines
from grpo_online_sampler import adapter_hash
from history_q50 import forecast_history
from prepare import digest, save
from run_coco import REVISIONS, checkpoint, write_json


def run(args):
    frozen = json.loads((args.prepared / "train_freeze.json").read_text())
    inputs = args.prepared / "train_inputs.jsonl"
    targets = args.prepared / "train_labels.jsonl"
    if digest(inputs) != frozen["input_sha256"] or digest(targets) != frozen["labels_sha256"]:
        raise ValueError("Train-only freeze changed")
    cohort = read_lines(inputs)
    labels = load_labels(targets, {"train"})
    if len(cohort) != 5110 or set(labels) != {row["id"] for row in cohort} or any(row["split"] != "train" for row in cohort):
        raise ValueError("Expected the exact training cohort")
    cache_config = args.cache / "config.json"
    config = json.loads(cache_config.read_text())
    if config["input_sha256"] != args.cache_input_sha:
        raise ValueError("Unexpected input identity for cached training forecasts")
    cache_reasoner = config["rollout_receipt"]
    if args.reasoner and cache_reasoner["adapter_revision"] != adapter_hash(args.reasoner):
        raise ValueError("The cache belongs to a different R checkpoint")
    identity = dict(train_freeze=frozen, cache_sha256=digest(cache_config), rollout_receipt=cache_reasoner,
                    parent=adapter_hash(args.parent) if args.parent else "F0", seed=42, mode=args.mode,
                    epochs=1, updates=320, batch_size=16, lr=1e-5, optimizer="fresh AdamW", train_windows=len(cohort))
    if args.out.exists():
        receipt = json.loads((args.out / "fit_receipt.json").read_text())
        if any(receipt[k] != v for k, v in identity.items()) or receipt["adapter_sha256"] != adapter_hash(args.out / "adapter"):
            raise ValueError("Existing fitted model conflicts with its declared lineage")
        return
    random.seed(42)
    torch.manual_seed(42)
    data = list(blocks(cohort, labels, args.cache))
    readout = forecast_history if args.mode == "history" else forecast
    random.shuffle(data)
    base = Chronos2Model.from_pretrained(checkpoint("chronos_base"), device_map="cuda:0",
                                         dtype=torch.float32, local_files_only=True)
    target = ["output_patch_embedding.output_layer"] + [f"self_attention.{p}" for p in ("q", "k", "v", "o")]
    model = (PeftModel.from_pretrained(base, args.parent, is_trainable=True, local_files_only=True)
             if args.parent else get_peft_model(base, LoraConfig(r=8, lora_alpha=16, target_modules=target)))
    initial = {key: value.detach().cpu().clone() for key, value in get_peft_model_state_dict(model).items()}
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1.e-5)
    model.train()
    for step, group in enumerate(batches(data, 16), 1):
        optimizer.zero_grad(set_to_none=True)
        y = torch.from_numpy(np.stack([row["y"] for row in group])).to("cuda:0")
        loss = (readout(model, base, group).float() - y).square().mean()
        if not loss.isfinite():
            raise ValueError(f"Nonfinite loss at update {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or not step % 40:
            print("F_update", step, float(loss.detach()), flush=True)
    changed = sum(not torch.equal(initial[k], v.detach().cpu()) for k, v in get_peft_model_state_dict(model).items())
    if step != 320 or changed == 0:
        raise ValueError("Unexpected optimization budget or unchanged adapter")
    with TemporaryDirectory(prefix=".fit-", dir=args.out.parent) as directory:
        staged = Path(directory) / "result"
        model.save_pretrained(staged / "adapter")
        config_path = staged / "adapter/adapter_config.json"
        metadata = json.loads(config_path.read_text())
        metadata.update(base_model_name_or_path="amazon/chronos-2", revision=REVISIONS["chronos_revision"])
        write_json(config_path, metadata)
        torch.save({"updates": step, "optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all()}, staged / "optimizer.pt")
        save(staged / "fit_receipt.json", dict(**identity, changed_tensors=changed,
                                              adapter_sha256=adapter_hash(staged / "adapter")))
        staged.rename(args.out)
    print("F_complete", args.out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("prepared", "cache", "out"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--cache-input-sha", required=True)
    p.add_argument("--parent", type=Path)
    p.add_argument("--reasoner", type=Path)
    p.add_argument("--mode", choices=("both", "history"), default="both")
    run(p.parse_args())
