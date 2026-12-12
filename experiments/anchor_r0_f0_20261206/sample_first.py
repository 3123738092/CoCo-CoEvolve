"""Sample the exact shared R0 batch before single-GPU paired gradient updates."""
from argparse import Namespace
from pathlib import Path
import json
import random
from shutil import copytree
import sys

from transformers import AutoTokenizer
from grpo_timesx import OnlineSampler, file_hash, prompt_for, train_rows
from run_coco import checkpoint, write_json


class FrozenAdapter:
    def __init__(self, path):
        self.path = path

    def save_pretrained(self, destination):
        copytree(self.path, destination)


def run(prepared, config_file, gpu, executable, memory):
    shared = Path("start/shared_first_samples.json").resolve()
    if shared.is_file():
        return
    receipt = json.loads(Path("start/r0_receipt.json").read_text())
    config = json.loads(config_file.read_text())
    freeze = json.loads((prepared / "train_freeze.json").read_text())
    train = prepared / "train_inputs.jsonl"
    if file_hash(train) != freeze["input_sha256"] or file_hash(config_file) != receipt["config_sha256"]:
        raise ValueError("R0 sampler training inputs or configuration changed")
    windows = list(train_rows(train))
    if len(windows) != 5110:
        raise ValueError("Unexpected train-only window cohort")
    base = checkpoint("llm_base")
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    chosen = random.Random(config["seed"]).sample(windows, config["prompts_per_step"])
    prompts = [prompt_for(row, tokenizer) for row in chosen]
    args = Namespace(out=shared.parent, seed=config["seed"], max_new_tokens=config["max_new_tokens"],
                     group_size=16, sampler_gpu=gpu, sampler_python=executable,
                     sampler_memory_utilization=float(memory))
    adapter = FrozenAdapter(shared.parent / "checkpoint-000000/adapter")
    with OnlineSampler(args, base) as online:
        groups, details = online.sample(adapter, chosen, prompts, 0)
    if details["adapter_sha256"] != receipt["r0_adapter_sha256"]:
        raise ValueError("The sampled LoRA was not the pristine R0")
    identity = dict(parent_weights_sha256=receipt["r0_weights_sha256"], seed=config["seed"],
                    ids=[row["id"] for row in chosen], tokens=[ids.tolist() for ids in prompts])
    write_json(shared, dict(identity=identity, packets=groups, sampling=details))
    print(f"Cached {len(chosen)} windows of 16 frozen R0 rollouts", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
