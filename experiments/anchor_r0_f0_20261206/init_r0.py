"""Create one untouched, hash-pinned R0 for the complete matched experiment."""
import argparse
import json
from pathlib import Path
import random

import torch
from peft import LoraConfig, TaskType, get_peft_model, get_peft_model_state_dict
from transformers import AutoModelForCausalLM

from grpo_online_sampler import adapter_hash
from grpo_timesx import save_checkpoint
from prepare import digest, save
from run_coco import REVISIONS, checkpoint


def initialize(out, config_path):
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads(config_path.read_text())
    seed = config["seed"]
    if (seed != 42 or config["group_size"] != 8 or config["prompts_per_step"] != 4
            or config["learning_rate"] != 1.e-6 or config["qwen_revision"] != REVISIONS["llm_revision"]):
        raise ValueError("Reasoner configuration does not match the frozen R0 budget")
    r0 = out / "checkpoint-000000"
    if not r0.exists():
        if torch.cuda.is_available():
            raise ValueError("The fresh initializer expects no visible GPU")
        torch.manual_seed(seed)
        base = AutoModelForCausalLM.from_pretrained(checkpoint("llm_base"), local_files_only=True,
                                                   device_map="cpu", torch_dtype=torch.bfloat16)
        lora = LoraConfig(task_type=TaskType.CAUSAL_LM, r=32, lora_alpha=64, lora_dropout=0., bias="none",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(base, lora)
        model.peft_config["default"].base_model_name_or_path = "Qwen/Qwen3-4B-Instruct-2507"
        model.peft_config["default"].revision = REVISIONS["llm_revision"]
        tensors = get_peft_model_state_dict(model)
        a = [v for k, v in tensors.items() if ".lora_A." in k]
        b = [v for k, v in tensors.items() if ".lora_B." in k]
        if not a or len(a) != len(b) or any(torch.count_nonzero(v) for v in b):
            raise ValueError("R0 LoRA must have fresh A matrices and zero B matrices")
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                      lr=config["learning_rate"])
        save_checkpoint(model, optimizer, random.Random(seed), 0, out)
    state = torch.load(r0 / "state.pt", map_location="cpu", weights_only=True)
    if state["step"] != 0 or state["optimizer"]["state"] or state["cuda_rng"]:
        raise ValueError("R0 contains optimizer updates or GPU state")
    manifest = dict(step=0, seed=seed, r0_adapter_sha256=adapter_hash(r0 / "adapter"),
                    r0_weights_sha256=digest(r0 / "adapter/adapter_model.safetensors"),
                    state_sha256=digest(r0 / "state.pt"), config_sha256=digest(config_path),
                    qwen_revision=REVISIONS["llm_revision"], f0_revision=REVISIONS["chronos_revision"],
                    optimizer_updates=0, label_reads=0)
    receipt = out / "r0_receipt.json"
    if receipt.exists() and json.loads(receipt.read_text()) != manifest:
        raise ValueError("An existing R0 receipt binds another initialization")
    if not receipt.exists():
        save(receipt, manifest)
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    initialize(args.out, args.config)
