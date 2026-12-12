"""Continue a frozen R20 checkpoint against one fixed Chronos-2 judge."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from time import monotonic

import numpy as np
import torch
from chronos.chronos2 import Chronos2Pipeline
from coco_ts.adapters import load_adapter
from peft import PeftModel, get_peft_model_state_dict
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

import grpo_timesx as grpo
from grpo_online_sampler import adapter_hash
from run_coco import checkpoint, write_json
from prepare import digest, save


def run(options):
    reference, prep, output = options.reference, options.prepared, options.out
    original = reference / "grpo_online_36_20261127_095200/reasoner"
    start = original / "checkpoint-000020"
    fitted = reference / "r20_f1_dev_20261127/forecaster/adapter"
    historical = json.loads((original / "config.json").read_text())
    execution = {key: historical[key] for key in (
        "group_size", "prompts_per_step", "rollout_microbatch", "max_new_tokens",
        "learning_rate", "seed", "beta", "clip", "policy_epochs")}
    args = argparse.Namespace(**execution, out=output, inputs=prep / "train_inputs.jsonl",
                              labels=prep / "train_labels.jsonl", freeze=prep / "train_freeze.json",
                              sampler_gpu=options.gpu, sampler_memory_utilization=.30,
                              sampler_python="/path/to/research/venvs/kairos-rl/bin/python")
    windows, labels, freeze = grpo.load_training_data(args)
    sealed_input = digest(start / "adapter/adapter_model.safetensors")
    fitted_sha = adapter_hash(fitted)
    if sealed_input != "a130b601c5d88804655be8999586d95a99bd0952eff0aadbb25e684c24a02ad8":
        raise ValueError("The source R20 adapter changed")
    if fitted_sha != "279c09f3afc21c4540bc36401c0715b5849a84a49bc22df5e42dac96f4644271":
        raise ValueError("The source F1 adapter changed")
    output.mkdir(exist_ok=True)
    save(output / "branch.json", dict(start_step=20, steps=options.steps, judge=options.judge,
                                      r20_weights_sha256=sealed_input, f1_adapter_sha256=fitted_sha,
                                      optimizer_sha256=digest(start / "state.pt"), protocol=execution,
                                      train_freeze=freeze, gpu=options.gpu, reward="CoCo Eq7 M-only",
                                      trainer_and_vllm_colocated=True, shared_r20_first_update=True))
    target_step = 20 + options.steps
    checkpoints = sorted(output.glob("checkpoint-*"))
    resume = checkpoints[-1] if checkpoints else start
    previous_step = int(resume.name.rsplit("-", 1)[-1])
    if previous_step == target_step:
        if not (output / f"step-{target_step:06d}.json").is_file():
            raise ValueError("The final checkpoint is missing its step receipt")
        return
    if previous_step > target_step:
        raise ValueError("The requested training budget is below the existing checkpoint")
    device = "cuda:0"
    base_path = checkpoint("llm_base")
    tokenizer = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(base_path, local_files_only=True,
                                               device_map=device, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, resume / "adapter", is_trainable=True)
    model.peft_config["default"].base_model_name_or_path = "Qwen/Qwen3-4B-Instruct-2507"
    model.peft_config["default"].revision = historical["qwen_revision"]
    if previous_step == 20:
        loaded = get_peft_model_state_dict(model)
        with safe_open(str(start / "adapter/adapter_model.safetensors"), framework="pt", device="cpu") as expected:
            if set(loaded) != set(expected.keys()) or any(
                    not torch.equal(value.detach().cpu(), expected.get_tensor(key).to(dtype=value.dtype))
                    for key, value in loaded.items()):
                raise ValueError("Loaded R20 weights differ from the source checkpoint")
        del loaded
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)
    rng = random.Random(args.seed)
    state = torch.load(resume / "state.pt", map_location="cpu", weights_only=True)
    if state["step"] != previous_step or len(state["cuda_rng"]) != 1:
        raise ValueError("The saved R optimizer or CUDA RNG state does not match the checkpoint")
    optimizer.load_state_dict(state["optimizer"])
    rng.setstate(state["sampler"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    del state
    judge = grpo.FrozenJudge(checkpoint("chronos_base"), device)
    if options.judge == "F1":
        adapted = load_adapter(judge.pipeline.model, fitted, local_files_only=True)
        judge.pipeline = Chronos2Pipeline(adapted)
    row = windows[0]
    initial_forecast = [row["history"][-1]] * len(labels[row["id"]])
    baseline, scores = judge.score(row, labels[row["id"]], [initial_forecast])
    if not np.isfinite([baseline, *scores]).all():
        raise ValueError("Nonfinite judge preflight")
    print("judge_preflight", options.judge, "base", baseline, "conditioned", scores, flush=True)

    with grpo.OnlineSampler(args, base_path) as online:
        for step in range(previous_step + 1, target_step + 1):
            started = monotonic()
            chosen = rng.sample(windows, args.prompts_per_step)
            prompts = [grpo.prompt_for(row, tokenizer) for row in chosen]
            if step == 21:
                identity = {"policy_weights_sha256": sealed_input, "step": 20,
                            "ids": [row["id"] for row in chosen],
                            "prompts_sha256": sha256(json.dumps([p.tolist() for p in prompts]).encode()).hexdigest()}
                if options.initial_cache.exists():
                    packet = json.loads(options.initial_cache.read_text())
                    if packet["identity"] != identity:
                        raise ValueError("Shared initial trajectories do not match the starting model and prompts")
                    sampled, sampling = packet["groups"], packet["sampling"]
                else:
                    sampled, sampling = online.sample(model, chosen, prompts, step - 1)
                    write_json(options.initial_cache, dict(identity=identity, groups=sampled, sampling=sampling))
                sampling["initial_groups_sha256"] = digest(options.initial_cache)
            else:
                sampled, sampling = online.sample(model, chosen, prompts, step - 1)
            rollouts, records = [], []
            for row, prompt, packet in zip(chosen, prompts, sampled, strict=True):
                trajectories = packet["trajectories"]
                group, record = grpo.collect_group(model, tokenizer, judge, row, labels[row["id"]],
                                                  args, prompt_ids=prompt, sampled=trajectories)
                record["samples_sha256"] = sha256(json.dumps([x["tokens"] for x in trajectories]).encode()).hexdigest()
                rollouts.extend(group)
                records.append(record)
            loss = grpo.optimize(model, optimizer, trainable, rollouts, args)
            saved = grpo.save_checkpoint(model, optimizer, rng, step, output)
            details = dict(judge=options.judge, step=step, optimizer_loss=loss, sampling=sampling,
                           elapsed_seconds=monotonic() - started, groups=records,
                           adapter_sha256=digest(saved / "adapter/adapter_model.safetensors"))
            write_json(output / f"step-{step:06d}.json", details)
            print("trained", options.judge, step, "windows", len(chosen), "rollouts", len(rollouts),
                  "seconds", round(details["elapsed_seconds"], 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "prepared", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--initial-cache", type=Path, required=True)
    parser.add_argument("--judge", choices=("F0", "F1"), required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--steps", type=int, default=2)
    args = parser.parse_args()
    if args.steps < 1 or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        parser.error("Assign exactly one verified GPU and at least one training step")
    run(args)


if __name__ == "__main__":
    main()
