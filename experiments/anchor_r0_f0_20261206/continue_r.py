"""Continue a hash-pinned TimesX reasoner with a frozen judge."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from time import monotonic, time_ns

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
    output = options.out
    historical = json.loads(options.config.read_text())
    start, fitted = options.parent, options.judge
    prep = options.prepared
    execution = {key: historical[key] for key in (
        "group_size", "prompts_per_step", "rollout_microbatch", "max_new_tokens",
        "learning_rate", "seed", "beta", "clip", "policy_epochs")}
    matched_credit = options.matched_credit
    candidates_per_window = execution["group_size"]
    if matched_credit:
        if candidates_per_window != 8:
            raise ValueError("Matched credit expects eight optimized candidates")
        from group_judge import GroupJudge, decode_anchors
        execution.update(group_size=16, optimized_candidates=8, anchor_partition=[4, 4])
    args = argparse.Namespace(**execution, out=output, inputs=prep / "train_inputs.jsonl",
                              labels=prep / "train_labels.jsonl", freeze=prep / "train_freeze.json",
                              sampler_gpu=options.sampler_gpu, sampler_memory_utilization=options.sampler_memory,
                              sampler_python=options.sampler_python)
    windows, labels, freeze = grpo.load_training_data(args)
    sealed_input = digest(start / "adapter/adapter_model.safetensors")
    fitted_sha = adapter_hash(fitted) if fitted is not None else None
    if (sealed_input != options.parent_sha or fitted_sha != options.judge_sha
            or digest(start / "state.pt") != options.optimizer_sha):
        raise ValueError("Parent reasoner, optimizer, or frozen judge does not match its manifest")
    base_step = int(start.name.rsplit("-", 1)[-1])
    target_step = options.target
    if not base_step < target_step <= base_step + 20:
        raise ValueError("Continuation block must have 1 to 20 new updates")
    runtime_target = options.stop_after or target_step
    if not base_step < runtime_target <= target_step or (options.shared_first_samples and not matched_credit):
        raise ValueError("Unexpected runtime checkpoint target or sample sharing")
    output.mkdir(parents=True, exist_ok=True)
    branch = dict(start_step=base_step, target_step=target_step,
                                      judge="adapted" if fitted else "F0",
                                      parent_weights_sha256=sealed_input, judge_adapter_sha256=fitted_sha,
                                      optimizer_sha256=options.optimizer_sha, protocol=execution,
                                      train_freeze=freeze, reward=matched_credit or "CoCo Eq7 M-only")
    branch_path = output / "branch.json"
    if matched_credit and branch_path.is_file() and json.loads(branch_path.read_text()) != branch:
        raise ValueError("Existing matched-credit branch configuration differs")
    save(branch_path, branch)
    checkpoints = sorted(output.glob("checkpoint-*"))
    for candidate in reversed(checkpoints):
        step = int(candidate.name.rsplit("-", 1)[-1])
        if not (output / f"step-{step:06d}.json").exists():
            # Checkpoint commit precedes its receipt. Preserve an interrupted save for auditing.
            candidate.rename(output / f".uncommitted-{candidate.name}-{time_ns()}")
            continue
        receipt = json.loads((output / f"step-{step:06d}.json").read_text())
        if receipt["step"] != step or receipt["adapter_sha256"] != digest(candidate / "adapter/adapter_model.safetensors"):
            raise ValueError(f"Checkpoint and receipt disagree at step {step}")
        break
    else:
        candidate, step = start, base_step
    resume, previous_step = candidate, step
    if previous_step >= runtime_target:
        return
    if not base_step <= previous_step < target_step:
        raise ValueError("Invalid checkpoint step")
    device = "cuda:0"
    base_path = checkpoint("llm_base")
    tokenizer = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(base_path, local_files_only=True,
                                               device_map=device, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, resume / "adapter", is_trainable=True)
    model.peft_config["default"].base_model_name_or_path = "Qwen/Qwen3-4B-Instruct-2507"
    model.peft_config["default"].revision = historical["qwen_revision"]
    if previous_step == base_step:
        loaded = get_peft_model_state_dict(model)
        with safe_open(str(start / "adapter/adapter_model.safetensors"), framework="pt", device="cpu") as expected:
            if set(loaded) != set(expected.keys()) or any(
                    not torch.equal(value.detach().cpu(), expected.get_tensor(key).to(dtype=value.dtype))
                    for key, value in loaded.items()):
                raise ValueError("Loaded reasoner weights differ from the source checkpoint")
        del loaded
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)
    rng = random.Random(args.seed)
    state = torch.load(resume / "state.pt", map_location="cpu", weights_only=True)
    fresh_cpu_state = previous_step == 0 and not state["cuda_rng"] and not state["optimizer"]["state"]
    if state["step"] != previous_step or (len(state["cuda_rng"]) != 1 and not fresh_cpu_state):
        raise ValueError("The saved R optimizer or CUDA RNG state does not match the checkpoint")
    optimizer.load_state_dict(state["optimizer"])
    rng.setstate(state["sampler"])
    torch.set_rng_state(state["torch_rng"])
    if fresh_cpu_state:
        torch.cuda.manual_seed_all(args.seed)
    else:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    del state
    judge = grpo.FrozenJudge(checkpoint("chronos_base"), device)
    if fitted is not None:
        adapted = load_adapter(judge.pipeline.model, fitted, local_files_only=True)
        if any(parameter.requires_grad for parameter in adapted.parameters()):
            raise ValueError("The adapted judge must be frozen")
        judge.pipeline = Chronos2Pipeline(adapted.eval())
    row = windows[0]
    initial_forecast = [row["history"][-1]] * len(labels[row["id"]])
    baseline, scores = judge.score(row, labels[row["id"]], [initial_forecast])
    if not np.isfinite([baseline, *scores]).all():
        raise ValueError("Nonfinite judge preflight")
    print("judge_preflight", "adapted" if fitted else "F0", "base", baseline, "conditioned", scores, flush=True)

    replay_only = (previous_step == base_step and runtime_target == base_step + 1
                   and options.shared_first_samples and options.shared_first_samples.is_file())
    context = nullcontext() if replay_only else grpo.OnlineSampler(args, base_path)
    with context as online:
        for step in range(previous_step + 1, runtime_target + 1):
            started = monotonic()
            chosen = rng.sample(windows, args.prompts_per_step)
            prompts = [grpo.prompt_for(row, tokenizer) for row in chosen]
            shared = options.shared_first_samples if step == base_step + 1 else None
            sample_identity = dict(parent_weights_sha256=sealed_input, seed=args.seed,
                                   ids=[row["id"] for row in chosen], tokens=[p.tolist() for p in prompts])
            if shared and shared.exists():
                cache = json.loads(shared.read_text())
                if cache["identity"] != sample_identity:
                    raise ValueError("The shared first-step samples have a different initial policy or inputs")
                sampled, sampling = cache["packets"], cache["sampling"]
            else:
                sampled, sampling = online.sample(model, chosen, prompts, step - 1)
                if shared:
                    write_json(shared, dict(identity=sample_identity, packets=sampled, sampling=sampling))
            if any(packet["id"] != row["id"] or len(packet["trajectories"]) != args.group_size
                   for row, packet in zip(chosen, sampled, strict=True)):
                raise ValueError("Unexpected sampled candidates or partners")
            rollouts, records = [], []
            for row, prompt, packet in zip(chosen, prompts, sampled, strict=True):
                trajectories = packet["trajectories"]
                active = trajectories[:candidates_per_window]
                scorer = judge
                if matched_credit:
                    anchors, anchor_methods = decode_anchors(tokenizer, trajectories[candidates_per_window:],
                                                             row["history"], len(labels[row["id"]]))
                    if matched_credit == "group_mc":
                        scorer = GroupJudge(judge, anchors)
                group, record = grpo.collect_group(model, tokenizer, scorer, row, labels[row["id"]],
                                                  args, prompt_ids=prompt, sampled=active)
                record["samples_sha256"] = sha256(json.dumps([x["tokens"] for x in active]).encode()).hexdigest()
                if matched_credit:
                    record["anchor_parse_methods"] = anchor_methods
                    record["anchor_samples_sha256"] = sha256(
                        json.dumps([x["tokens"] for x in trajectories[candidates_per_window:]]).encode()).hexdigest()
                    if matched_credit == "group_mc":
                        record["anchor_mae"] = scorer.anchor_errors
                rollouts.extend(group)
                records.append(record)
            loss = grpo.optimize(model, optimizer, trainable, rollouts, args)
            saved = grpo.save_checkpoint(model, optimizer, rng, step, output)
            details = dict(judge=fitted_sha or "F0", step=step, optimizer_loss=loss, sampling=sampling,
                           elapsed_seconds=monotonic() - started, groups=records,
                           adapter_sha256=digest(saved / "adapter/adapter_model.safetensors"))
            write_json(output / f"step-{step:06d}.json", details)
            print("trained", fitted_sha or "F0", step, "windows", len(chosen), "rollouts", len(rollouts),
                  "seconds", round(details["elapsed_seconds"], 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "prepared", "out", "parent"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--parent-sha", required=True)
    parser.add_argument("--optimizer-sha", required=True)
    parser.add_argument("--judge", type=Path)
    parser.add_argument("--judge-sha")
    parser.add_argument("--target", required=True, type=int)
    parser.add_argument("--sampler-gpu", required=True)
    parser.add_argument("--sampler-python", required=True)
    parser.add_argument("--sampler-memory", type=float, default=.50)
    parser.add_argument("--matched-credit", choices=("single_matched", "group_mc"))
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--shared-first-samples", type=Path)
    args = parser.parse_args()
    if not args.sampler_gpu.isdecimal() or torch.cuda.device_count() != 1:
        parser.error("Assign one visible training GPU and a physical sampler GPU")
    run(args)


if __name__ == "__main__":
    main()
