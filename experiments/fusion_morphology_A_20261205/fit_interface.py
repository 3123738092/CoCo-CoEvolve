"""Fit shared Chronos-2 adapters with a text, numerical, or history-only condition."""
import argparse
from collections import defaultdict
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import monotonic
import math

import numpy as np
from peft import LoraConfig, get_peft_model
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from chronos.chronos2 import Chronos2Model
from data import JUDGMENT_SCALE, digest, labels, read_json, read_rows, render, save
from fit_forecaster import forecast as forecast_covariates
from run_coco import checkpoint

GIST = Path("/path/to/research/kairos/models/GIST-small-Embedding-v0")
ADAPTER_MODULES = ["output_patch_embedding.output_layer", *[f"self_attention.{part}" for part in "qkvo"]]
BATCH = 16
EVAL_EVERY = 160
MIN_STEPS = 640
PATIENCE = 3
RELATIVE_MIN = 0.001


def tensor_save(path, payload):
    temp = path.with_name(path.name + ".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def source_rows(root, panel, condition):
    path = root / f"{panel}_{condition}.jsonl"
    seal = read_json(path.with_suffix(".seal.json"))
    if seal["data_sha256"] != digest(path) or (seal["panel"], seal["condition"]) != (panel, condition):
        raise ValueError("Data seal no longer matches the experiment")
    rows = list(read_rows(path))
    if len(rows) != seal["windows"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Unexpected sealed parent denominator")
    return path, rows


def attach_embeddings(root, path, rows, device):
    cached = root / "embeddings" / f"{path.stem}-{digest(path)[:16]}.pt"
    cached.parent.mkdir(parents=True, exist_ok=True)
    identity = digest(path)
    model_id = digest(GIST / "model.safetensors")
    if cached.exists():
        record = torch.load(cached, map_location="cpu", weights_only=True)
        if (record["source"], record["model"]) != (identity, model_id):
            raise ValueError("Text encoder or judgment cache has changed")
        states = record["states"]
    else:
        tokenizer = AutoTokenizer.from_pretrained(GIST, local_files_only=True)
        model = AutoModel.from_pretrained(GIST, local_files_only=True, dtype=torch.float32).eval().to(device)
        parts = []
        with torch.inference_mode():
            for start in range(0, len(rows), 32):
                text = [r["morphology"] for r in rows[start:start + 32]]
                tokens = tokenizer(text, padding=True, truncation=False, return_tensors="pt")
                if tokens["input_ids"].shape[1] > min(512, model.config.max_position_embeddings):
                    raise ValueError("Structured text would be truncated")
                tokens = tokens.to(device)
                hidden = model(**tokens).last_hidden_state
                mask = tokens["attention_mask"][..., None].float()
                parts.append(((hidden * mask).sum(1) / mask.sum(1)).cpu())
        states = torch.cat(parts)
        tensor_save(cached, dict(source=identity, model=model_id, states=states))
        del model
    if len(states) != len(rows) or not torch.isfinite(states).all():
        raise ValueError("Invalid frozen GIST embeddings")
    for row, state in zip(rows, states, strict=True):
        row["embedding"] = state


class Forecaster(nn.Module):
    def __init__(self, interface, seed, device):
        super().__init__()
        self.interface = interface
        self.base = Chronos2Model.from_pretrained(checkpoint("chronos_base"),
                        dtype=torch.float32, local_files_only=True).to(device)
        torch.manual_seed(seed)
        self.adapted = get_peft_model(self.base, LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.0, bias="none", target_modules=ADAPTER_MODULES))
        self.initial_shared = hash_tensors(self.trainable_shared())
        if interface == "text":
            torch.manual_seed(seed + 100_000)
            self.projection = nn.Linear(384, self.base.config.d_model, bias=False, device=device)
            self.gate = nn.Parameter(torch.tensor(-2.197, device=device))
        self.patches = math.ceil(12 / self.base.chronos_config.output_patch_size)

    def trainable_shared(self):
        return {name: p for name, p in self.adapted.named_parameters() if p.requires_grad}

    def forward(self, rows):
        device = self.base.device
        if self.interface in ("numeric", "coco"):
            packets = []
            for row in rows:
                history = np.full((3, 96), np.nan, dtype=np.float32)
                history[0] = row["history"]
                future = np.full((3, 12), np.nan, dtype=np.float32)
                if self.interface == "coco":
                    history[:] = row["coco_context"]
                    future[1:] = row["coco_future"]
                else:
                    future[1:] = np.asarray(row["common"], dtype=np.float32) / JUDGMENT_SCALE
                packets.append(dict(history=history, future=future))
            return forecast_covariates(self.adapted, self.base, packets)

        histories = torch.tensor(np.asarray([row["history"] for row in rows]), device=device, dtype=torch.float32)
        hook = nullcontext()
        if self.interface == "text":
            embeddings = torch.stack([row["embedding"] for row in rows]).to(device)
            projected = torch.sigmoid(self.gate) * self.projection(embeddings)

            def inject(_module, args, kwargs):
                sequence = kwargs["inputs_embeds"]
                keep, predict = sequence[:, :-self.patches], sequence[:, -self.patches:]
                return args, dict(kwargs, inputs_embeds=torch.cat([keep, predict + projected[:, None, :]], dim=1))

            hook = self.base.encoder.register_forward_pre_hook(inject, with_kwargs=True)
        with hook:
            result = self.adapted(context=histories, group_ids=torch.arange(len(rows), device=device),
                                  num_output_patches=self.patches)
        return result.quantile_preds[:, self.base.chronos_config.quantiles.index(.5), :12]


class KairosTeacherForecaster(nn.Module):
    """Kairos Stage II with teacher prompts, for F calibration and diagnostics."""
    def __init__(self, seed, device):
        super().__init__()
        from kairosagent.models.text_forecaster import KairosTextForecaster, TextForecasterConfig

        torch.manual_seed(seed)
        assets = Path("assets").resolve()
        self.model = KairosTextForecaster(TextForecasterConfig(
            kairos_id=str(assets / "kairos50"), kairos_repo=str(assets / "kairos_pinned"),
            text_encoder_id=str(GIST), horizons=(4, 12), train_text_encoder=True)).to(device)
        self.initial_shared = hash_tensors(dict(self.model.named_parameters()))

    def call(self, rows, y=None):
        device = next(self.parameters()).device
        center = torch.tensor([r["center"] for r in rows], device=device)[:, None]
        scale = torch.tensor([r["scale"] for r in rows], device=device)[:, None]
        history = torch.tensor(np.asarray([r["history"] for r in rows]), device=device, dtype=torch.float32)
        native_y = None if y is None else y * scale + center
        forecast = self.model(history * scale + center, texts=[r["teacher"] for r in rows], future_target=native_y)
        if y is not None:
            return forecast["loss"]
        median = (self.model.quantiles - 0.5).abs().argmin().item()
        return (forecast["preds"][12][:, median] - center) / scale

    def forward(self, rows):
        return self.call(rows)


def hash_tensors(mapping):
    fingerprint = sha256()
    for name, value in sorted(mapping.items()):
        fingerprint.update(name.encode())
        fingerprint.update(value.detach().cpu().contiguous().numpy().tobytes())
    return fingerprint.hexdigest()


@torch.inference_mode()
def predictions(model, rows):
    model.eval()
    values = {}
    for start in range(0, len(rows), BATCH):
        group = rows[start:start + BATCH]
        pred = model(group).cpu().numpy().astype(np.float64)
        for row, y in zip(group, pred, strict=True):
            y = y * row["scale"] + row["center"]
            if not np.isfinite(y).all():
                raise ValueError(f"Non-finite prediction for {row['id']}")
            values[row["id"]] = y.tolist()
    return values


def score(predicted, rows, target):
    points, sources = {}, defaultdict(list)
    for row in rows:
        sid = row["id"]
        result = mean(abs(a - b) for a, b in zip(predicted[sid], target[sid], strict=True)) / row["scale"]
        points[sid] = result
        sources[sid.split("/")[0]].append(result)
    return dict(nmae=mean(points.values()), per_source={k: mean(v) for k, v in sources.items()}, per_window=points)


def setup_rows(args, panel):
    path, rows = source_rows(args.data, panel, args.condition)
    if args.smoke:
        rows = rows[:32]
    if args.interface == "text":
        attach_embeddings(args.data, path, rows, "cuda:0") if not args.smoke else attach_embeddings(
            args.out, path, rows, "cuda:0")
    if args.interface == "coco":
        archives = args.native_cache / panel
        config = read_json(archives / "config.json")
        cache_state = sha256((archives / "config.json").read_bytes())
        data_seal = read_json(path.with_suffix(".seal.json"))
        if config["input_sha256"] != data_seal["input_sha256"] or config["mode"] != "native":
            raise ValueError("CoCo archive is detached from the declared input cohort")
        for r in rows:
            payload = (archives / f'{sha256(r["id"].encode()).hexdigest()}.json').read_bytes()
            cache_state.update(sha256(payload).digest())
            archive = json.loads(payload)
            if (archive["id"], archive["mode"]) != (r["id"], "native"):
                raise ValueError("CoCo cache identity differs")
            r.update(coco_context=archive["context"], coco_future=archive["future_covariates"])
        return path, rows, cache_state.hexdigest()
    if args.interface == "kairos_teacher":
        teacher_path = args.data / f"teacher_{panel}.jsonl"
        teacher = {r["id"]: r["text"] for r in read_rows(teacher_path)}
        ids = {r["id"] for r in rows}
        if not ids <= set(teacher) or (not args.smoke and ids != set(teacher)):
            raise ValueError("Teacher file does not match the Stage II cohort")
        for r in rows:
            r["teacher"] = teacher[r["id"]]
        return path, rows, digest(teacher_path)
    return path, rows, None


def run(args):
    start = monotonic()
    for flag in (torch.backends.cuda.matmul, torch.backends.cudnn):
        flag.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=True)
    train_path, train, train_cache = setup_rows(args, "train")
    dev_path, dev, dev_cache = setup_rows(args, "dev")
    target = labels("train", {r["id"] for r in train})
    dev_target = labels("dev", {r["id"] for r in dev})
    config = dict(interface=args.interface, condition=args.condition, seed=args.seed, lr=args.lr,
                  train=digest(train_path), dev=digest(dev_path), batch=BATCH, smoke=args.smoke,
                  interface_train_cache=train_cache, interface_dev_cache=dev_cache)
    config_path = args.out / "config.json"
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError("Checkpoint path belongs to another configuration")
    save(config_path, config)

    model = (KairosTeacherForecaster(args.seed, "cuda:0") if args.interface == "kairos_teacher"
             else Forecaster(args.interface, args.seed, "cuda:0"))
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    initial = hash_tensors(trainable)
    optimizer = torch.optim.AdamW(trainable.values(), lr=args.lr)
    state_path = args.out / "state.pt"
    summary_path = args.out / "summary.json"
    curve, seen, evaluated, prior_seconds = [], 0, 0, 0.0
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state["config"] != config or state["initial"] != initial:
            raise ValueError("Initial weights or checkpoint configuration changed")
        model.load_state_dict(state["weights"], strict=False)
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        curve, seen, evaluated, prior_seconds = state["curve"], state["seen"], state["step"], state["seconds"]

    normalized = {r["id"]: [(v-r["center"])/r["scale"] for v in target[r["id"]]] for r in train}
    steps_per_epoch = math.ceil(len(train) / BATCH)
    cap = 2 if args.smoke else args.cap
    epoch_rows = []
    current_epoch = -1
    best, significant, last_gain = None, None, 0
    for point in curve:
        if best is None or point["nmae"] < best["nmae"]:
            best = point
        if significant is None or point["nmae"] < significant * (1 - RELATIVE_MIN):
            significant, last_gain = point["nmae"], point["step"]
    stop = "budget_cap"
    if not args.smoke and evaluated >= MIN_STEPS and evaluated - last_gain >= PATIENCE * EVAL_EVERY:
        stop = "plateau"
        cap = evaluated
    for step in range(evaluated + 1, cap + 1):
        epoch, index = divmod(step-1, steps_per_epoch)
        if epoch != current_epoch:
            order = np.random.default_rng(args.seed + epoch).permutation(len(train))
            epoch_rows = [train[int(i)] for i in order]
            current_epoch = epoch
        group = epoch_rows[index * BATCH:(index+1) * BATCH]
        y = torch.tensor([normalized[r["id"]] for r in group], dtype=torch.float32, device="cuda:0")
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = model.call(group, y) if args.interface == "kairos_teacher" else (model(group) - y).square().mean()
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite training loss at {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        seen += len(group)
        if step % EVAL_EVERY and step != cap:
            continue
        dev_scores = score(predictions(model, dev), dev, dev_target)
        path = args.out / f"step-{step:04d}.pt"
        weights = {name: p.detach().cpu() for name, p in trainable.items()}
        final = hash_tensors(weights)
        if final == initial:
            raise ValueError("Adapters did not learn")
        tensor_save(path, dict(config=config, weights=weights))
        seconds = prior_seconds + monotonic() - start
        point = dict(step=step, seen=seen, nmae=dev_scores["nmae"], per_source=dev_scores["per_source"],
                     seconds=seconds, checkpoint=path.name, checkpoint_sha256=digest(path))
        curve.append(point)
        save(args.out / f"dev-{step:04d}.json", dev_scores)
        if best is None or point["nmae"] < best["nmae"]:
            best = point
        if significant is None or point["nmae"] < significant * (1 - RELATIVE_MIN):
            significant, last_gain = point["nmae"], step
        tensor_save(state_path, dict(config=config, initial=initial, step=step, curve=curve, seen=seen,
                    seconds=seconds, weights=weights, optimizer=optimizer.state_dict(),
                    cpu_rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state()))
        print(args.interface, args.condition, args.lr, args.seed, point, flush=True)
        if not args.smoke and step >= MIN_STEPS and step - last_gain >= PATIENCE * EVAL_EVERY:
            stop = "plateau"
            break
    save(summary_path, dict(config=config, trainable_parameters=sum(p.numel() for p in trainable.values()),
         shared_initial_sha256=model.initial_shared, best=best, curve=curve, stop=stop))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--condition", choices=("native", "no_events"), required=True)
    parser.add_argument("--interface", choices=("history", "text", "numeric", "coco", "kairos_teacher"), required=True)
    parser.add_argument("--native-cache", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--cap", type=int, default=320)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.cap not in range(160, 1601, 160):
        parser.error("--cap must be a multiple of 160 up to 1600")
    if (args.interface == "coco") != bool(args.native_cache):
        parser.error("Only the CoCo reference uses --native-cache")
    run(args)
