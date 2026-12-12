"""Evaluate frozen revised A-line Chronos-2 heads at the native panel horizons."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from math import ceil

import numpy as np
import torch

from coco_ts.model import normalize_history
from coco_ts.parsing import parse_forecast
from data import JUDGMENT_SCALE, digest, judgment, read_json, read_rows, save, save_rows
from fit_interface import Forecaster, attach_embeddings
from reasoner_checkpoint import verify_reasoner

RUNS = Path("/path/to/research/kairos/runs")
A = RUNS / "fusion_morphology_A_20261205"
ARMS = {"H": ("history", "history", "a_native/history"),
        "Tminus": ("text", "history", "a_no_events/text"),
        "Tplus": ("text", "events", "a_native/text"),
        "Nminus": ("numeric", "history", "a_no_events/numeric"),
        "Nplus": ("numeric", "events", "a_native/numeric")}


def panel_rows(panel):
    p = Path("data/inputs") / f"{panel}.jsonl"
    expected = read_json(Path("data/freeze.json"))["panels"][panel]
    if digest(p) != expected["hashes"]["inputs"]:
        raise ValueError("Frozen panel hash changed")
    rows = list(read_rows(p))
    if len(rows) != expected["windows"]:
        raise ValueError("Forecast denominator changed")
    for row in rows:
        row["history"], row["center"], row["scale"], row["raw_history"] = normalize_history(row["history"])
        row["scale"] = row["scale"] or 1.0
    return rows, expected["hashes"]["inputs"]


def load_morphologies(rows, panel, cond):
    suffix = f"{panel}_{cond}"
    p = Path("data/text") / f"{suffix}.jsonl"
    seal = read_json(p.with_suffix(".seal.json"))
    expected = read_json(Path("data/request_seal.json"))[suffix]
    checkpoint = verify_reasoner()
    if (seal["authors_requests_sha256"], seal["text_sha256"], seal["model"], seal["reasoner_sha256"],
            seal["condition"]) != (expected["authors_sha256"], digest(p), checkpoint["model"],
                                   checkpoint["reasoner_sha256"], cond):
        raise ValueError("Descriptions are detached from the approved text Reasoner")
    text = {r["id"]: r for r in read_rows(p)}
    if len(rows) != len(text) or set(text) != {r["id"] for r in rows}:
        raise ValueError("Morphology does not cover the frozen panel")
    for row in rows:
        item = text[row["id"]]
        if not item["short"].strip() or not item["long"].strip():
            raise ValueError(f"Empty morphology for {row['id']}")
        row["morphology"] = item["short"] + "\n\n" + item["long"]
    return p, seal


def load_numeric(rows, panel, cond, raw):
    mapped = Path("data/requests") / f"{panel}_{cond}.jsonl"
    seal = read_json(Path("data/request_seal.json"))[mapped.stem]
    config = read_json(raw / "config.json")
    req = {r["id"]: r for r in read_rows(mapped)}
    if digest(mapped) != seal["numeric_sha256"] or config["input_sha256"] != digest(mapped) or config["n"] != 5:
        raise ValueError("Numeric candidates do not match the frozen prompt")
    methods, content = Counter(), sha256()
    for row in rows:
        sid = row["id"]
        p = raw / (sha256(sid.encode()).hexdigest() + ".json")
        content.update(bytes.fromhex(digest(p)))
        record = read_json(p)
        if len(record["responses"]) != 5 or any(record.get(k) != v for k, v in req[sid].items()):
            raise ValueError(f"Numeric cache mismatch for {sid}")
        horizon = len(row["forecast_timestamps"])
        tracks = []
        for index, response in enumerate(record["responses"]):
            track, parser = parse_forecast(response, horizon, index, row["raw_history"])
            methods[parser["method"]] += 1
            if not np.isfinite(track).all():
                track = [float(row["raw_history"][-1])] * horizon
                methods["nonfinite_fallback"] += 1
            tracks.append(track)
        row["common"] = judgment(tracks, row["center"], row["scale"])[0]
    return dict(sampler=config, content_sha256=content.hexdigest(), parse_methods=dict(methods))


@torch.inference_mode()
def predict(model, rows, interface, device):
    groups = defaultdict(list)
    for r in rows:
        groups[(len(r["history"]), len(r["forecast_timestamps"]))].append(r)
    outputs = {}
    for (history_length, horizon), compatible in groups.items():
        patch_count = ceil(horizon / model.base.chronos_config.output_patch_size)
        for start in range(0, len(compatible), 16):
            batch = compatible[start:start + 16]
            x = torch.as_tensor(np.stack([r["history"] for r in batch]), device=device)
            ids = torch.arange(len(batch), device=device)
            if interface == "numeric":
                context = torch.full((len(batch), 3, history_length), torch.nan, device=device)
                covariates = torch.full((len(batch), 3, horizon), torch.nan, device=device)
                context[:, 0] = x
                covariates[:, 1:] = torch.as_tensor(np.asarray([r["common"] for r in batch],
                                                             dtype=np.float32) / JUDGMENT_SCALE, device=device)
                result = model.adapted(context=context.flatten(0, 1),
                                       future_covariates=covariates.flatten(0, 1),
                                       group_ids=ids.repeat_interleave(3), num_output_patches=patch_count)
                q = result.quantile_preds[::3, :, :horizon]
            elif interface == "text":
                embedding = torch.stack([r["embedding"] for r in batch]).to(device)
                z = torch.sigmoid(model.gate) * model.projection(embedding)
                def add_projection(_module, _args, kwargs):
                    emb = kwargs["inputs_embeds"]
                    fused = torch.cat([emb[:, :-patch_count], emb[:, -patch_count:] + z[:, None]], dim=1)
                    return _args, dict(kwargs, inputs_embeds=fused)
                hook = model.base.encoder.register_forward_pre_hook(add_projection, with_kwargs=True)
                try:
                    q = model.adapted(context=x, group_ids=ids,
                                      num_output_patches=patch_count).quantile_preds[:, :, :horizon]
                finally:
                    hook.remove()
            else:
                q = model.adapted(context=x, group_ids=ids,
                                  num_output_patches=patch_count).quantile_preds[:, :, :horizon]
            for row, quantiles in zip(batch, q.float().cpu().numpy(), strict=True):
                native = quantiles.astype(np.float64) * row["scale"] + row["center"]
                if native.shape != (len(model.base.chronos_config.quantiles), horizon) or not np.isfinite(native).all():
                    raise ValueError(f"Invalid native quantiles for {row['id']}")
                outputs[row["id"]] = native.tolist()
    return outputs


def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    interface, cond, folder = ARMS[args.arm]
    rows, input_digest = panel_rows(args.panel)
    if args.smoke:
        rows = [min(rows, key=lambda r: len(r["forecast_timestamps"])),
                max(rows, key=lambda r: len(r["forecast_timestamps"]))]
    records = {}
    if interface == "text":
        source, records = load_morphologies(rows, args.panel, cond)
        attach_embeddings(Path("data/text"), source, rows, args.device)
    elif interface == "numeric":
        records = load_numeric(rows, args.panel, cond, args.raw)
    lock_path = A / folder / "final_lock.json"
    final = read_json(lock_path)
    if final["interface"] != interface or final["selection_sha256"] != digest(lock_path.with_name("selection.json")):
        raise ValueError("Revised A model lock changed")
    cache = {}
    stages = ("short",) if args.smoke else ("short", "long")
    for stage in stages:
        for seed, entry in final["checkpoints"][stage].items():
            if args.smoke and seed != "45":
                continue
            path = Path(entry["home"]) / entry["checkpoint"]
            expected = entry["checkpoint_sha256"]
            if digest(path) != expected:
                raise ValueError(f"Modified adapter: {path}")
            out = args.out / args.panel / args.arm / stage / seed
            pred = out / "predictions.jsonl"
            seal = out / "prediction_seal.json"
            binding = dict(panel=args.panel, arm=args.arm, stage=stage, seed=seed, inputs_sha256=input_digest,
                           checkpoint_sha256=expected, forecaster_lock_sha256=digest(lock_path), evidence=records,
                           smoke=args.smoke)
            if pred.is_file() and seal.is_file():
                old = read_json(seal)
                if any(old[k] != v for k, v in binding.items()) or digest(pred) != old["predictions_sha256"]:
                    raise ValueError(f"Existing prediction differs at {out}")
                continue
            if expected not in cache:
                weights = torch.load(path, map_location="cpu", weights_only=True)["weights"]
                model = Forecaster(interface, int(seed), args.device).eval()
                if set(weights) != {k for k, p in model.named_parameters() if p.requires_grad}:
                    raise ValueError("Trainable weights do not match revised A interface")
                model.load_state_dict(weights, strict=False)
                cache[expected] = (model.base.chronos_config.quantiles, predict(model, rows, interface, args.device))
                del model
            levels, vectors = cache[expected]
            save_rows(pred, (dict(id=r["id"], quantiles=vectors[r["id"]]) for r in rows))
            save(seal, dict(**binding, quantile_levels=levels, predictions_sha256=digest(pred)))
            print(args.panel, args.arm, stage, seed, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("cik", "timemmd"))
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
