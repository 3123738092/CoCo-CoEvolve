"""Use the trained A-line text Reasoner to write held-out morphology without Y."""
import argparse
from collections import Counter
from hashlib import sha256
from inspect import unwrap
import json
from pathlib import Path
import re

import torch
from peft import PeftModel
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from data import digest, read_json, read_rows, save, save_rows
from reasoner_checkpoint import ADAPTER, BASE, verify_reasoner

PANELS = ("cik", "timemmd")
CONDITIONS = ("history", "events")
MAX_NEW = 338
MAX_CONTEXT = 16384
FALLBACK = ("The series may hold near its current level with small fluctuations.",
            "The series may remain near its recent range, with some uncertainty about direction.")


def messages(job, condition):
    packet = job["packet"]
    events = packet.get("events_E", [])
    if condition == "history" and ("events_E" in packet or "target" in packet):
        raise ValueError("History-only text request contains evidence or target metadata")
    x, grid = packet["history_X"], packet["forecast_grid"]
    short, long = packet["short_steps"], packet["long_steps"]
    if short != min(4, len(grid)) or long != len(grid):
        raise ValueError("Morphology horizons differ from the benchmark grid")
    system = ("Predict qualitative time-series shape from the supplied history and pre-origin event evidence. "
              f'Return only JSON {{"short":"shape over steps 1–{short}",'
              f'"long":"shape over steps 1–{long}"}}. '
              "Describe direction, turning points and variability where supported. Avoid exact target values and dates.")
    history = ", ".join(f"{p['timestamp']}: {p['value']:.9g}" for p in x)
    evidence = "\n".join(f"{e['timestamp']}: {e['text']}" for e in events)
    grid_dates = ", ".join(point["timestamp"] for point in grid)
    user = (f"History ({len(x)} observations)\n{history}\n"
            f"Background\n{packet.get('target', '')}\nPaired events\n{evidence}\n"
            f"Forecast dates in order\n{grid_dates}")
    return [dict(role="system", content=system), dict(role="user", content=user)]


def parse_response(text):
    start, stop = text.find("{"), text.rfind("}")
    try:
        obj = json.loads(text[start:stop + 1]) if start >= 0 else {}
    except json.JSONDecodeError:
        obj = {}
    vals = tuple(obj.get(k, "") for k in ("short", "long")) if isinstance(obj, dict) else ()
    if len(vals) != 2 or any(not isinstance(t, str) or len(t.strip()) < 18 or len(t) > 1600 for t in vals):
        return FALLBACK, "fallback"
    return tuple(re.sub(r"\s+", " ", t).strip() for t in vals), "model_json"


def cached_rows(root, jobs):
    rows = {}
    for job in jobs:
        name = sha256(job["id"].encode()).hexdigest()
        filename = root / f"{name}.json"
        if filename.is_file():
            row = read_json(filename)
            if row["id"] != job["id"]:
                raise ValueError(f"Cached response ID differs: {name}")
            rows[row["id"]] = row
    return rows


@torch.inference_mode()
def generate_panel(panel, cond, model, tokenizer, device, proof, smoke):
    panel_name = f"{panel}_{cond}"
    request_path = Path("data/morphology_requests") / f"{panel_name}.jsonl"
    manifest = read_json(Path("data/request_seal.json"))[panel_name]
    if digest(request_path) != manifest["authors_sha256"]:
        raise ValueError("Text requests changed")
    jobs = list(read_rows(request_path))
    if len(jobs) != manifest["windows"]:
        raise ValueError("Invalid text request count")
    if smoke:
        jobs = [min(jobs, key=lambda r: len(r["packet"]["history_X"]))]
    archive = Path("smoke/student" if smoke else "data/student_raw") / panel_name
    config_path = archive / "config.json"
    config = dict(**proof, authors_requests_sha256=manifest["authors_sha256"], condition=cond,
                  prompt="timesx morph SFT prompt with native external geometry", greedy=True,
                  max_new_tokens=MAX_NEW, max_context=MAX_CONTEXT, smoke=smoke)
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError(f"Incompatible Reasoner cache in {archive}")
    save(config_path, config)
    rows = cached_rows(archive, jobs)
    pending = [job for job in jobs if job["id"] not in rows]
    batch_size = 1 if device == "cpu" else 8
    for start in range(0, len(pending), batch_size):
        batch = pending[start:start + batch_size]
        rendered = [tokenizer.apply_chat_template(messages(job, cond), tokenize=False,
                       add_generation_prompt=True, enable_thinking=False) for job in batch]
        inputs = tokenizer(rendered, padding=True, truncation=False, return_tensors="pt").to(device)
        if inputs.input_ids.shape[-1] + MAX_NEW > MAX_CONTEXT:
            raise ValueError(f"Reasoner prompt exceeds the tested budget for {batch[0]['id']}")
        tokens = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False,
                                use_cache=True, pad_token_id=tokenizer.pad_token_id)
        answers = tokenizer.batch_decode(tokens[:, inputs.input_ids.shape[-1]:], skip_special_tokens=True)
        for job, answer in zip(batch, answers, strict=True):
            (short, long), method = parse_response(answer)
            sid = job["id"]
            row = dict(id=sid, short=short, long=long, method=method, response=answer)
            save(archive / (sha256(sid.encode()).hexdigest() + ".json"), row)
            rows[sid] = row
        print(panel_name, len(rows), "/", len(jobs), flush=True)
    if smoke:
        if any(row["method"] != "model_json" for row in rows.values()):
            raise ValueError("Reasoner smoke output did not parse")
        return
    path = Path("data/text") / f"{panel_name}.jsonl"
    seal = path.with_suffix(".seal.json")
    counts = dict(Counter(row["method"] for row in rows.values()))
    rows_in_order = [rows[job["id"]] for job in jobs]
    save_rows(path, ({k: row[k] for k in ("id", "short", "long")} for row in rows_in_order))
    save(seal, dict(**config, text_sha256=digest(path), windows=len(jobs), parse_methods=counts))
    print(panel_name, "sealed", len(jobs), counts, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--validate", action="store_true")
    args = p.parse_args()
    proof = verify_reasoner()
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    tokenizer.padding_side = "left"
    if args.validate:
        for panel in PANELS:
            for cond in CONDITIONS:
                n = [len(tokenizer.apply_chat_template(messages(job, cond), tokenize=True,
                    add_generation_prompt=True, enable_thinking=False, return_dict=False))
                    for job in read_rows(Path("data/morphology_requests") / f"{panel}_{cond}.jsonl")]
                if max(n) + MAX_NEW > MAX_CONTEXT:
                    raise ValueError(f"External prompt exceeds capacity: {panel}/{cond}")
                print(panel, cond, len(n), max(n), flush=True)
        return
    if args.device == "cpu":
        from transformers.models.qwen3_5 import modeling_qwen3_5 as implementation

        # The installed CUDA kernels advertise availability even in a CPU-only process.
        for name in ("causal_conv1d_update", "causal_conv1d_fn", "torch_chunk_gated_delta_rule",
                     "torch_recurrent_gated_delta_rule"):
            setattr(implementation, name, unwrap(getattr(implementation, name)))
    torch.manual_seed(42)
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        BASE, local_files_only=True, dtype=torch.bfloat16, device_map=args.device,
        attn_implementation="sdpa")
    model = PeftModel.from_pretrained(base, ADAPTER, is_trainable=False).eval()
    for panel in PANELS:
        for cond in CONDITIONS:
            generate_panel(panel, cond, model, tokenizer, args.device, proof, args.smoke)


if __name__ == "__main__":
    main()
