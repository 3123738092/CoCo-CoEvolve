"""Read-only checkpoint evaluation on the frozen TimesX historical test cohort."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path.cwd()
A80 = ROOT / "source80"
A29 = ROOT / "source29_nas"
R60_RUN = ROOT.parent / "coco_r60_f2_server27_20261202"
TRANSFER = Path("/path/to/shared/kairos/runs/coco_r60_f3_20261130/transfer")
REFERENCE = A80 / "coco_timesx_20261127"
HISTORIC = REFERENCE / "r20_f0_f1_history_test_20261127"
R20 = REFERENCE / "grpo_online_36_20261127_095200/reasoner/checkpoint-000020/adapter"
R30_RUN = A80 / "coco_multiround_ten_20261130/reward_F1"
R40_RUN = TRANSFER / "coco_multiround_twenty_20261130/reward_F1"
R60 = R60_RUN / "reward_F2/checkpoint-000060/adapter"
R_CONTROL = A29 / "reasoner/checkpoint-000040/adapter"
F1 = REFERENCE / "r20_f1_dev_20261127/forecaster/adapter"
F2 = TRANSFER / "coco_multiround_f2_20261130/fitted/adapter"
F_CONTROL = A29 / "F_round2/adapter"
REASONERS = {
    "R40_control": R_CONTROL, "R40": R40_RUN / "checkpoint-000040/adapter",
    "R60": R60, "R30": R30_RUN / "checkpoint-000030/adapter", "R20": R20, "R0": None,
}
FORECASTERS = {"F0": None, "F1": F1, "F2": F2, "F2_control": F_CONTROL}
READOUTS = {"R40_control": ["F2_control"], "R40": ["F1", "F2"], "R60": ["F2"],
            "R30": ["F1"], "R20": ["F0", "F1"], "R0": ["F0"]}
MODES = ("native", "empty")


def read(path):
    return json.loads(path.read_text())


def lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def hashfile(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    if path.exists():
        assert path.read_bytes() == payload, f"Existing artifact conflicts with {path}"
        return
    temp = path.with_suffix(".tmp")
    temp.write_bytes(payload)
    temp.replace(path)


def prepare():
    from grpo_online_sampler import adapter_hash
    from infer_timesx import export_prompts
    from run_coco import checkpoint

    freezer = REFERENCE / "freeze_global"
    frozen = read(freezer / "freeze.json")
    assert hashfile(freezer / "inputs.jsonl") == frozen["input_sha256"]
    assert hashfile(freezer / "labels.jsonl") == frozen["labels_sha256"]
    historic_rows = lines(freezer / "inputs.jsonl")
    rows = [row for row in historic_rows if row["split"] == "test"]
    pairs = read(HISTORIC / "paired_windows.json")
    by_id = {row["id"]: row for row in rows}
    assert len(rows) == len(by_id) == len(pairs) == 1010
    assert by_id.keys() == {row["id"] for row in pairs}
    assert all(len(row["history"]) == 96 and len(row["forecast_timestamps"]) == 12
               for row in rows)
    assert all(not any(key in row for key in ("values", "targets", "future_values")) for row in rows)
    assert Counter(row["source"] for row in pairs) == {"CommodityPrice": 550, "Currency": 100, "SearchTrend": 360}
    for mode in MODES:
        export_prompts(ROOT / "prompts" / f"{mode}.jsonl", rows, mode)
    assert hashfile(ROOT / "prompts/native.jsonl") == hashfile(HISTORIC / "prompts/native_test.jsonl")
    assert adapter_hash(R20) == read(HISTORIC / "rollouts/native_test/config.json")["adapter_revision"]
    assert adapter_hash(F1) == read(HISTORIC / "results.json")["prediction_seal"]["f1_adapter_sha256"]
    assert hashfile(REASONERS["R40"] / "adapter_model.safetensors") == read(R40_RUN / "step-000040.json")["adapter_sha256"]
    assert adapter_hash(F2) == read(F2.parent / "fit_receipt.json")["f2_adapter_sha256"]
    assert hashfile(R60 / "adapter_model.safetensors") == read(R60_RUN / "evaluation_before_F3/seal.json")["r60_weights_sha256"]
    control = read(A29 / "R40_receipt.json")
    control_f = read(F_CONTROL.parent / "fit_receipt.json")
    assert control["steps"] == 40 and control_f["updates"] == 320
    assert hashfile(R_CONTROL / "adapter_model.safetensors") == control["r40_weights_sha256"] == control_f["r40_weights_sha256"]
    assert adapter_hash(F_CONTROL) == control_f["adapter_sha256"]
    save(ROOT / "design.json", {
        "test_windows": len(rows), "modes": MODES, "readouts": READOUTS,
        "parent_freeze_sha256": hashfile(freezer / "freeze.json"),
        "input_sha256": frozen["input_sha256"], "labels_sha256": frozen["labels_sha256"],
        "reasoner_base": str(checkpoint("llm_base")), "forecaster_base": str(checkpoint("chronos_base")),
        "reasoners": {name: None if path is None else {"path": str(path), "sha256": ("ea3585d5beea2ff93ef718dd1f4554019baaf3db750dd673a0f1f170c3b139f3" if name == "R30" else adapter_hash(path))}
                      for name, path in REASONERS.items()},
        "forecasters": {name: None if path is None else {"path": str(path), "sha256": adapter_hash(path)}
                        for name, path in FORECASTERS.items()},
        "prompts": {mode: hashfile(ROOT / "prompts" / f"{mode}.jsonl") for mode in MODES},
        "rollouts": 5, "max_tokens": 256, "temperature": 1., "covariate_batch_size": 8,
        "reasoner_dtype": "bfloat16", "forecaster_dtype": "float32",
        "prior_r20_native_rollouts_reused": 1010,
    })
    print("Frozen 1,010 test windows, prompt match and checkpoint lineage verified", flush=True)


def sample(name):
    from vllm import LLM
    from vllm.lora.request import LoRARequest
    from local_vllm_rollouts import sample as generate

    design = read(ROOT / "design.json")
    adapter = design["reasoners"][name]
    base = Path(design["reasoner_base"])
    output = ROOT / "rollouts" / name
    needed = [mode for mode in MODES if not (name == "R20" and mode == "native")]
    if all((output / mode / "complete.json").is_file() for mode in needed):
        return
    if adapter is not None:
        digest = sha256()
        for filename in ("adapter_config.json", "adapter_model.safetensors"):
            digest.update(filename.encode())
            with (Path(adapter["path"]) / filename).open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(chunk)
        if digest.hexdigest() != adapter["sha256"]:
            raise ValueError(f"Reasoner adapter hash mismatch: {name}")
    model = LLM(model=str(base.resolve()), dtype="bfloat16", enable_lora=adapter is not None,
                max_lora_rank=32, max_model_len=8192, max_num_seqs=32,
                max_num_batched_tokens=8192, gpu_memory_utilization=.69,
                enforce_eager=True, generation_config="vllm")
    request = None if adapter is None else LoRARequest("coco", 1, adapter["path"])
    for mode in needed:
        prompt_path = ROOT / "prompts" / f"{mode}.jsonl"
        assert hashfile(prompt_path) == design["prompts"][mode]
        prompts = lines(prompt_path)
        config = {
            "engine": "vllm", "input_sha256": design["prompts"][mode],
            "base_revision": base.name, "adapter_revision": None if adapter is None else adapter["sha256"],
            "max_model_len": 8192, "max_tokens": 256, "n": 5, "dtype": "bfloat16",
            "temperature": 1., "max_num_seqs": 32, "max_num_batched_tokens": 8192,
        }
        generate(model, request, prompts, output / mode, config)
        save(output / mode / "complete.json", {"windows": len(prompts)})


def covariates(name, mode, rows, folder=None):
    """Use the same M/C, batch-seeded history noise and parser as infer_timesx."""
    import numpy as np
    from infer_timesx import batch_inputs, batches, covariate_frames, parse_forecast

    if folder is None:
        folder = (HISTORIC / "rollouts/native_test" if name == "R20" and mode == "native"
                  else ROOT / "rollouts" / name / mode)
    prompts = {row["id"]: row for row in lines(ROOT / "prompts" / f"{mode}.jsonl")}
    methods, fingerprints, records = Counter(), {}, []
    for group in batches(rows, 8):
        normalized, h, rendered = batch_inputs(group, mode)
        history = np.stack([item[0] for item in normalized])
        means = np.asarray([item[1] for item in normalized])
        stds = np.asarray([item[2] for item in normalized])
        seed = int(sha256("\n".join(row["id"] for row in group).encode()).hexdigest()[:7], 16) + 42
        rollouts = []
        for row, prompt, (_, _, _, values) in zip(group, rendered, normalized, strict=True):
            sid = row["id"]
            path = folder / f"{sha256(sid.encode()).hexdigest()}.json"
            payload = path.read_bytes()
            cached = json.loads(payload)
            assert prompt == prompts[sid]["prompt"]
            assert all(cached[key] == value for key, value in prompts[sid].items())
            assert len(cached["responses"]) == 5
            fingerprints[sid] = sha256(payload).hexdigest()
            trajectories = []
            for idx, response in enumerate(cached["responses"]):
                nums, info = parse_forecast(response, h, idx, values)
                if not np.isfinite(nums).all():
                    nums, info = [float(values[-1])] * h, {"method": "nonfinite_fallback"}
                trajectories.append(nums)
                methods[info["method"]] += 1
            rollouts.append(trajectories)
        rollouts = np.asarray(rollouts, dtype=np.float64)
        median = np.median(rollouts, axis=1)
        variance = np.var(rollouts, axis=1).astype(np.float32)
        scaled = ((median - means[:, None]) / (stds[:, None] + 1e-8)).astype(np.float32)
        context, future = covariate_frames(history, scaled, variance, stds, seed=seed)
        context = context[["target", "llm_cov", "confidence"]].to_numpy().reshape(len(group), 96, 3)
        future = future[["llm_cov", "confidence"]].to_numpy().reshape(len(group), 12, 2)
        for idx, row in enumerate(group):
            records.append(dict(id=row["id"], history=context[idx].T.astype(np.float32),
                                future=np.vstack([np.full(12, np.nan), future[idx].T]).astype(np.float32),
                                mean=float(means[idx]), scale=float(stds[idx]) or 1.))
    assert sum(methods.values()) == 5050 and len(fingerprints) == 1010
    return records, {"parse_methods": dict(methods), "rollout_config_sha256": hashfile(folder / "config.json"),
                     "rollout_manifest_sha256": sha256(json.dumps(fingerprints, sort_keys=True).encode()).hexdigest()}


def evaluate(name, device="cuda:0"):
    import torch
    from chronos.chronos2 import Chronos2Model
    from coco_ts.adapters import load_adapter
    from grpo_online_sampler import adapter_hash
    from matched_readout import predict
    from run_coco import checkpoint

    design = read(ROOT / "design.json")
    freezer = REFERENCE / "freeze_global"
    rows = [row for row in lines(freezer / "inputs.jsonl") if row["split"] == "test"]
    ids = {row["id"] for row in rows}
    data, receipts = {}, {}
    published = name == "published"
    if published:
        published_r = "2a19df36ac0a95a6a3be226de6087d8144d6dcb4"
        published_f = "dba959d620b690d31f9a8378a2886c616ed77e44"
        path = Path(checkpoint("chronos_adapter"))
        assert path.name == published_f
        f_hashes = {
            "adapter_config.json": "9d523fa4f0a62bf62033d4693855cffb3896295a3d04d7b04f99eb37aebe2f36",
            "adapter_model.safetensors": "e2ff6bcf5e35ad9d7e9199481ece4f095c53754423d7f925613e12138638f39c",
        }
        assert all(hashfile(path / filename) == fingerprint for filename, fingerprint in f_hashes.items())
        parents = {"published_F": {"path": str(path), "sha256": adapter_hash(path)}}
    else:
        parents = {forecaster: design["forecasters"][forecaster] for forecaster in READOUTS[name]}
    for mode in MODES:
        folder = None
        if published:
            folder = ROOT / "published_rollouts" / f"{mode}_test"
            source = read(folder / "config.json")
            assert source["input_sha256"] == design["prompts"][mode]
            assert source["adapter_revision"] == published_r
            assert source["base_revision"] == Path(design["reasoner_base"]).name
            assert source["n"] == design["rollouts"] and source["max_tokens"] == design["max_tokens"]
            assert source["temperature"] == design["temperature"]
            assert sum(item.name != "config.json" for item in folder.glob("*.json")) == 1010
        data[mode], receipts[mode] = covariates(name, mode, rows, folder)

    out = ROOT / "evaluations" / name
    pfile = out / "predictions.json"
    seal = out / "seal.json"
    provenance = {"design_sha256": hashfile(ROOT / "design.json"), "rollouts": receipts}
    if published:
        provenance["author_weights"] = {"reasoner_revision": published_r, "forecaster_revision": published_f,
                                        "forecaster_files_sha256": f_hashes, "readout_device": device}
    if seal.exists():
        assert read(seal) == {**provenance, "predictions_sha256": hashfile(pfile)}
        predictions = read(pfile)
    else:
        predictions = {}
        for forecaster, parent in parents.items():
            base = Chronos2Model.from_pretrained(checkpoint("chronos_base"), device_map=device,
                                                dtype=torch.float32, local_files_only=True).eval().requires_grad_(False)
            if parent is None:
                model = base
            else:
                assert adapter_hash(parent["path"]) == parent["sha256"]
                model = load_adapter(base, parent["path"], local_files_only=True).eval()
            predictions[forecaster] = predict(model, base, data)
            del model, base
            torch.cuda.empty_cache()
        save(pfile, predictions)
        save(seal, {**provenance, "predictions_sha256": hashfile(pfile)})

    labels = {row["id"]: row["values"] for row in lines(freezer / "labels.jsonl") if row["split"] == "test"}
    assert labels.keys() == ids and len(labels) == 1010 and all(len(v) == 12 for v in labels.values())
    cohort = {row["id"]: row for row in read(HISTORIC / "paired_windows.json")}
    panel = {"all": ids, "no_exact_earlier_event_repeat": {sid for sid in ids if cohort[sid]["exact_event_novel"]}}
    assert len(panel["no_exact_earlier_event_repeat"]) == 652
    for source in sorted({row["source"] for row in cohort.values()}):
        panel[source] = {sid for sid in ids if cohort[sid]["source"] == source}
    errors, metrics = {}, {}
    for forecaster, modes in predictions.items():
        for mode, by_id in modes.items():
            assert by_id.keys() == labels.keys()
            condition = f"{name}/{forecaster}/{mode}"
            errors[condition] = by_error = {
                sid: mean(abs(a - b) for a, b in zip(labels[sid], data["values"], strict=True)) / data["scale"]
                for sid, data in by_id.items()
            }
            metrics[condition] = {}
            for key, group in panel.items():
                by_series = defaultdict(list)
                for sid in sorted(group):
                    by_series[cohort[sid]["series"]].append(by_error[sid])
                metrics[condition][key] = {
                    "windows": len(group), "series": len(by_series),
                    "nmae": mean(by_error[sid] for sid in sorted(group)),
                    "series_equal_nmae": mean(map(mean, by_series.values())),
                }
    save(out / "scores.json", {"metrics": metrics, "per_window": errors,
                              "predictions_sha256": hashfile(pfile), "design_sha256": provenance["design_sha256"]})
    print(json.dumps({key: value["all"] for key, value in metrics.items()}), flush=True)
    if name in {"R40_control", "R40"}:
        compare_endpoints()


def compare_endpoints():
    lhs = ROOT / "evaluations" / "R40_control" / "scores.json"
    rhs = ROOT / "evaluations" / "R40" / "scores.json"
    if not lhs.exists() or not rhs.exists():
        return
    control, alternating = read(lhs), read(rhs)
    assert control["design_sha256"] == alternating["design_sha256"] == hashfile(ROOT / "design.json")
    subset = {row["id"] for row in read(HISTORIC / "paired_windows.json") if row["exact_event_novel"]}
    result = {"r_updates": 40, "f_updates": 640, "windows": 1010, "modes": {}}
    for mode in MODES:
        a = control["per_window"][f"R40_control/F2_control/{mode}"]
        b = alternating["per_window"][f"R40/F2/{mode}"]
        assert a.keys() == b.keys() and len(a) == 1010 and subset <= a.keys()
        result["modes"][mode] = {}
        for name, group in [("all", sorted(a)), ("no_exact_earlier_event_repeat", sorted(subset))]:
            delta = [a[sid] - b[sid] for sid in group]
            result["modes"][mode][name] = {
                "windows": len(group), "control_nmae": mean(a[sid] for sid in group),
                "alternating_nmae": mean(b[sid] for sid in group), "mean_delta": mean(delta),
                "wins": sum(d < 0 for d in delta), "losses": sum(d > 0 for d in delta),
                "ties": sum(d == 0 for d in delta),
            }
    save(ROOT / "same_budget.json", result)


def compare():
    compare_endpoints()
    all_errors, metrics = {}, {}
    for name in REASONERS:
        result = read(ROOT / "evaluations" / name / "scores.json")
        all_errors.update(result["per_window"])
        metrics.update(result["metrics"])
    order = ["R0/F0", "R20/F0", "R20/F1", "R30/F1", "R40/F1", "R40/F2", "R60/F2"]
    comparisons = {}
    contrasts = list(zip(order[1:], order[:-1])) + [("R40_control/F2_control", "R40/F2")]
    cohort = {row["id"]: row for row in read(HISTORIC / "paired_windows.json")}
    for lhs, rhs in contrasts:
        for mode in MODES:
            a, b = all_errors[f"{lhs}/{mode}"], all_errors[f"{rhs}/{mode}"]
            assert a.keys() == b.keys() == cohort.keys()
            delta = {sid: a[sid] - b[sid] for sid in a}
            by_series = defaultdict(list)
            for sid, value in delta.items():
                by_series[cohort[sid]["series"]].append(value)
            comparisons[f"{lhs} vs {rhs}/{mode}"] = {
                "mean_delta": mean(delta.values()), "series_equal_delta": mean(map(mean, by_series.values())),
                "wins": sum(d < 0 for d in delta.values()), "ties": sum(d == 0 for d in delta.values()),
                "losses": sum(d > 0 for d in delta.values()),
            }
    result = {"windows": 1010, "order": order, "metrics": metrics, "paired": comparisons,
              "design_sha256": hashfile(ROOT / "design.json")}
    official = ROOT / "evaluations" / "published" / "scores.json"
    if official.is_file():
        published = read(official)
        assert published["design_sha256"] == result["design_sha256"]
        result["published_coco"] = published["metrics"]
    save(ROOT / "results.json", result)
    labels = ["R0 + F0", "R20 + F0", "R20 + F1", "R30 + F1",
              "R40 + F1", "R40 + F2", "R60 + F2", "先 R 后 F：R40 + 第 2 轮 F"]
    table = [
        "# TimesX 历史测试集 · 1,010 窗",
        "",
        "每窗使用 96 步历史预测 12 步。nMAE 按窗等权，越低越好。",
        "",
        "| 评测组合 | 原始 E nMAE | 空 E nMAE | 原始 E 较上一步 |",
        "| --- | ---: | ---: | ---: |",
    ]
    control = "R40_control/F2_control"
    for idx, (key, label) in enumerate(zip(order + [control], labels, strict=True)):
        raw = metrics[f"{key}/native"]["all"]["nmae"]
        empty = metrics[f"{key}/empty"]["all"]["nmae"]
        delta = comparisons[f"{key} vs {order[idx - 1]}/native"]["mean_delta"] if 0 < idx < len(order) else None
        change = "—" if delta is None else f"{delta:+.6f}"
        table.append(f"| {label} | {raw:.6f} | {empty:.6f} | {change} |")
    table += ["", "## 同预算终点", "",
              "两条路线均累计更新 R 40 步和 F 640 步。下表差值为先 R 后 F 减交替训练。",
              "", "| 输入 | nMAE 差值 | 先 R 后 F 胜／负／平 |",
              "| --- | ---: | ---: |"]
    for mode, title in [("native", "原始 E"), ("empty", "空 E")]:
        pair = comparisons[f"{control} vs R40/F2/{mode}"]
        table.append(f"| {title} | {pair['mean_delta']:+.6f} | {pair['wins']}／{pair['losses']}／{pair['ties']} |")
    if "published_coco" in result:
        table += ["", "## 作者发布 CoCo 权重", "",
                  "复用作者 Reasoner 的五条封存轨迹，按本轮相同的 M/C 口径重算作者 Forecaster。",
                  "", "| 输入 | nMAE | 无逐字重复的 652 窗 nMAE |",
                  "| --- | ---: | ---: |"]
        for mode, title in [("native", "原始 E"), ("empty", "空 E")]:
            score = result["published_coco"][f"published/published_F/{mode}"]
            table.append(f"| {title} | {score['all']['nmae']:.6f} | {score['no_exact_earlier_event_repeat']['nmae']:.6f} |")
    report = ROOT / "summary.md"
    report_content = "\n".join(table) + "\n"
    if report.exists():
        assert report.read_text() == report_content
    else:
        pending = report.with_suffix(".tmp")
        pending.write_text(report_content)
        pending.replace(report)


if __name__ == "__main__":
    action, *args = sys.argv[1:]
    {"prepare": prepare, "sample": sample, "evaluate": evaluate, "compare": compare}[action](*args)
