"""Check provenance and assemble the five new cells alongside the archived Table 5 cells."""

from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import mean
import sys


ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent
OLD_ROOT = RUNS / "coco_timesx_r100_20261204"
ARCHIVE = OLD_ROOT / "diagnostics"
REF = RUNS / "coco_timesx_20261127"
MATCHED = RUNS / "coco_multiround_matched_readout_20261130"
R40_PAIR = RUNS / "coco_multiround_twenty_20261130"
HISTORICAL_PAIR = RUNS / "coco_timesx_r40_feedback_historical_20261208"
TRAIN = RUNS / "coco_multiround_ten_20261130/prepared"
FIT_INPUTS = REF / "r20_f1_dev_20261127/fit_inputs.jsonl"
TRAIN_PROMPTS = RUNS / "coco_multiround_f2_20261130/prompts/native_train.jsonl"
F1 = REF / "r20_f1_dev_20261127/forecaster/adapter"
R20, SEQ, ALT = "R20", "R40_seq", "R40_alt"
NAMES = (R20, SEQ, ALT)
OLD_NAMES = {R20: "R20", ALT: "R40"}
INPUTS = {"development": MATCHED / "prepared/dev_inputs.jsonl", "historical": REF / "freeze_global/inputs.jsonl"}
SPLITS = {"development": ("validation", 418), "historical": ("test", 1010)}
MODELS = {R20: ARCHIVE / "F2_R20", SEQ: ROOT / "F2_R40_seq", ALT: ARCHIVE / "F2_R40"}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    result = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def adapter_hash(path):
    result = sha256()
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        result.update(name.encode())
        result.update((path / name).read_bytes())
    return result.hexdigest()


def write(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=2) + "\n")
    temporary.replace(path)


def rows(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def receipt(model, f1):
    info = read(model / "fit_receipt.json")
    for key, expected in dict(parent=f1, seed=42, updates=320, batch_size=16, lr=1e-5,
                              optimizer="fresh AdamW", mode="both", train_windows=5110).items():
        if info[key] != expected:
            raise ValueError(f"{model}: fit differs for {key}")
    if info["train_freeze"] != read(TRAIN / "train_freeze.json") or info["adapter_sha256"] != adapter_hash(model / "adapter"):
        raise ValueError(f"{model}: inputs or adapter fingerprint changed")
    return info


def checked_scores(path):
    score_path, seal_path = path / "scores.json", path / "seal.json"
    score, seal = read(score_path), read(seal_path)
    if (score["seal_sha256"] != digest(seal_path) or score["predictions_sha256"] != seal["predictions_sha256"]
            or seal["predictions_sha256"] != digest(path / "predictions.json")):
        raise ValueError(f"{path}: scores do not match their forecast seal")
    return score, seal


def preflight():
    pair_plan = read(HISTORICAL_PAIR / "plan.json")
    rails = {name: read(R40_PAIR / name / "branch.json") for name in ("reward_F0", "reward_F1")}
    for field in ("r20_weights_sha256", "optimizer_sha256", "start_step", "steps", "protocol"):
        if rails["reward_F0"][field] != rails["reward_F1"][field]:
            raise ValueError(f"R40 parents differ in {field}")
    for mode, judge in (("reward_F0", "F0"), ("reward_F1", "F1")):
        path = Path(pair_plan["adapters"][mode]["path"])
        if rails[mode]["judge"] != judge or adapter_hash(path) != pair_plan["adapters"][mode]["sha256"]:
            raise ValueError(f"Unexpected judge or weights in {mode}")
    f1 = adapter_hash(F1)
    old = {name: receipt(MODELS[name], f1) for name in (R20, ALT)}
    alt_adapter = Path(pair_plan["adapters"]["reward_F1"]["path"])
    if old[ALT]["rollout_receipt"]["r40_weights_sha256"] != digest(alt_adapter / "adapter_model.safetensors"):
        raise ValueError("The archived alternating F2 belongs to a different R40")
    train_ids = [row["id"] for row in rows(TRAIN / "train_inputs.jsonl")]
    if (len(set(train_ids)) != 5110 or [row["id"] for row in rows(FIT_INPUTS) if row["split"] == "train"] != train_ids
            or [row["id"] for row in rows(TRAIN_PROMPTS)] != train_ids):
        raise ValueError("The train cohorts, prompt order, or covariate batches differ")
    scores, sources = {}, {}
    for panel, (split, count) in SPLITS.items():
        scores[panel], sources[panel] = {}, {}
        for readout, name in OLD_NAMES.items():
            for trained in (R20, ALT):
                folder = ARCHIVE / panel / name / f"F2_{OLD_NAMES[trained]}"
                _, seal = checked_scores(folder)
                if seal["forecaster"] != old[trained]["adapter_sha256"] or seal["split"] != split or seal["windows"] != count:
                    raise ValueError(f"Old cell checkpoint or coverage changed: {folder}")
                scores[panel][f"{trained}/{readout}"] = digest(folder / "scores.json")
                source = seal["sources"]["native"]
                if sources[panel].setdefault(readout, source) != source:
                    raise ValueError(f"Archived {panel}/{readout} caches differ between rows")
    seq_adapter = Path(pair_plan["adapters"]["reward_F0"]["path"])
    seq_test = HISTORICAL_PAIR / "reward_F0/cache/native/config.json"
    test_config = read(seq_test)
    if (test_config["rollout_receipt"]["adapter_revision"] != pair_plan["adapters"]["reward_F0"]["sha256"]
            or test_config["input_sha256"] != digest(INPUTS["historical"]) or test_config["batch_size"] != 8):
        raise ValueError("Sequential test cache does not match the declared checkpoint and cohort")
    spec = dict(f1_sha256=f1, arms=pair_plan["adapters"], parent_r20=rails["reward_F0"]["r20_weights_sha256"],
                seq_weights_sha256=digest(seq_adapter / "adapter_model.safetensors"),
                archived_scores=scores, archived_sources=sources, train_prompts_sha256=digest(TRAIN_PROMPTS),
                scope="supplement the archived two by two, seed 42",
                historical_seq_cache=str(HISTORICAL_PAIR / "reward_F0/cache"),
                historical_seq_config_sha256=digest(seq_test),
                contrast_sign="lower nMAE is better; alt minus seq; seq minus R20")
    path = ROOT / "plan.json"
    if path.exists() and read(path) != spec:
        raise ValueError("The frozen experiment plan changed")
    write(path, spec)


def summarize(data, series):
    terms = []
    for key, a, b in (("refresh", ALT, SEQ), ("extra_updates", SEQ, R20), ("total", ALT, R20)):
        by_series = {}
        for sid in sorted(series):
            by_series.setdefault(series[sid], []).append(data[a][sid] - data[b][sid])
        clusters = [(sum(values), len(values)) for values in by_series.values()]
        rng = random.Random(42)
        bootstrap = sorted(sum(s for s, _ in draw) / sum(n for _, n in draw)
                           for draw in (rng.choices(clusters, k=len(clusters)) for _ in range(4000)))
        effects = [delta for group in by_series.values() for delta in group]
        terms.append((key, dict(delta=mean(effects), cluster_bootstrap_95=[bootstrap[100], bootstrap[3899]],
                                 wins=sum(d < 0 for d in effects), ties=sum(d == 0 for d in effects),
                                 losses=sum(d > 0 for d in effects))))
    return dict(terms)


def training_noise_matches(paired):
    paths = {R20: REF / "r20_f1_dev_20261127/covariates/native_fit",
             SEQ: ROOT / "covariates/train", ALT: RUNS / "coco_multiround_f2_20261130/fit_cache"}
    if paired:
        paths.update({arm: ROOT / "covariates/paired" / arm for arm in (R20, ALT)})
    pairs = ((R20, SEQ), (SEQ, ALT), (R20, ALT))
    matches = {f"{left}/{right}": 0 for left, right in pairs}
    for row in rows(TRAIN / "train_inputs.jsonl"):
        sid = row["id"]
        filename = sha256(sid.encode()).hexdigest() + ".json"
        covariates = {name: read(path / filename) for name, path in paths.items()}
        if any(item["id"] != sid for item in covariates.values()):
            raise ValueError(f"Training covariate ID mismatch: {sid}")
        for left, right in pairs:
            matches[f"{left}/{right}"] += covariates[left]["context"][2] == covariates[right]["context"][2]
    return dict(windows=5110, exact_matches=matches)


def final(paired=False):
    plan = read(ROOT / "plan.json")
    models = dict(MODELS)
    if paired:
        models.update({arm: ROOT / "paired_models" / arm for arm in (R20, ALT)})
    f2 = {name: receipt(path, plan["f1_sha256"]) for name, path in models.items()}
    if f2[SEQ]["rollout_receipt"]["r40_weights_sha256"] != plan["seq_weights_sha256"]:
        raise ValueError("Sequential F2 was not trained on the same-parent R40-seq")
    if paired:
        for arm in (R20, ALT):
            original = receipt(MODELS[arm], plan["f1_sha256"])
            if f2[arm]["rollout_receipt"] != original["rollout_receipt"]:
                raise ValueError(f"Input trajectories changed during the paired refit: {arm}")
    panels = {}
    for panel, (split, count) in SPLITS.items():
        series = {row["id"]: row["series"] for row in rows(INPUTS[panel]) if row["split"] == split}
        if len(series) != count:
            raise ValueError(f"Wrong evaluation denominator for {panel}")
        grid, contrasts = {name: {} for name in NAMES}, {}
        for readout in NAMES:
            data = {}
            source = plan["archived_sources"][panel].get(readout)
            for trained in NAMES:
                archived = not paired and SEQ not in (trained, readout)
                if archived:
                    path = ARCHIVE / panel / OLD_NAMES[readout] / f"F2_{OLD_NAMES[trained]}"
                    if digest(path / "scores.json") != plan["archived_scores"][panel][f"{trained}/{readout}"]:
                        raise ValueError(f"Archived score changed: {path}")
                elif paired and trained != SEQ:
                    path = ROOT / "paired_scores" / panel / trained / readout
                else:
                    path = ROOT / "scores" / panel / trained / readout
                score, seal = checked_scores(path)
                native = seal["sources"]["native"]
                if source is None:
                    source = native
                if (source != native or seal["forecaster"] != f2[trained]["adapter_sha256"]
                        or seal["split"] != split or seal["windows"] != count):
                    raise ValueError(f"Score does not share its declared row and column: {path}")
                if readout == SEQ and native["sampling"]["adapter_revision"] != plan["arms"]["reward_F0"]["sha256"]:
                    raise ValueError(f"Unexpected sequential evaluation adapter: {path}")
                data[trained] = score["per_window"]["native/both"]
                if data[trained].keys() != series.keys():
                    raise ValueError(f"Unexpected score window IDs at {path}")
                grid[trained][readout] = dict(nmae=mean(data[trained].values()), archived=archived,
                                              scores_sha256=digest(path / "scores.json"))
            contrasts[readout] = summarize(data, series)
        panels[panel] = dict(windows=count, series=len(set(series.values())), matrix=grid, training_effects=contrasts)
    noise = training_noise_matches(paired)
    if paired and any(count != 5110 for count in noise["exact_matches"].values()):
        raise ValueError(f"Paired Gaussian training noise does not match: {noise}")
    path = ROOT / ("paired_matrix.json" if paired else "matrix.json")
    write(path, dict(plan_sha256=digest(ROOT / "plan.json"), paired_forecaster_refits=paired,
                     train_lookback_c_noise=noise, panels=panels))


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "preflight":
        preflight()
    elif command in ("final", "paired"):
        final(paired=(command == "paired"))
    else:
        raise SystemExit(f"Unknown action: {command}")
