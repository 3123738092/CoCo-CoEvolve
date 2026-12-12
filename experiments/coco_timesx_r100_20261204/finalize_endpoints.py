"""Verify the completed R100/F5 comparisons and compute paired endpoint differences."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean


def pair(path_a, path_b, mode):
    a = json.loads(path_a.read_text())["per_window"][mode]
    b = json.loads(path_b.read_text())["per_window"][mode]
    if set(a) != set(b):
        raise ValueError("Final endpoint panels lack identical windows")
    sources = {"all": list(a)}
    for sid in a:
        sources.setdefault(sid.split("/")[0], []).append(sid)
    sources["without_SearchTrend"] = [sid for sid in a if not sid.startswith("SearchTrend/")]
    result = {}
    for tag, ids in sources.items():
        by_series = defaultdict(list)
        diffs = [a[sid] - b[sid] for sid in ids]
        for sid, diff in zip(ids, diffs):
            by_series[sid.rsplit("::", 1)[0]].append(diff)
        result[tag] = dict(windows=len(ids), series=len(by_series),
                           alternating=mean(a[sid] for sid in ids), fixed_F0=mean(b[sid] for sid in ids),
                           alternating_minus_fixed=mean(diffs),
                           series_equal_delta=mean(map(mean, by_series.values())),
                           alternating_wins=sum(v < 0 for v in diffs), ties=sum(v == 0 for v in diffs),
                           fixed_wins=sum(v > 0 for v in diffs))
    return result


def finalize(root, snapshot):
    spec = {"alternating": ((60, 3), (80, 3), (80, 4), (100, 4), (100, 5)),
            "fixed_f0": ((60, 0), (80, 0), (100, 0), (100, 1), (100, 2), (100, 3), (100, 4), (100, 5))}
    panels = {}
    for arm, combinations in spec.items():
        info = snapshot[arm]
        expected = 40 if arm == "alternating" else 60
        if info["new_R_updates"] != expected or info["latest_R_step"]["step"] != 100:
            raise ValueError(f"Incomplete reasoner updates for {arm}")
        if len(info["F_receipts"]) != (3 if arm == "alternating" else 5):
            raise ValueError(f"Incomplete forecaster rounds for {arm}")
        panels[arm] = {}
        for r, f in combinations:
            for split, denominator in (("development", 418), ("historical", 1010)):
                name = f"R{r}/{split}/F{f}"
                metrics = info["score_receipts"][name]
                if set(metrics) != {"native/both", "empty/both"} or any(v["windows"] != denominator for v in metrics.values()):
                    raise ValueError(f"Missing frozen evaluation coverage for {arm}/{name}")
                panels[arm][name] = metrics
    comparisons = {}
    for split in ("development", "historical"):
        scores = Path(f"R100/{split}/F5/scores.json")
        comparisons[split] = {mode: pair(root / "alternating" / scores, root / "fixed_f0" / scores, f"{mode}/both")
                              for mode in ("native", "empty")}
    output = root / "final_comparison.json"
    payload = json.dumps(dict(panels=panels, endpoint= comparisons,
                              full_chain_budget={"R_steps_per_arm": 100, "F_steps_per_arm": 1600,
                                                 "alternating_M_C_trajectories": 127750, "fixed_F0_M_C_trajectories": 25550}),
                         ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if output.exists() and output.read_text() != payload:
        raise ValueError("The previously finalized endpoint comparison differs")
    if not output.exists():
        staging = output.with_suffix(".tmp")
        staging.write_text(payload)
        staging.replace(output)
