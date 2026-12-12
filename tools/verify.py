"""Audit archived scores without a GPU, network access, training labels or third-party packages."""
import collections
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean, fmean

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "evidence"
S = E / "schedule"
PANELS = {"development": 418, "historical": 1010}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def same(actual, expected, label):
    check(math.isclose(actual, expected, rel_tol=0, abs_tol=1e-10),
          f"{label} has {actual} instead of {expected}")


def provenance():
    manifest = read(ROOT / "provenance.json")
    files = {p.relative_to(ROOT).as_posix() for name in ("experiments", "evidence", "report")
             for p in (ROOT / name).rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    check(set(manifest) == files, f"Archive coverage mismatch {files ^ set(manifest)}")
    for name, item in manifest.items():
        digest = sha(ROOT / name)
        check(digest == item["packaged_sha256"], f"Digest mismatch in {name}")
        if item["change"] == "none":
            check(digest == item["source_sha256"], f"Source mismatch in {name}")
    print(f"Verified {len(files)} archived files against the manifest.")
    return manifest


def cohorts():
    freeze = E / "splits/freeze.json"
    roles = read(E / "splits/validation_roles.json")
    check(sha(freeze) == roles["original_freeze_sha256"], "Different frozen cohort")
    check(read(freeze)["counts"] == roles["original_counts"], "Split counts differ")
    counts = collections.Counter(x["role"] for x in roles["rows"])
    check(counts == {"dev": 418, "acceptance": 438, "exclude_boundary": 296}, "Validation roles")
    dev = {x["id"] for x in roles["rows"] if x["role"] == "dev"}
    ids = set(read(S / "early/evaluations/R0/scores.json")["per_window"]["R0/F0/native"])
    check(len(ids) == 1010 and not ids.intersection(x["id"] for x in roles["rows"]), "Panel overlap")
    return {"development": dev, "historical": ids}


def score_files(ids):
    values = {}
    for file in sorted(E.rglob("scores.json")):
        if file.parent.name == "events":
            continue
        panel = "development" if "development" in file.parts else "historical"
        score = read(file)
        seal = file.with_name("seal.json")
        check(read(seal)["predictions_sha256"] == score["predictions_sha256"], file)
        if "seal_sha256" in score:
            check(sha(seal) == score["seal_sha256"], file)
        for key, per_window in score["per_window"].items():
            check(set(per_window) == ids[panel], f"Wrong cohort {file} {key}")
            check(all(math.isfinite(x) and x >= 0 for x in per_window.values()), file)
            result = mean(per_window.values())
            same(result, score["metrics"][key]["all"]["nmae"], file)
            values[file.parent.relative_to(E).as_posix(), key] = result
    print(f"Recomputed {len(values)} score means from aligned window errors.")
    return values


def fusion(ids):
    timesx = read(E / "fusion/timesx.json")["scores"]
    cik = read(E / "fusion/cik.json")["endpoints"]
    groups = dict(H="history", Tminus="text_no_events", Tplus="text_native",
                  Nminus="numeric_no_events", Nplus="numeric_native")
    print("Table 1                    H       T-       T+       N-       N+")
    for task in ("TimesX", "CiK"):
        for budget in ("short", "long"):
            cells = []
            for label, name in groups.items():
                runs = []
                for seed in (45, 46, 47):
                    if task == "TimesX":
                        s = timesx[f"{name}__{budget}__{seed}.json"]
                        check(set(s["per_window"]) == ids["historical"], name)
                        value = mean(s["per_window"].values())
                        same(value, s["nmae"], name)
                    else:
                        group = cik[budget]["groups"][label]
                        value = group["seeds"][str(seed)]
                    runs.append(value)
                if task == "CiK":
                    same(mean(runs), group["mean"], label)
                cells.append(mean(runs))
            print(f"{task:8} {budget:9}", " ".join(f"{x:8.4f}" for x in cells))


def event_probe(ids):
    probe = read(E / "events/scores.json")
    check(probe["seal"] == read(E / "events/predictions_seal.json"), "Event seal")
    rows = probe["rows"]
    check(len(rows) == len({r["id"] for r in rows}) == 48, "Repeated event window")
    check({r["id"] for r in rows} <= ids["development"], "Unexpected event ID")
    sources = collections.defaultdict(lambda: collections.defaultdict(list))
    for row in rows:
        sources[row["source"]][row["series"]].append(row["selected_without_y"])
    check(len(sources) == 3 and all(sum(map(len, x.values())) == 16 for x in sources.values()), "Unbalanced event probe")
    estimates = {k: fmean(r["selected_without_y"][k] for r in rows)
                 for k in ("raw", "no_events", "wrong_events", "empty")}
    print("Section 5.1.3", " ".join(f"{k} {v:.6f}" for k, v in estimates.items()))
    recorded = probe["decision"]["primary"]["evidence"]
    for condition, x in recorded.items():
        same(estimates["raw"], x["raw_mae"], "events")
        same(estimates[condition], x["control_mae"], condition)
    rng = random.Random(1795961832)
    draws = {"no_events": [], "wrong_events": []}
    clusters = [list(group.values()) for group in sources.values()]
    for _ in range(2000):
        sample = [[r for _ in series for r in rng.choice(series)] for series in clusters]
        for cond, vals in draws.items():
            vals.append(fmean(fmean(r[cond] - r["raw"] for r in source) for source in sample))
    for cond, vals in draws.items():
        vals.sort()
        interval = [vals[49], vals[1949]]
        for a, b in zip(interval, probe["decision"]["bootstrap_95_series_cluster"][cond]):
            same(a, b, cond)
        print(f"  {cond} minus raw, 95% CI [{interval[0]:+.6f}, {interval[1]:+.6f}]")


def ablation(scores):
    fixed = "schedule/long/diagnostics/historical/R40/"
    x = scores[fixed + "F2_R40", "history"]
    mc = [scores["ablation/historical", "native/" + c] for c in ("M", "C_future", "both")]
    same(mc[0], scores[fixed + "F2_R40", "native/M"], "M only")
    same(mc[-1], scores[fixed + "F2_R40", "native/both"], "M and C")
    print("Table 2     X, X+M, X+M+future C, X+M+full C")
    print("           ", " ".join(f"{v:.6f}" for v in [x] + mc))
    print("Separate 640-step history fit", format(scores[fixed + "F2_history", "history"], ".6f"))


def schedule(scores):
    final = read(S / "final_comparison.json")
    costs = final["full_chain_budget"]
    check(costs == {"R_steps_per_arm": 100, "F_steps_per_arm": 1600,
                    "alternating_M_C_trajectories": 5*5110*5, "fixed_F0_M_C_trajectories": 5110*5}, costs)
    for route, begin in (("alternating", 3), ("fixed_f0", 1)):
        root = S / "long" / route
        previous = "F0" if begin == 1 else read(root / "F2/fit_receipt.json")["f2_adapter_sha256"]
        log = (root / "forecaster_updates.log").read_text().splitlines()
        check([int(r.split()[1]) for r in log] == [1, *range(40, 321, 40)]*(6-begin), "F log steps")
        for i in range(begin, 6):
            fit = read(root / f"F{i}/fit_receipt.json")
            check(fit["parent"] == previous and fit["updates"] == 320 and fit["train_windows"] == 5110, root)
            previous = fit["adapter_sha256"]
        for panel in PANELS:
            path = root / "R100" / panel / "F5"
            check(read(path / "seal.json")["forecaster"] == previous, path)
            for mode in ("native", "empty"):
                value = scores[path.relative_to(E).as_posix(), mode+"/both"]
                column = "fixed_F0" if route == "fixed_f0" else route
                same(value, final["endpoint"][panel][mode]["all"][column], path)
    print("Figure 1 and Table 3     Alt/native    Alt/empty    Sequential/native")
    mid = read(S / "midpoints/midpoint_scores.json")
    for i, j in [(0,0), (20,0), (20,1), (40,1), (40,2), (60,2), (60,3), (80,3), (80,4), (100,4), (100,5)]:
        if j <= 2:
            alt = [scores[f"schedule/early/evaluations/R{i}", f"R{i}/F{j}/{k}"] for k in ("native", "empty")]
        else:
            alt = [scores[f"schedule/long/alternating/R{i}/historical/F{j}", k+"/both"] for k in ("native", "empty")]
        seq = ""
        if i >= 40:
            if i == 40 and j == 1:
                v = scores["schedule/supplement/results/fixed_R40/historical/F1", "native/both"]
            elif i == 40:
                v = scores["schedule/early/evaluations/R40_control", "R40_control/F2_control/native"]
            elif i in (60,80):
                folder = f"schedule/midpoints/R{i}/historical/F{j}"
                v = scores[folder, "native/both"]
                data = mid[f"R{i}/F{j}"]
                check(sha(E / folder / "scores.json") == data["score_sha256"]["historical"], folder)
                same(v, data["metrics"]["historical"]["native/both"], folder)
            else:
                v = scores[f"schedule/long/fixed_f0/R100/historical/F{j}", "native/both"]
            seq = f"{v:.6f}"
        print(f"R{i:<3} F{j} ({j*320:4} steps) {alt[0]:12.6f} {alt[1]:12.6f} {seq:>19}".rstrip())


def matrix(scores, manifest):
    archive = read(E / "matrix/paired_matrix.json")
    plan = read(E / "matrix/plan.json")
    check(archive["plan_sha256"] == manifest["evidence/matrix/plan.json"]["source_sha256"], "Plan digest")
    check(archive["paired_forecaster_refits"], "Unpaired fit")
    noise = archive["train_lookback_c_noise"]
    check(list(noise["exact_matches"].values()) == [5110]*3, "Training noise mismatch")
    names = ["R20", "R40_seq", "R40_alt"]
    for panel in PANELS:
        stored = archive["panels"][panel]
        print("Table 4", panel, "             R20    R40(F0)    R40(F1)")
        for row in names:
            fit = read(E / "matrix" / row / "fit_receipt.json")
            check(fit["parent"] == plan["f1_sha256"] and fit["seed"] == 42 and fit["updates"] == 320, row)
            items = []
            for col in names:
                path = f"matrix/{panel}/{row}/{col}"
                cell = stored["matrix"][row][col]
                check(sha(E / path / "scores.json") == cell["scores_sha256"], path)
                check(read(E / path / "seal.json")["forecaster"] == fit["adapter_sha256"], path)
                err = scores[path, "native/both"]
                same(err, cell["nmae"], path)
                items.append(err)
            print(f"  {row:25}", " ".join(f"{x:10.6f}" for x in items))
        for col in names:
            val = [scores[f"matrix/{panel}/{row}/{col}", "native/both"] for row in names]
            for key, delta in (("refresh", val[2]-val[1]), ("extra_updates", val[1]-val[0]), ("total", val[2]-val[0])):
                same(delta, stored["training_effects"][col][key]["delta"], key)


def followup(scores):
    root = E / "followup"
    first = read(root / "anchor/first_step_audit.json")
    check(first["r0"] == read(root / "anchor/r0_receipt.json"), "R0 identity")
    check(first["r0"]["optimizer_updates"] == 0, "R0 was updated")
    check(len(set(first["r1_weights"].values())) == 2, "R1 identity")
    late = read(root / "plateau/final_results.json")
    history = read(root / "history/rescore.json")
    parent = "F0"
    for i in range(1, 6):
        node = f"F{i}"
        fit = read(root / "history" / node / "fit_receipt.json")
        check(fit["parent"] == parent and fit["mode"] == "history" and fit["seed"] == 42, node)
        check(fit["updates"] == 320 and fit["train_windows"] == 5110, node)
        parent = fit["adapter_sha256"]
        for panel in PANELS:
            path = f"followup/history/{panel}/{node}"
            stored = history[panel][node]
            check(sha(E / path / "scores.json") == stored["scores_sha256"], node)
            check(read(E / path / "seal.json")["forecaster"] == stored["forecaster"] == parent, node)
            same(scores[path, "history"], stored["means"]["history"], node)
    print("Post-report evidence           dev       historical")
    for row in ("history", "fixed", "switch"):
        vals = []
        for panel in PANELS:
            if row == "history":
                value = scores[f"followup/history/{panel}/F5", "history"]
            else:
                value = scores[f"followup/plateau/{row}/{panel}/updated_F", "native/both"]
                same(value, late["panels"][panel]["native/both"]["readouts"][row+"/updated_F"]["all"]["nmae"], row)
            vals.append(value)
        print(f"  {row:24} {vals[0]:10.6f} {vals[1]:14.6f}")


if __name__ == "__main__":
    archived = provenance()
    panels = cohorts()
    means = score_files(panels)
    fusion(panels)
    ablation(means)
    event_probe(panels)
    schedule(means)
    matrix(means, archived)
    followup(means)
    print("PASS    All archived-data checks completed.")
