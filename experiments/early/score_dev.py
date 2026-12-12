"""Score sealed development forecasts from the matched R20 continuation."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

from prepare import digest, save


ARMS = ("R20", "reward_F0", "reward_F1")
MODES = ("native", "empty")


def main(reference, experiment):
    frozen = json.loads((experiment / "prepared/dev_freeze.json").read_text())
    input_path = experiment / "prepared/dev_inputs.jsonl"
    if digest(input_path) != frozen["input_sha256"]:
        raise ValueError("Development input hash changed")
    cohorts = {row["id"]: row for row in frozen["rows"]}
    bundle = {}
    sources = {}
    for arm in ARMS:
        for mode in MODES:
            directory = experiment / "predictions" / arm / mode
            cache = {}
            for identity in cohorts:
                path = directory / (sha256(identity.encode()).hexdigest() + ".json")
                packet = json.loads(path.read_text())
                if packet["id"] != identity or packet["mode"] != mode or len(packet["rollouts"]) != 5:
                    raise ValueError(f"Forecast packet mismatch: {identity}/{arm}/{mode}")
                cache[identity] = {"published_f": packet["values"], "direct_m": packet["median"],
                                   "history_std": packet["history_std"],
                                   "parse_methods": [x["method"] for x in packet["parse_info"]]}
                sources[str(path.relative_to(experiment))] = digest(path)
            bundle[arm + "/" + mode] = cache
    save(experiment / "dev_predictions.json", bundle)
    save(experiment / "dev_predictions_seal.json", {"sha256": digest(experiment / "dev_predictions.json"),
                                                      "dev_input_sha256": frozen["input_sha256"],
                                                      "source_predictions": sources})
    labels = {}
    for row in map(json.loads, (reference / "r20_f1_dev_20261127/fit_labels.jsonl").open()):
        if row["id"] in cohorts:
            if row["split"] != "validation":
                raise ValueError("A development target was bound to the wrong role")
            labels[row["id"]] = row["values"]
    if labels.keys() != cohorts.keys():
        raise ValueError("Development label IDs differ from sealed forecast IDs")
    scores = {}
    for condition, cache in bundle.items():
        scores[condition] = {}
        for identity, data in cache.items():
            scale = data["history_std"] or 1.0
            scores[condition][identity] = {
                name: mean(abs(a - b) for a, b in zip(data[name], labels[identity], strict=True)) / scale
                for name in ("published_f", "direct_m")}
    report = {"metrics": {}, "paired": {}, "per_window": scores}
    for condition, per_window in scores.items():
        report["metrics"][condition] = {}
        for source in ("all", *sorted({row["source"] for row in cohorts.values()})):
            ids = [identity for identity, row in cohorts.items() if source in ("all", row["source"])]
            report["metrics"][condition][source] = dict(windows=len(ids), **{
                name: mean(per_window[identity][name] for identity in ids)
                for name in ("published_f", "direct_m")})
    for mode in MODES:
        for name in ("published_f", "direct_m"):
            diffs = [scores["reward_F1/" + mode][identity][name] - scores["reward_F0/" + mode][identity][name]
                     for identity in cohorts]
            report["paired"][mode + "/" + name] = dict(F1_minus_F0=mean(diffs),
                                                        F1_wins=sum(x < 0 for x in diffs),
                                                        ties=sum(x == 0 for x in diffs),
                                                        F1_losses=sum(x > 0 for x in diffs))
    starts = {arm: json.loads((experiment / arm / "step-000021.json").read_text()) for arm in ARMS[1:]}
    first = list(zip(starts["reward_F0"]["groups"], starts["reward_F1"]["groups"], strict=True))
    shared = digest(experiment / "initial_r20_samples.json")
    if (any((left["id"], left["samples_sha256"]) != (right["id"], right["samples_sha256"]) for left, right in first)
            or any(r["sampling"]["initial_groups_sha256"] != shared for r in starts.values())):
        raise ValueError("The two arms did not receive the same first-step training windows and trajectories")
    report["first_update"] = dict(same_starting_policy=True, initial_groups_sha256=shared,
                                  same_sample_groups=sum(a["samples_sha256"] == b["samples_sha256"] for a,b in first),
                                  total_groups=len(first))
    save(experiment / "dev_scores.json", report)
    print(json.dumps(dict(metrics=report["metrics"], paired=report["paired"],
                          first_update=report["first_update"]), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
