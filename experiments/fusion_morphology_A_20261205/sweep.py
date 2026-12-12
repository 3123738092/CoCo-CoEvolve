"""Select short- and long-budget hyperparameters symmetrically on development."""
import argparse
from pathlib import Path
from statistics import mean
import subprocess
import sys
from time import sleep

from data import digest, read_json, save

RATES = ("3e-6", "1e-5", "3e-5")
KAIROS_RATES = ("3e-5", "1e-4", "3e-4")
TUNE_SEEDS = (42, 43)
FINAL_SEEDS = (45, 46, 47)
SHORT = 320
SCREEN = 640
LONG = 1600


def result(root, rate, seed, end):
    home = root / rate / str(seed)
    summary = read_json(home / "summary.json")
    endpoint = {"short": SHORT, "screen": SCREEN}.get(end)
    point = (next((p for p in summary["curve"] if p["step"] == endpoint), None)
             if endpoint is not None else summary["best"])
    if point is None or digest(home / point["checkpoint"]) != point["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint missing or changed in {home}")
    return dict(home=str(home), stop=summary["stop"], last=summary["curve"][-1]["step"], **point)


def train(args, root, rate, seed, cap):
    out = root / rate / str(seed)
    summary = out / "summary.json"
    if summary.exists():
        record = read_json(summary)
        if record["curve"][-1]["step"] >= cap or record["stop"] == "plateau":
            return
    command = [sys.executable, "fit_interface.py", "--data", str(args.data), "--out", str(out),
               "--interface", args.interface, "--condition", args.condition, "--seed", str(seed),
               "--lr", rate, "--cap", str(cap)]
    if args.native_cache:
        command.extend(("--native-cache", str(args.native_cache)))
    subprocess.run(command, check=True)


def ranked(root, rates, stage):
    return sorted(rates, key=lambda rate: (mean(result(root, rate, seed, stage)["nmae"]
                                               for seed in TUNE_SEEDS), float(rate)))


def run(args):
    group = args.out.resolve()
    plan = group / "selection.json"
    tune, final = group / "tune", group / "final"
    candidate_rates = KAIROS_RATES if args.interface == "kairos_teacher" else RATES
    while not all((args.data / f"{part}_{args.condition}.seal.json").is_file() for part in ("train", "dev")):
        print(f"Waiting for both sealed {args.condition} cohorts", flush=True)
        sleep(30)
    if not plan.exists():
        for rate in candidate_rates:
            for seed in TUNE_SEEDS:
                train(args, tune, rate, seed, SCREEN)
        short_rate = ranked(tune, candidate_rates, "short")[0]
        shortlist = ranked(tune, candidate_rates, "screen")[:2]
        for rate in shortlist:
            for seed in TUNE_SEEDS:
                train(args, tune, rate, seed, LONG)
        rates = {"short": short_rate, "long": ranked(tune, shortlist, "long")[0]}
        save(plan, dict(interface=args.interface, condition=args.condition, rates=rates, promoted=shortlist,
                        tuning_seeds=TUNE_SEEDS, formal_seeds=FINAL_SEEDS,
                        search={stage: {rate: [result(tune, rate, s, stage) for s in TUNE_SEEDS]
                                        for rate in (shortlist if stage == "long" else candidate_rates)}
                                for stage in ("short", "screen", "long")}))
    rates = read_json(plan)["rates"]
    for seed in FINAL_SEEDS:
        train(args, final, rates["short"], seed, SHORT)
        train(args, final, rates["long"], seed, LONG)
    lock = {}
    for stage, rate in rates.items():
        lock[stage] = {str(seed): result(final, rate, seed, stage) for seed in FINAL_SEEDS}
    lock["long_config_at_320"] = {str(seed): result(final, rates["long"], seed, "short") for seed in FINAL_SEEDS}
    save(group / "final_lock.json", dict(selection_sha256=digest(plan), interface=args.interface,
                                        condition=args.condition, checkpoints=lock))
    print(f"Formal short and long checkpoints locked in {group}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--interface", choices=("history", "text", "numeric", "coco", "kairos_teacher"), required=True)
    parser.add_argument("--condition", choices=("native", "no_events"), required=True)
    parser.add_argument("--native-cache", type=Path)
    run(parser.parse_args())
