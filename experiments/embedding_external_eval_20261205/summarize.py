"""Summarize the same three formally selected seeds for each A-line arm."""
from pathlib import Path
from statistics import mean

from data import read_json, save

ARMS = ("H", "Tminus", "Tplus", "Nminus", "Nplus")


def main():
    values = {}
    for panel, metric in (("cik", "rcrps"), ("timemmd", "nmae_series_equal")):
        work = {}
        for endpoint in ("short", "long"):
            groups = {}
            for arm in ARMS:
                root = Path("outputs") / panel / arm / endpoint
                scores = {str(seed): read_json(root / str(seed) / "scores.json")[metric] for seed in (45, 46, 47)}
                groups[arm] = dict(mean=mean(scores.values()), seeds=scores)
            work[endpoint] = dict(groups=groups, comparisons={
                "Nminus_minus_Tminus": groups["Nminus"]["mean"] - groups["Tminus"]["mean"],
                "Nplus_minus_Tplus": groups["Nplus"]["mean"] - groups["Tplus"]["mean"],
            })
        values[panel] = dict(metric=metric, endpoints=work)
    save(Path("outputs/summary.json"), values)


if __name__ == "__main__":
    main()
