"""Build morphology features and evidence-matched numeric requests without reading Y."""
import argparse
import gzip
import json
from pathlib import Path

from coco_ts.model import normalize_history

from data import digest, identity_hash, native_paths, panel_rows, read_rows, save, save_rows


def request(row, teacher, condition, seed):
    packet = teacher["packet"]
    history = packet["history_X"]
    grid = packet["forecast_grid"]
    if ([p["timestamp"] for p in history] != row["history_timestamps"]
            or [p["value"] for p in history] != row["history"]
            or [p["timestamp"] for p in grid] != row["forecast_timestamps"]
            or [p["step"] for p in grid] != list(range(1, 13))):
        raise ValueError(f"Frozen TimesX data differs from teacher input: {row['id']}")
    info = [
        f"Sampling interval: {row['freq']} nominal",
        "Historical observations (date, value):",
        "\n".join(f"{p['timestamp']},{p['value']}" for p in history),
        "Forecast grid (step, date):",
        "\n".join(f"{p['step']},{p['timestamp']}" for p in grid),
    ]
    if condition == "native":
        info.extend((
            "Forecast target: " + json.dumps(packet["target"], ensure_ascii=False),
            "Paired external event evidence:",
            "\n".join(f"{event['event_id']}: {event['text']}" for event in packet["events_E"]) or "(none)",
        ))
    info.append("Forecast the 12 future observations in grid order. Output exactly 12 comma-separated numeric values on one line in the original units. Do not include any explanation.")
    return dict(id=row["id"], mode=condition, seed=seed, prompt="\n".join(info))


def bind(export, out):
    with gzip.open(export, "rt", encoding="utf-8") as stream:
        provenance = json.loads(next(stream))
        teacher = {r["id"]: r for r in map(json.loads, stream)}
    manifest = dict(terra_export_sha256=digest(export), original_artifacts=provenance, data={})
    seen = set()
    for panel in ("train", "dev", "historical", "acceptance"):
        input_path, windows = panel_rows(panel)
        seen.update(r["id"] for r in windows)
        archived = {} if panel == "acceptance" else {
            r["id"]: r["seed"] for r in read_rows(native_paths(panel)[0])
        }
        for condition in ("native", "no_events"):
            prompts, features = [], []
            for row in windows:
                sid = row["id"]
                t = teacher[sid]
                if t["panel"] != panel:
                    raise ValueError(f"Terra role differs: {sid}")
                seed = archived.get(sid, int(identity_hash(sid)[:7], 16) + 42)
                prompts.append(request(row, t, condition, seed))
                hist, center, scale, _ = normalize_history(row["history"])
                morphology = t["x_text"] if condition == "no_events" else t["e_short"] + "\n\n" + t["e_long"]
                features.append(dict(id=sid, series=row["series"], history=hist.tolist(),
                                     center=float(center), scale=float(scale or 1.0), morphology=morphology))
            name = f"{panel}_{condition}"
            prompt_path = out / "data" / "requests" / f"{name}.jsonl"
            text_path = out / "text_data" / f"{name}.jsonl"
            save_rows(prompt_path, prompts)
            save_rows(text_path, features)
            entry = dict(panel=panel, condition=condition, input_sha256=digest(input_path),
                         windows=len(windows), data_sha256=digest(text_path),
                         teacher_sha256=provenance["e_sha256" if condition == "native" else "x_sha256"],
                         request_sha256=digest(prompt_path))
            save(text_path.with_suffix(".seal.json"), entry)
            manifest["data"][name] = entry
            print(name, len(windows), entry["request_sha256"], flush=True)
    if seen != teacher.keys():
        raise ValueError("Frozen windows differ from Terra export")
    save(out / "input_manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    bind(args.export, args.out)
