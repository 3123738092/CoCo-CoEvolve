"""Distribute the fixed R40 training prompts and verify their combined cache."""

from hashlib import sha256
import json
from os import link
from pathlib import Path
import sys

from prepare import digest, save


def split(prompts, directory, count):
    lines = prompts.read_text().splitlines(keepends=True)
    rows = [json.loads(line) for line in lines]
    if len(rows) != 5110 or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Expected 5,110 distinct frozen R40 training prompts")
    directory.mkdir(exist_ok=True)
    shards = []
    for index in range(count):
        path = directory / f"part_{index:02d}.jsonl"
        payload = "".join(lines[index::count])
        if path.exists() and path.read_text() != payload:
            raise ValueError(f"Shard identity changed at {path}")
        if not path.exists():
            path.write_text(payload)
        shards.append(dict(name=path.name, windows=len(lines[index::count]), input_sha256=digest(path)))
    save(directory / "manifest.json", dict(windows=len(rows), prompts_sha256=digest(prompts), shards=shards))


def merge(directory, raw, output, r40):
    manifest = json.loads((directory / "manifest.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    ids, configs = set(), {}
    for item in manifest["shards"]:
        path = directory / item["name"]
        folder = raw / path.stem
        config_file = folder / "config.json"
        cfg = json.loads(config_file.read_text())
        if digest(path) != cfg["input_sha256"] or cfg["input_sha256"] != item["input_sha256"] or cfg["n"] != 5:
            raise ValueError(f"Sampler config differs from the frozen shard: {path}")
        configs[path.stem] = digest(config_file)
        for row in map(json.loads, path.open()):
            identity = row["id"]
            if identity in ids:
                raise ValueError(f"Repeated raw rollout {identity}")
            ids.add(identity)
            name = sha256(identity.encode()).hexdigest() + ".json"
            source = folder / name
            packet = json.loads(source.read_text())
            if any(packet.get(key) != value for key, value in row.items()) or len(packet["responses"]) != 5:
                raise ValueError(f"Missing or invalid raw rollout packet: {identity}")
            target = output / name
            if not target.exists():
                link(source, target)
            elif digest(target) != digest(source):
                raise ValueError(f"Existing combined packet differs: {identity}")
    if len(ids) != manifest["windows"]:
        raise ValueError("Combined rollout coverage differs from the frozen manifest")
    save(output / "config.json", dict(windows=len(ids), dtype="bfloat16", n=5,
                                      r40_weights_sha256=digest(r40 / "adapter_model.safetensors"),
                                      prompt_shards_sha256=digest(directory / "manifest.json"),
                                      raw_configs_sha256=configs))
    print("verified raw rollout coverage", len(ids), flush=True)


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "split":
        split(Path(args[0]), Path(args[1]), int(args[2]))
    elif mode == "merge":
        merge(*map(Path, args))
    else:
        raise SystemExit("usage: f2_rollout_shards.py split PROMPTS DIR COUNT | merge DIR RAW OUTPUT R40_ADAPTER")
