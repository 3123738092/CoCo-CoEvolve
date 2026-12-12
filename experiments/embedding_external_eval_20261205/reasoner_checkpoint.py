"""Pin the trained morphology Reasoner used for both external T conditions."""
from pathlib import Path

from data import digest, read_json

RUN = Path("/path/to/research/kairos/runs/fusion_comparison_20261205/b_kairos_terra")
BASE = Path("/path/to/research/kairos/models/Qwen3.5-4B")
ADAPTER = RUN / "model/adapter_best"
ADAPTER_SHA = "db0fabcfbe925961da287a7bd2d95cb07a475bfa1fd9bf2be012cf97365d9af3"
MODEL = "Qwen3.5-4B+Kairos-Terra-SFT"


def verify_reasoner():
    proof = RUN / "dev/prediction_seal.json"
    sft = RUN / "model/preflight.json"
    if (digest(ADAPTER / "adapter_model.safetensors") != ADAPTER_SHA
            or read_json(proof)["reasoner"] != ADAPTER_SHA
            or read_json(sft)["model"] != str(BASE)):
        raise ValueError("Text Reasoner differs from the sealed TimesX student")
    return dict(model=MODEL, adapter=str(ADAPTER), reasoner_sha256=ADAPTER_SHA,
                base=str(BASE), timesx_dev_seal_sha256=digest(proof))
