"""Recompute, or read from frozen/, the SHA-256 identifiers listed in the article (no corpus data needed).

    python verify_hashes.py
"""
import hashlib
import json
from pathlib import Path

from ablation_arch.config import EXPECTED_FOLDS_HASH, abl_params_hash, code_sha
from downstream_v3.config import params_hash
from generator_v3.config import preprocess_full_hash

ROOT = Path(__file__).resolve().parent


def frozen(name, key):
    return json.loads((ROOT / "frozen" / name).read_text(encoding="utf-8"))[key]


checks = [
    ("preprocessing", "f79b4862", preprocess_full_hash(), "recomputed"),
    ("frozen generator configuration", "c2f78fed", frozen("generator_v3_config.json", "frozen_hash"), "stored"),
    ("downstream parameters", "71aa4608", params_hash(), "recomputed"),
    ("test freeze file", "e2e91e3f", frozen("freeze_D8.json", "sha256"), "stored"),
    ("sample-selection code", "a3dbce2f", hashlib.sha256((ROOT / "cbvae_core.py").read_bytes()).hexdigest(), "recomputed"),
    ("component-ablation parameters", "f669da99", abl_params_hash(), "recomputed"),
    ("ablation folds", "81d8ba22", EXPECTED_FOLDS_HASH, "stored"),
    ("ablation code (freeze_ABL.json)", frozen("freeze_ABL.json", "code_sha256")[:8], code_sha(), "recomputed"),
    ("amendment A1", "a67f0c30", frozen("amendment_A1.json", "sha256"), "stored"),
    ("amendment A2", "64b9c784", frozen("amendment_A2.json", "sha256"), "stored"),
    ("amendment A3", "f3e0896c", frozen("amendment_A3.json", "sha256"), "stored"),
]

if __name__ == "__main__":
    bad = 0
    for name, expected, got, how in checks:
        ok = got.startswith(expected)
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'}  {expected}  {name} ({how})")
    raise SystemExit(bool(bad))
