"""
Expérience en aval v3 : configuration fixée AVANT exécution (§2 du cahier des charges « Aval v3 ») et porte de
hachage (§0.6).

Toutes les valeurs de `PARAMS` sont fixées ici, avant tout résultat. Les modifier après avoir vu un résultat est
interdit ; un écart va dans DEVIATIONS.md, section « Aval v3 ». `PARAMS` est haché (`params_hash`) et ce hash
est écrit dans chaque sortie et dans le gel qui précède la lecture des tests (D8).
"""
import copy
import hashlib
import json
import os
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
REPO_DIR = PKG_DIR.parent
OUT_ROOT = Path(os.environ.get("DOWNSTREAM_V3_OUT", REPO_DIR / "downstream_v3_out"))
GEN_OUT = Path(os.environ.get("GENERATOR_V3_OUT", REPO_DIR / "generator_v3_out"))
WAV_DIR = Path(os.environ.get("PREPROCESS_V3_WAV_DIR", REPO_DIR / "audio_wav"))

# §0.6 — porte de hachage
EXPECTED_PRE_HASH = "f79b486278f9f0e3c3085bf9677c26adf062f2fb675e453a66ace3b8b1dc8cf7"
EXPECTED_FROZEN_PREFIX = "c2f78fed87bb"
EXPECTED_AMENDMENTS = {"A1": "a67f0c30066da705afbd2d79d967d314359ca50a8e410bb327b5ef0799b2845c",
                       "A2": "64b9c784184cda0bc8e5bcab65ce60e4dbeadac9746aaa73d50b18df3d41f51b",
                       "A3": "f3e0896ce8040e5127faf595632e19696b91b591c6374c99db76b3e520267376"}
# Module de sélection v2.1 repris inchangé (§2.4) : empreinte au tag pre-aval-v3.
CBVAE_CORE_SHA256 = "a3dbce2ffaf5ad2f05dc4e2df0fad78dbb215406272a39180ffb4156a658932d"

SCENARIOS = ("S0", "S1", "S2", "S3", "S4", "S5", "S6a", "S6b")
CLASSIFIERS = ("light_cnn", "cdil_cnn", "logreg_stats")
CNN_CLASSIFIERS = ("light_cnn", "cdil_cnn")
REFERENCES = ("acoustic", "floor_duration", "floor_level")   # réel seul, non augmenté

PARAMS = {
    "version": "aval_v3",
    "splits": {"confirmation": [0, 1, 2, 3], "calibration": 42},
    "val": {"method": "GroupShuffleSplit(test_size=0.125, random_state=4242)", "test_size": 0.125,
            "random_state": 4242},
    "generator": {"arch": "tpool", "loss": "l1", "mode": "prior", "E_star": 112, "seed": 42,
                  "n_train_speakers": 70, "post_threshold": None},
    "gate_G0": {"min_ok_splits": 3, "n_splits": 4, "max_mean_nc_star": 0.15},
    "gate_G1": {"min_margin_auc": 0.05, "cv_folds": 5, "primary": "light_cnn", "floors": ["floor_duration", "floor_level"]},
    "pool": {"n_candidates_per_class": 3000, "n_selected_per_class": 500, "seed_offset": 5000,
             "lpips_refs": "première fenêtre de chaque enregistrement d'entraînement (1 par enregistrement, comme le v2)",
             "variants": ["recon", "util", "random_s0", "random_s1", "random_s2", "random_s3", "random_s4", "first500"]},
    "rules_selh": {"ssim_ms_rho_max": 0.9, "conf_off_if_selector_invalid": True, "eps_percentile": 5},
    "scenarios": {"N_per_class": 500, "S1_copies": 4,
                  "specaugment": {"noise_sigma": 0.015, "noise_p": 0.5, "scale": [0.9, 1.1], "max_freq_mask": 8,
                                  "max_time_mask": 10},
                  "S2_variant_by_seed_index": True, "synthetic_weight": 1.0, "hard_labels": True},
    "cnn": {"optimizer": "AdamW", "lr": 1e-3, "weight_decay": 1e-4, "batch_size": 32, "max_epochs": 30,
            "plateau_patience": 3, "plateau_factor": 0.5, "early_stop_patience": 7, "clip_grad_norm": 1.0,
            "restore_best": True, "seeds": [42, 43, 44], "cdil": {"channels": 32, "depth": 6, "dropout": 0.1}},
    "logreg": {"penalty": "l2", "C": 1.0, "max_iter": 1000},
    "metrics": {"threshold": 0.5, "primary": "auc_speaker", "primary_contrast": ["S4", "S1"],
                "primary_classifier": "light_cnn"},
    "bootstrap": {"B": 2000, "seed": 4243, "unit": "locuteurs uniques (100)"},
    "contrasts_secondary": [["S4", "S0"], ["S4", "S2"], ["S4", "S3"], ["S5", "S1"]],
    "diagnostics": {"n_sweep": [250, 500, 1000], "n_sweep_split": 42},
}


def params_hash(params: dict = PARAMS) -> str:
    return sha256_json(params)


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def sha256_json(obj) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_hash(root) -> str:
    root = Path(root)
    if not root.exists():
        return "absent"
    if root.is_file():
        return file_sha256(root)
    h = hashlib.sha256()
    for p in sorted(x for x in root.rglob("*") if x.is_file() and "__pycache__" not in x.parts):
        h.update(p.relative_to(root).as_posix().encode() + b"\0")
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def write_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_jsonable) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _jsonable(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


class HashGateError(RuntimeError):
    """§0.6 : un hash ne correspond pas ; arrêt avant tout calcul."""


class GateStop(RuntimeError):
    """Porte G0 ou G1 non franchie : arrêt et rapport, la suite n'est pas lancée."""


def protected_paths(gen_out=None) -> dict:
    """Fichiers qui ne doivent jamais changer (§0.1)."""
    gen_out = Path(gen_out or GEN_OUT)
    out = {f"gen_out/{k}": gen_out / k for k in ("runs", "runs_cyc", "amendA1", "amendA2", "amendA3",
                                                 "generator_v3_config.json")}
    out["code/preprocess_v3"] = REPO_DIR / "preprocess_v3"
    out["code/generator_v3"] = REPO_DIR / "generator_v3"
    out["code/cbvae_core.py"] = REPO_DIR / "cbvae_core.py"
    out["code/frozen_rules.json"] = REPO_DIR / "frozen_rules.json"
    return out


def protected_hashes(gen_out=None) -> dict:
    return {k: tree_hash(p) for k, p in protected_paths(gen_out).items()}


def check_protected(before: dict, gen_out=None) -> None:
    after = protected_hashes(gen_out)
    changed = [k for k in before if before[k] != after[k]]
    if changed:
        raise HashGateError(f"[AVAL] fichiers antérieurs modifiés : {changed}")


def hash_gate(gen_out=None, pre_hash: str = None, frozen: dict = None, cbvae_sha: str = None) -> dict:
    """§0.6 : full_hash de preprocess_v3, frozen_hash de generator_v3_config.json, hashs A1, A2, A3, empreinte
    du module de sélection v2.1. Lève HashGateError au premier écart."""
    from generator_v3.config import load_frozen, preprocess_full_hash
    gen_out = Path(gen_out or GEN_OUT)
    pre = pre_hash if pre_hash is not None else preprocess_full_hash()
    if pre != EXPECTED_PRE_HASH:
        raise HashGateError(f"[AVAL] full_hash de preprocess_v3 = {pre} ≠ {EXPECTED_PRE_HASH}")
    if frozen is None:
        p = gen_out / "generator_v3_config.json"
        if not p.exists():
            raise HashGateError(f"[AVAL] {p} absent")
        try:
            frozen = load_frozen(p, pre_hash=pre)
        except Exception as e:  # HashMismatch
            raise HashGateError(f"[AVAL] {p} : {e}")
    if not str(frozen.get("frozen_hash", "")).startswith(EXPECTED_FROZEN_PREFIX):
        raise HashGateError(f"[AVAL] frozen_hash {frozen.get('frozen_hash')} ne commence pas par {EXPECTED_FROZEN_PREFIX}")
    if frozen.get("amendments") != EXPECTED_AMENDMENTS:
        raise HashGateError(f"[AVAL] hashs d'amendements {frozen.get('amendments')} ≠ {EXPECTED_AMENDMENTS}")
    g = PARAMS["generator"]
    if (frozen["arch"], frozen["loss"], frozen["mode"], frozen["E_star"]) != (g["arch"], g["loss"], g["mode"], g["E_star"]):
        raise HashGateError("[AVAL] configuration gelée ≠ tpool / l1 / prior / 112")
    sha = cbvae_sha if cbvae_sha is not None else file_sha256(REPO_DIR / "cbvae_core.py")
    if sha != CBVAE_CORE_SHA256:
        raise HashGateError(f"[AVAL] cbvae_core.py modifié ({sha[:12]}… ≠ {CBVAE_CORE_SHA256[:12]}…)")
    return {"preprocess_full_hash": pre, "frozen_hash": frozen["frozen_hash"], "amendments": frozen["amendments"],
            "cbvae_core_sha256": sha, "params_hash": params_hash(), "frozen": copy.deepcopy(frozen)}


def check_ckpt_amendments(ckpt_path) -> None:
    """Hashs d'A1, A2, A3 présents dans un point de contrôle de générateur."""
    import torch
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    am = ck.get("amendments") or ck["run_config"].get("amendments", {})
    if any(am.get(k) != v for k, v in EXPECTED_AMENDMENTS.items()):
        raise HashGateError(f"[AVAL] {ckpt_path} : hashs d'amendements {am}")
