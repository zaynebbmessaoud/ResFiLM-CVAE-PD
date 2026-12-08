"""
Configuration du générateur v3 (ResFiLM-CBVAE compact + perte calibrée) et portes de hachage.

Toutes les valeurs ci-dessous sont celles du cahier des charges « Générateur v3 » ; elles sont fixées AVANT
toute exécution et ne doivent pas être ajustées d'après les résultats (§0.5, §6).

Hachages :
  - `config_hash` d'un entraînement : SHA-256 du JSON canonique de sa configuration (qui contient le
    `full_hash` de preprocess_v3) ; écrit dans le point de contrôle et vérifié à la reprise ;
  - `frozen_hash` de `generator_v3_config.json` (configuration gelée après l'étape C) ; vérifié avant tout
    entraînement des splits 0 à 3 : un paramètre modifié sans recalcul bloque l'entraînement.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Optional

PKG_DIR = Path(__file__).resolve().parent
REPO_DIR = PKG_DIR.parent
# Variables d'environnement pour Colab (dossier Drive partagé) ; sinon dossier du dépôt.
OUT_ROOT = Path(os.environ.get("GENERATOR_V3_OUT", REPO_DIR / "generator_v3_out"))
FROZEN_NAME = "generator_v3_config.json"

ARCHS = ("legacy", "gap", "tpool")
LOSSES = ("legacy", "l1", "sigma", "sigma_ms", "sigma_ms_fb")
MODES = ("interp", "prior")

# [GEN-NEW] Valeurs du cahier des charges (§2). Ne pas modifier après avoir vu un résultat.
DEFAULTS = {
    "version": "gen_v3",
    "data": {  # [GEN-8]
        "split_seed_calibration": 42, "exclude_looped": True,
        "val": {"method": "GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=4242)",
                "test_size": 0.125, "random_state": 4242, "groups": "speaker_id", "K_val": 3,
                "val_starts": "round(linspace(lo, hi, K))"},
    },
    "model": {  # [GEN-1] [GEN-2]
        "img_h": 128, "img_w": 128, "num_classes": 2, "cond_dim": 64, "latent_dim": 64,
        "enc_channels": [32, 64, 128, 256], "dropout": 0.10, "legacy_hidden": 512,
        "head_hidden": 256, "tpool_channels": 64, "tpool_std_eps": 1e-5,
        "compact_dec_start": [128, 8, 8], "compact_dec_channels": [128, 128, 64, 32, 16],
        "param_budget_non_legacy": 6_000_000,
    },
    "train": {
        "optimizer": "AdamW", "lr": 5e-4, "weight_decay": 1e-4, "clip_grad_norm": 5.0, "batch_size": 32,
        "max_epochs": 150, "early_stop_start": 30, "patience": 20,
        "kl_cycles": 4, "kl_ramp_ratio": 0.90, "checkpoint_every": 5,
    },
    "loss": {  # [GEN-3] [GEN-4]
        "legacy_beta_max": 5e-4, "grad_weight": 1.0,
        "sigma_beta_max": 1.0, "sigma_min": 0.005, "floor_alert": 0.05,
        "view_weights": {"pix": 1.0, "grad": 0.5, "pool2": 0.5, "pool4": 0.5},
        "free_bits_lambda": 0.1, "sigma_c": 0.05, "au_threshold": 0.01,
    },
    "generation": {  # [GEN-6]
        "interp_lambda": [0.25, 0.75], "interp_noise": 0.15, "post_threshold": None,
    },
    "audit": {  # [GEN-7]
        "pool": 4, "n_per_class": 500, "near_copy_quantile": 5.0, "bootstrap_B": 2000, "bootstrap_seed": 0,
        "n_diversity": 500,
    },
    "eligibility": {  # §2.7
        "min_au": 10, "max_near_copy": 0.15, "max_floor_frac": 0.05, "tie_rel": 0.01,
    },
    "plan": {  # §2.7
        "A": {"loss": "legacy", "archs": ["legacy", "gap", "tpool"], "seed": 42},
        "B": {"losses": ["l1", "sigma", "sigma_ms", "sigma_ms_fb"], "seed": 42},
        "C": {"seeds": [42, 43, 44], "modes": ["interp", "prior"]},
        "final_splits": [0, 1, 2, 3],
    },
}


class HashMismatch(RuntimeError):
    """Configuration modifiée sans recalcul du hash, ou produite avec d'autres données."""


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_json(obj) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def preprocess_full_hash() -> str:
    """`full_hash` gelé de preprocess_v3 (la config doit être gelée)."""
    from preprocess_v3.config import CONFIG_PATH, load_config
    return load_config(CONFIG_PATH, require_frozen=True)["full_hash"]


def run_config(arch: str, loss: str, seed: int, split_seed: int = 42, purpose: str = "ablation",
               fixed_epochs: Optional[int] = None, params: Optional[dict] = None,
               pre_hash: Optional[str] = None) -> dict:
    """Configuration complète d'un entraînement. `purpose` : 'ablation' (split 42, validation, arrêt précoce)
    ou 'final' (tous les locuteurs d'entraînement, `fixed_epochs` époques, pas de validation)."""
    assert arch in ARCHS and loss in LOSSES and purpose in ("ablation", "final")
    if purpose == "ablation":
        assert split_seed == DEFAULTS["data"]["split_seed_calibration"], "ablation : split 42 seulement"
    else:
        assert fixed_epochs is not None and fixed_epochs > 0
    cfg = {"arch": arch, "loss": loss, "seed": int(seed), "split_seed": int(split_seed), "purpose": purpose,
           "fixed_epochs": fixed_epochs, "params": copy.deepcopy(DEFAULTS if params is None else params),
           "preprocess_full_hash": pre_hash or preprocess_full_hash()}
    cfg["config_hash"] = sha256_json({k: v for k, v in cfg.items() if k != "config_hash"})
    return cfg


def check_run_config(cfg: dict) -> None:
    h = sha256_json({k: v for k, v in cfg.items() if k != "config_hash"})
    if h != cfg.get("config_hash"):
        raise HashMismatch("[GEN] configuration d'entraînement modifiée sans recalcul de config_hash")


def run_name(cfg: dict) -> str:
    base = f"{cfg['arch']}_{cfg['loss']}_s{cfg['seed']}"
    return base if cfg["purpose"] == "ablation" else f"final_split{cfg['split_seed']}_{base}"


def make_frozen(arch: str, loss: str, mode: str, e_star: int, provenance: dict,
                pre_hash: Optional[str] = None) -> dict:
    """[GEN-NEW] Configuration gelée après l'étape C (§2.7, « Gel »)."""
    fz = {"description": "Générateur v3 gelé (étape C, split 42). Ne pas éditer à la main.",
          "arch": arch, "loss": loss, "mode": mode, "E_star": int(e_star), "params": copy.deepcopy(DEFAULTS),
          "preprocess_full_hash": pre_hash or preprocess_full_hash(), "provenance": provenance}
    fz["frozen_hash"] = sha256_json({k: v for k, v in fz.items() if k != "frozen_hash"})
    return fz


def write_json(obj, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_frozen(path, pre_hash: Optional[str] = None) -> dict:
    """Charge la configuration gelée ; HashMismatch si un paramètre a changé sans recalcul du hash, si les
    paramètres diffèrent de DEFAULTS, ou si preprocess_v3 n'est plus le même."""
    fz = json.loads(Path(path).read_text(encoding="utf-8"))
    if sha256_json({k: v for k, v in fz.items() if k != "frozen_hash"}) != fz.get("frozen_hash"):
        raise HashMismatch(f"[GEN] {path} : modifié sans recalcul de frozen_hash")
    if fz["params"] != DEFAULTS:
        raise HashMismatch(f"[GEN] {path} : paramètres différents de ceux du code (generator_v3/config.py)")
    if fz["preprocess_full_hash"] != (pre_hash or preprocess_full_hash()):
        raise HashMismatch(f"[GEN] {path} : full_hash de preprocess_v3 différent")
    return fz
