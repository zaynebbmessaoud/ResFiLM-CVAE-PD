"""
Configuration gelée de l'ablation d'architecture (voir ABLATION_ARCH.md). Tout ce qui est ici est fixé AVANT
exécution ; `freeze_ABL.json` (phase A0) enregistre `abl_params_hash` et l'empreinte du code, et chaque phase
refuse de tourner si l'un ou l'autre a changé.
"""
import hashlib
import json
import os
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
REPO_DIR = PKG_DIR.parent
OUT_ROOT = Path(os.environ.get("ABL_ARCH_OUT", REPO_DIR / "ablation_arch_out"))

EXPECTED_FOLDS_HASH = "81d8ba224d000d4edf7190b586e359bf1d482b7d709f8126a195e768f9e007fb"
N_FOLDS = 5
FOLDS = list(range(N_FOLDS))

ARMS = ("full", "nofilm", "nores", "nonn", "nograd")
OPTIONAL_ARMS = ("nofilm_nores",)
ALL_ARMS = ARMS + OPTIONAL_ARMS

ABL_PARAMS = {
    "version": "ablation_arch_v1",
    "status": "exploratoire, déclarée avant exécution",
    "generator": {"arch": "tpool", "loss": "l1", "seed": 42, "protocol": "cycle_end_v1", "max_epochs": 150},
    "arms": {
        "full": {"film": True, "residual": True, "up": "nearest", "grad_weight": 1.0},
        "nofilm": {"film": False, "residual": True, "up": "nearest", "grad_weight": 1.0},
        "nores": {"film": True, "residual": False, "up": "nearest", "grad_weight": 1.0},
        "nonn": {"film": True, "residual": True, "up": "transpose", "grad_weight": 1.0},
        "nograd": {"film": True, "residual": True, "up": "nearest", "grad_weight": 0.0},
        "nofilm_nores": {"film": False, "residual": False, "up": "nearest", "grad_weight": 1.0},
    },
    "transpose": {"main": {"kernel_size": 4, "stride": 2, "padding": 1}, "shortcut": {"kernel_size": 2, "stride": 2}},
    "hard_checks": {"max_floor_frac": 0.05, "min_au": 10},
    "metrics": {"n_per_class": 1000, "gen_seed_base": 7000, "swap_n": 1000, "swap_seed_base": 7500,
                "cb_indices": [32, 64], "lpips_n_per_class": 200,
                "tstr": {"model": "LogisticRegression(C=1, L2, lbfgs, max_iter=2000) + StandardScaler",
                         "features": "moyenne et écart-type sur le temps par bande (256)", "level": "speaker"}},
    "primary": {"nofilm": {"metric": "swap_r", "direction": ">0"},
                "nores": {"metric": "val_nelbo", "direction": "<0"},
                "nonn": {"metric": "cb_ratio", "direction": "<0"},
                "nograd": {"metric": "sharp_ratio", "direction": ">0"}},
    "decision": {"ci": 0.95, "min_folds_same_sign": 4, "min_folds_evaluable": 4,
                 "rule": "soutenu si IC95 de (Full - bras) entièrement du côté prévu ET différence ponctuelle du "
                         "côté prévu dans >= 4 plis sur 5 ; sinon non soutenu ; non évaluable si < 4 plis mesurés"},
    "bootstrap": {"B": 2000, "seed": 4245, "units": "locuteurs de validation (cluster) + échantillons générés "
                                                     "(indices communs aux bras)"},
    "folds": {"source": "folds.json de l'aval v3 CV", "expected_hash": EXPECTED_FOLDS_HASH},
}

SECONDARY = ("val_nelbo", "val_mse", "val_ssim", "sharp_ratio", "cb_ratio", "contrast_r", "contrast_rho",
             "swap_r", "swap_rho", "tstr_auc", "lpips_cross")
LOWER_BETTER = {"val_nelbo", "val_mse", "cb_ratio", "lpips_cross"}


class AblError(RuntimeError):
    """Arrêt de l'ablation (gel, hash, rôle, fichier antérieur modifié)."""


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_json(obj) -> str:
    return hashlib.sha256(canonical(obj).encode("utf-8")).hexdigest()


def abl_params_hash(params: dict = None) -> str:
    return sha256_json(params if params is not None else ABL_PARAMS)


def code_sha(pkg_dir: Path = PKG_DIR) -> str:
    """Empreinte du code de l'ablation (fichiers .py hors tests, fins de ligne normalisées)."""
    h = hashlib.sha256()
    for p in sorted(x for x in pkg_dir.rglob("*.py") if "tests" not in x.parts and "__pycache__" not in x.parts):
        h.update(p.relative_to(pkg_dir).as_posix().encode() + b"\0")
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def write_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def out(out_root=None) -> Path:
    return Path(out_root or OUT_ROOT)


def freeze_content(gate: dict, folds_hash: str, smoke: bool = False) -> dict:
    return {"abl_params_hash": abl_params_hash(), "code_sha256": code_sha(), "folds_hash": folds_hash,
            "preprocess_full_hash": gate.get("preprocess_full_hash"), "frozen_hash": gate.get("frozen_hash"),
            "amendments": gate.get("amendments"), "cbvae_core_sha256": gate.get("cbvae_core_sha256"),
            "arms": list(ARMS), "optional_arms": list(OPTIONAL_ARMS), "params": ABL_PARAMS, "smoke": bool(smoke)}


def write_freeze(gate: dict, folds_hash: str, out_root=None, smoke: bool = False) -> dict:
    """`freeze_ABL.json` : écrit une fois ; s'il existe, son contenu doit être identique (jamais réécrit)."""
    body = freeze_content(gate, folds_hash, smoke)
    doc = {**body, "sha256": sha256_json(body)}
    p = out(out_root) / "freeze_ABL.json"
    if p.exists():
        old = read_json(p)
        if old.get("sha256") != doc["sha256"]:
            raise AblError(f"[ABL] {p} existe avec un autre contenu (paramètres ou code modifiés après le gel)")
        return old
    write_json(doc, p)
    return doc


def check_freeze(out_root=None) -> dict:
    """Refuse toute phase si le gel manque ou si les paramètres / le code ont changé depuis."""
    p = out(out_root) / "freeze_ABL.json"
    if not p.exists():
        raise AblError("[ABL] freeze_ABL.json absent : lancer A0 d'abord")
    d = read_json(p)
    body = {k: v for k, v in d.items() if k != "sha256"}
    if sha256_json(body) != d.get("sha256"):
        raise AblError("[ABL] freeze_ABL.json modifié")
    if d["abl_params_hash"] != abl_params_hash():
        raise AblError("[ABL] ABL_PARAMS modifié après le gel")
    if d["code_sha256"] != code_sha():
        raise AblError("[ABL] code de l'ablation modifié après le gel")
    return d
