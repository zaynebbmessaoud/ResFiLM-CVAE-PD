"""
Configuration figée du prétraitement v3 et hachage SHA-256 du JSON canonique.

Deux hachages :
  - `spec_hash` : paramètres du §2 seuls (connus avant toute donnée) ; écrit dans le manifeste par `extract` ;
  - `full_hash` : paramètres + plage dB (`DB_MIN`, `DB_MAX`) gelée par `calibrate-range` ; écrit dans le
    manifeste par `calibrate-range`. Toute commande ultérieure le recalcule et refuse de s'exécuter s'il diffère.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Optional

PKG_DIR = Path(__file__).resolve().parent
REPO_DIR = PKG_DIR.parent
CONFIG_PATH = PKG_DIR / "preprocess_v3_config.json"
# Variables d'environnement pour Colab (dossiers sur Drive) ; sinon dossiers du dépôt.
DEFAULT_WAV_DIR = Path(os.environ.get("PREPROCESS_V3_WAV_DIR", REPO_DIR / "audio_wav"))
DEFAULT_OUT_DIR = Path(os.environ.get("PREPROCESS_V3_OUT_DIR", REPO_DIR / "spectrogram_v3"))

# [V3-8] Tous les paramètres sont explicites (le v2 s'appuyait sur les valeurs par défaut de librosa).
DEFAULT_PARAMS = {
    "version": "v3",
    "classes": {"A_control": 0, "A_path": 1},
    "speaker_id_rule": "stem.lower()[:-2]",
    # [V3-4] Chaîne signal explicite (v2 : librosa.load(sr=16000) implicite)
    "read": {"backend": "soundfile", "dtype": "float64", "mono": "mean_channels", "sr": "native"},
    "remove_dc": True,
    "target_sr": 16000,
    "resample": "scipy.signal.resample_poly(up/gcd, down/gcd)",
    "highpass": {"type": "butterworth", "order": 4, "cutoff_hz": 50.0, "filter": "sosfiltfilt", "applied_at_sr": 16000},
    # [V3-3] Niveau par RMS du fichier (v2 : ref=np.max)
    "level": {"method": "rms_whole_signal", "target_dbfs": -26.0, "clip": False},
    # [V3-2] Saut 128 (v2 : 256)
    "stft": {"n_fft": 1024, "hop_length": 128, "window": "hann", "center": True, "pad_mode": "constant"},
    "mel": {"n_mels": 128, "fmin": 0.0, "fmax": 8000.0, "power": 2.0, "norm": "slaney", "htk": False},
    # [V3-3] dB à référence fixe, sans écrêtage relatif
    "db": {"formula": "10*log10(max(S, amin)/ref)", "amin": 1e-10, "ref": 1.0, "top_db": None},
    "db_range": {"percentiles": [0.1, 99.9], "calibration_split": 42, "calibration_role": "train",
                 "scaling": "(dB-DB_MIN)/(DB_MAX-DB_MIN), clip [0,1]"},
    # [V3-1] Fenêtres réelles de W trames
    "window": {"W": 128, "margin_max_frames": 12, "K_TRAIN": 5, "K_TEST": 3,
               "train_starts": "rng.integers(lo, hi+1, size=K)",
               "test_starts": "round(linspace(lo, hi, K))"},
    # [V3-6] Enregistrement court : bouclage du signal avec fondu enchaîné (v2 : zéros)
    "short": {"method": "loop_signal_equal_power_crossfade", "crossfade_ms": 40.0},
    "seed_rule": "np.random.default_rng([seed, zlib.crc32(recording_id.encode())])",
    "split": {"method": "GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)",
              "test_size": 0.2, "groups": "speaker_id", "order": "A_control then A_path, sorted names",
              "seeds": [42, 0, 1, 2, 3]},
    "manifest": {"clipped_peak": 0.99, "low_energy_db_below_median": 25.0},
}


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_json(obj) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def spec_hash(params: dict) -> str:
    return sha256_json({"params": params})


def full_hash(params: dict, db_range: Optional[dict]) -> Optional[str]:
    if not db_range:
        return None
    return sha256_json({"params": params, "db_range": {"DB_MIN": db_range["DB_MIN"], "DB_MAX": db_range["DB_MAX"]}})


class HashMismatch(RuntimeError):
    """Configuration modifiée sans recalcul du hash, ou différente de celle du manifeste."""


def new_config(params: Optional[dict] = None) -> dict:
    params = copy.deepcopy(DEFAULT_PARAMS if params is None else params)
    return {"description": "Prétraitement v3 WAV -> mel (voyelle /a/, PC-GITA). Fichier gelé : ne pas éditer à la main.",
            "params": params, "spec_hash": spec_hash(params),
            "db_range": None, "full_hash": None, "frozen": False, "mel_filter_check": None}


def write_config(cfg: dict, path: Path = CONFIG_PATH) -> None:
    Path(path).write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_config(path: Path = CONFIG_PATH, require_frozen: bool = False) -> dict:
    """Charge la config et vérifie que les hashes stockés correspondent au contenu (sinon HashMismatch)."""
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if spec_hash(cfg["params"]) != cfg["spec_hash"]:
        raise HashMismatch(f"[V3] {path} : paramètres modifiés sans recalcul de spec_hash")
    if cfg.get("db_range") and full_hash(cfg["params"], cfg["db_range"]) != cfg.get("full_hash"):
        raise HashMismatch(f"[V3] {path} : paramètres ou plage dB modifiés sans recalcul de full_hash")
    if require_frozen and not cfg.get("frozen"):
        raise HashMismatch(f"[V3] {path} : plage dB non gelée ; lancer d'abord `calibrate-range`")
    return cfg
