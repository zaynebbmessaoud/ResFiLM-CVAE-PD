"""
Prétraitement v3 : WAV -> spectrogrammes mel (voyelle /a/, PC-GITA).

Module autonome : ne modifie rien de l'existant. Sorties dans `spectrogram_v3/`.
Commandes : init-config, extract, calibrate-range, build-windows, audit (voir PREPROCESS_V3.md).

Repérage : `# [V3-n] ancien v2 : <comportement>` pour ce qui remplace un comportement du v2,
`# [V3-NEW]` pour ce qui est neuf.
"""
import argparse
import sys
from pathlib import Path
from typing import Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from preprocess_v3.config import (CONFIG_PATH, DEFAULT_OUT_DIR, DEFAULT_WAV_DIR, HashMismatch, full_hash,
                                  load_config, new_config, spec_hash, write_config)


# ==============================================================================
# P1. SIGNAL
# ==============================================================================
def load_wav_mono(path):
    """[V3-4] ancien v2 : librosa.load(sr=16000) (rééchantillonnage implicite, float32).
    v3 : soundfile.read, flottant 64 bits, fréquence native, mono = moyenne des canaux."""
    import soundfile as sf
    x, sr = sf.read(str(path), dtype="float64", always_2d=True)
    return x.mean(axis=1), int(sr)


def resample_to(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """[V3-4] resample_poly avec rapport entier réduit par gcd (44 100 -> 16 000 : 160/441)."""
    from math import gcd
    from scipy.signal import resample_poly
    if sr_in == sr_out:
        return x.copy()
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g)


def highpass(x: np.ndarray, sr: int, order: int, cutoff_hz: float) -> np.ndarray:
    """[V3-4] Butterworth passe-haut, sosfiltfilt (phase nulle)."""
    from scipy.signal import butter, sosfiltfilt
    sos = butter(order, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, x)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


def preprocess_signal(x: np.ndarray, sr: int, cfg: dict) -> np.ndarray:
    """Composante continue -> rééchantillonnage 16 kHz -> passe-haut 50 Hz -> niveau RMS (−26 dBFS).
    [V3-3] ancien v2 : aucune normalisation de niveau du signal ; le dB était relatif au maximum
    de chaque fichier (ref=np.max). v3 : gain unique par fichier fixé par le RMS de tout le signal, sans écrêtage."""
    p = cfg["params"]
    x = np.asarray(x, dtype=np.float64)
    if p["remove_dc"]:
        x = x - x.mean()                                   # [V3-4]
    x = resample_to(x, sr, p["target_sr"])                 # [V3-4]
    hp = p["highpass"]
    x = highpass(x, p["target_sr"], hp["order"], hp["cutoff_hz"])   # [V3-4]
    r = rms(x)
    if r <= 0:
        raise ValueError("[V3] signal nul : normalisation RMS impossible")
    gain = 10.0 ** (p["level"]["target_dbfs"] / 20.0) / r  # [V3-3] pas d'écrêtage (peut dépasser 1)
    return x * gain


def loop_with_crossfade(x: np.ndarray, min_len: int, fade_samples: int) -> np.ndarray:
    """[V3-6] ancien v2 : spectrogramme complété par des zéros (np.pad) jusqu'à 128 trames.
    v3 : le SIGNAL est prolongé par répétition de lui-même, avec un fondu enchaîné à puissance égale
    (cos/sin) de `fade_samples` à chaque jonction, puis tronqué à `min_len` échantillons."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) >= min_len:
        return x.copy()
    f = int(min(fade_samples, len(x) // 2))
    t = (np.arange(f) + 0.5) / f
    fade_out, fade_in = np.cos(0.5 * np.pi * t), np.sin(0.5 * np.pi * t)
    out = x.copy()
    while len(out) < min_len:
        joint = out[len(out) - f:] * fade_out + x[:f] * fade_in
        out = np.concatenate([out[:len(out) - f], joint, x[f:]])
    return out[:min_len]


def min_samples_for_window(cfg: dict) -> int:
    """Plus petite longueur L telle que n_frames = 1 + L // hop >= W."""
    p = cfg["params"]
    return (p["window"]["W"] - 1) * p["stft"]["hop_length"]


# ==============================================================================
# P2. MEL COMPLET (dB brut)
# ==============================================================================
def mel_filterbank(cfg: dict) -> np.ndarray:
    import librosa
    p = cfg["params"]
    m, s = p["mel"], p["stft"]
    return librosa.filters.mel(sr=p["target_sr"], n_fft=s["n_fft"], n_mels=m["n_mels"], fmin=m["fmin"],
                               fmax=m["fmax"], norm=m["norm"], htk=m["htk"])


def check_mel_filters(cfg: dict) -> dict:
    """[V3-NEW] Détecte les filtres mel vides (lignes nulles). Ne change jamais n_mels (gelé avec l'architecture)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # librosa prévient lui-même des filtres vides : on les compte ici
        fb = mel_filterbank(cfg)
    empty = [int(i) for i in np.where(~np.any(fb > 0, axis=1))[0]]
    return {"n_mels": int(fb.shape[0]), "n_fft_bins": int(fb.shape[1]), "n_empty": len(empty), "empty_indices": empty,
            "options_if_empty": [] if not empty else
            ["fmin > 0 (moins de bandes sous la résolution FFT)", "n_fft plus grand (bins plus fins)"]}


def mel_db_full(x16: np.ndarray, cfg: dict) -> np.ndarray:
    """(n_mels, n_frames) float32 en dB BRUT (non normalisé), n_frames = 1 + L // hop.
    [V3-2] ancien v2 : hop_length = 256. [V3-8] ancien v2 : fenêtre, centrage, fmax, norme implicites.
    [V3-3] ancien v2 : power_to_db(ref=np.max) avec top_db = 80 relatif au maximum du fichier.
    v3 : 10·log10(max(S, amin) / ref) avec ref fixe = 1, aucun écrêtage relatif."""
    import librosa
    p = cfg["params"]
    s, m, d = p["stft"], p["mel"], p["db"]
    S = librosa.feature.melspectrogram(y=np.asarray(x16, dtype=np.float64), sr=p["target_sr"], n_fft=s["n_fft"],
                                       hop_length=s["hop_length"], window=s["window"], center=s["center"],
                                       pad_mode=s["pad_mode"], power=m["power"], n_mels=m["n_mels"], fmin=m["fmin"],
                                       fmax=m["fmax"], norm=m["norm"], htk=m["htk"])
    assert d["top_db"] is None
    db = 10.0 * np.log10(np.maximum(S, d["amin"]) / d["ref"])
    assert db.shape[1] == 1 + len(x16) // s["hop_length"]
    return db.astype(np.float32)


# ==============================================================================
# P3. EXTRACTION ET MANIFESTE
# ==============================================================================
MANIFEST_COLUMNS = ["recording_id", "speaker_id", "label", "class_dir", "sr_in", "dur_s", "n_samples_16k", "n_frames",
                    "short", "looped", "margin_frames", "lo", "hi", "n_valid_starts", "peak_in", "rms_in", "rms_in_dbfs",
                    "clipped", "frac_low_energy", "sha256_wav", "config_hash",
                    # [V3-NEW] colonnes ajoutées au cahier des charges (voir DEVIATIONS.md, Prétraitement v3)
                    "n_frames_stored", "full_config_hash"]


def speaker_id_of(stem: str) -> str:
    return stem.lower()[:-2]          # identique au v2 (extract_speaker_id)


def list_recordings(wav_dir, cfg: dict) -> list:
    """Ordre du v2 : classe A_control puis A_path, noms triés."""
    wav_dir = Path(wav_dir)
    out = []
    for cls, label in cfg["params"]["classes"].items():
        d = wav_dir / cls
        if not d.is_dir():
            raise FileNotFoundError(f"[V3] dossier de classe absent : {d} (si le zip contient `A/`, l'extraire dans {d})")
        for f in sorted(p for p in d.iterdir() if p.suffix.lower() == ".wav"):
            out.append({"path": f, "recording_id": f.stem, "speaker_id": speaker_id_of(f.stem), "label": int(label),
                        "class_dir": cls})
    return out


def window_bounds(n_frames: int, cfg: dict) -> tuple:
    """[V3-7] ancien v2 : recadrage n'importe où (bords compris), ou centré en test.
    v3 : marge m = min(12, (n_frames − W) // 2) trames au début et à la fin, m = 0 si n_frames ≤ W ;
    départs admissibles [lo, hi] avec hi + W ≤ n_frames − m."""
    w = cfg["params"]["window"]
    W = w["W"]
    if n_frames < W:
        raise ValueError(f"[V3] n_frames = {n_frames} < W : le signal devait être bouclé")
    m = min(w["margin_max_frames"], (n_frames - W) // 2)
    lo, hi = m, n_frames - m - W
    return m, lo, hi


def frac_low_energy(x16: np.ndarray, cfg: dict) -> float:
    """[V3-NEW] Part des trames dont le RMS est > 25 dB sous la médiane du fichier (informatif, ne filtre rien)."""
    import librosa
    s = cfg["params"]["stft"]
    r = librosa.feature.rms(y=x16, frame_length=s["n_fft"], hop_length=s["hop_length"], center=s["center"],
                            pad_mode=s["pad_mode"])[0]
    db = 20 * np.log10(np.maximum(r, 1e-10))
    return float(np.mean(db < np.median(db) - cfg["params"]["manifest"]["low_energy_db_below_median"]))


def signal_and_mel(x_raw: np.ndarray, sr: int, cfg: dict) -> dict:
    """Signal brut -> signal 16 kHz normalisé -> (bouclage si court) -> mel dB brut, avec les champs du manifeste."""
    p = cfg["params"]
    hop, W = p["stft"]["hop_length"], p["window"]["W"]
    x16 = preprocess_signal(x_raw, sr, cfg)
    n16 = len(x16)
    n_frames = 1 + n16 // hop
    short = int(n_frames < W)
    fle = frac_low_energy(x16, cfg)
    if short:   # [V3-6] bouclage APRÈS la normalisation RMS (calculée sur le signal d'origine)
        x16 = loop_with_crossfade(x16, min_samples_for_window(cfg), int(round(p["short"]["crossfade_ms"] * 1e-3 * p["target_sr"])))
    mel = mel_db_full(x16, cfg)
    m, lo, hi = window_bounds(mel.shape[1], cfg)
    peak = float(np.max(np.abs(x_raw)))
    r = rms(x_raw)
    return {"mel": mel, "sr_in": int(sr), "dur_s": len(x_raw) / sr, "n_samples_16k": int(n16), "n_frames": int(n_frames),
            "n_frames_stored": int(mel.shape[1]), "short": short, "looped": short, "margin_frames": int(m), "lo": int(lo),
            "hi": int(hi), "n_valid_starts": int(hi - lo + 1), "peak_in": peak, "rms_in": r,
            "rms_in_dbfs": float(20 * np.log10(max(r, 1e-12))), "clipped": int(peak >= p["manifest"]["clipped_peak"]),
            "frac_low_energy": fle}


def sha256_file(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def mel_path(out_dir, class_dir: str, recording_id: str) -> Path:
    return Path(out_dir) / "mel_db" / class_dir / f"{recording_id}.npy"


def check_speakers(df) -> list:
    """[V3-NEW] Attendus du §1 : 100 locuteurs, 3 enregistrements chacun, aucun identifiant commun aux deux classes."""
    issues = []
    n_spk = df["speaker_id"].nunique()
    if n_spk != 100:
        issues.append(f"{n_spk} locuteurs (attendu 100)")
    counts = df.groupby("speaker_id").size()
    if not (counts == 3).all():
        issues.append(f"locuteurs sans 3 enregistrements : {counts[counts != 3].to_dict()}")
    both = df.groupby("speaker_id")["label"].nunique()
    if (both > 1).any():
        issues.append(f"locuteurs présents dans les deux classes : {sorted(both[both > 1].index)}")
    return issues


def extract(wav_dir, out_dir, cfg: dict):
    import pandas as pd
    out_dir = Path(out_dir)
    rows = []
    for r in list_recordings(wav_dir, cfg):
        x, sr = load_wav_mono(r["path"])
        rec = signal_and_mel(x, sr, cfg)
        mp = mel_path(out_dir, r["class_dir"], r["recording_id"])
        mp.parent.mkdir(parents=True, exist_ok=True)
        np.save(mp, rec.pop("mel"))
        rows.append({"recording_id": r["recording_id"], "speaker_id": r["speaker_id"], "label": r["label"],
                     "class_dir": r["class_dir"], **rec, "sha256_wav": sha256_file(r["path"]),
                     "config_hash": cfg["spec_hash"], "full_config_hash": ""})
    df = pd.DataFrame(rows)[MANIFEST_COLUMNS]
    df.to_csv(out_dir / "manifest_v3.csv", index=False)
    return df


def load_manifest(out_dir):
    import pandas as pd
    return pd.read_csv(Path(out_dir) / "manifest_v3.csv", keep_default_na=False,
                       dtype={"recording_id": str, "speaker_id": str, "full_config_hash": str})


def check_manifest_hash(df, cfg: dict, require_full: bool = True) -> None:
    """[V3-NEW] Porte de hachage : la config chargée doit être celle qui a produit (et gelé) le manifeste."""
    if set(df["config_hash"]) != {cfg["spec_hash"]}:
        raise HashMismatch("[V3] spec_hash de la config différent de celui du manifeste : relancer `extract`")
    if require_full:
        fh = full_hash(cfg["params"], cfg.get("db_range"))
        if fh is None or not cfg.get("frozen"):
            raise HashMismatch("[V3] plage dB non gelée : lancer `calibrate-range`")
        if set(df["full_config_hash"]) != {fh}:
            raise HashMismatch("[V3] hash complet de la config différent de celui du manifeste")


# ==============================================================================
# P4/P5. SPLITS ET PLAGE dB
# ==============================================================================
def get_split(df, seed: int, test_size: float = 0.2) -> tuple:
    """Reproduit exactement le découpage du v2 (get_dataloaders) : GroupShuffleSplit sur les enregistrements dans
    l'ordre A_control puis A_path, noms triés, groupes = speaker_id. Renvoie (train_idx, test_idx) en positions."""
    from sklearn.model_selection import GroupShuffleSplit
    y, groups = df["label"].to_numpy(), df["speaker_id"].to_numpy()
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr, te = next(gss.split(np.arange(len(df)), y, groups))
    leak = set(groups[tr]) & set(groups[te])
    if leak:
        raise RuntimeError(f"[V3] locuteurs communs train/test (split {seed}) : {sorted(leak)}")
    return tr, te


DB_REPRO_TOL_DB = 0.05   # [V3-NEW] écart toléré entre la plage gelée et son recalcul sur une autre machine


def calibrate_range(df, out_dir, cfg: dict) -> dict:
    """[V3-3] ancien v2 : (dB + 80) / 80 avec dB relatif au maximum de chaque fichier.
    v3 : plage dB unique, sans étiquettes, sur les enregistrements d'ENTRAÎNEMENT du split de calibration (42)
    seulement ; DB_MIN / DB_MAX = percentiles 0,1 et 99,9 de toutes les valeurs (bandes × trames)."""
    r = cfg["params"]["db_range"]
    tr, _ = get_split(df, r["calibration_split"], cfg["params"]["split"]["test_size"])
    vals = np.concatenate([np.load(mel_path(out_dir, df.class_dir.iat[i], df.recording_id.iat[i])).ravel() for i in tr])
    qs = [0.1, 1.0, 50.0, 99.0, 99.9]
    pc = {str(q): float(v) for q, v in zip(qs, np.percentile(vals.astype(np.float64), qs))}
    lo_q, hi_q = r["percentiles"]
    return {"DB_MIN": pc[str(lo_q)], "DB_MAX": pc[str(hi_q)], "percentiles": pc,
            "calibration_split": r["calibration_split"], "n_recordings": int(len(tr)), "n_values": int(vals.size),
            "recordings_sha256": __import__("hashlib").sha256(",".join(sorted(df.recording_id.iloc[tr])).encode()).hexdigest()}


def make_splits(df, cfg: dict) -> dict:
    """[V3-NEW] splits_v3.json : listes d'enregistrements par seed. 42 = calibration ; 0 à 3 = confirmation
    (aucune évaluation ici)."""
    sp = cfg["params"]["split"]
    res = {"full_config_hash": cfg["full_hash"], "method": sp["method"], "order": sp["order"],
           "roles": {"42": "calibration", **{str(s): "confirmation" for s in sp["seeds"] if s != 42}}, "splits": {}}
    for s in sp["seeds"]:
        tr, te = get_split(df, s, sp["test_size"])
        res["splits"][str(s)] = {
            "train": df.recording_id.iloc[tr].tolist(), "test": df.recording_id.iloc[te].tolist(),
            "n_train": int(len(tr)), "n_test": int(len(te)),
            "n_train_per_class": {str(c): int((df.label.iloc[tr] == c).sum()) for c in (0, 1)},
            "n_test_per_class": {str(c): int((df.label.iloc[te] == c).sum()) for c in (0, 1)},
            "n_test_speakers": int(df.speaker_id.iloc[te].nunique()), "speaker_overlap": 0}
    return res


# ==============================================================================
# P6. FENÊTRES
# ==============================================================================
def recording_rng(seed: int, recording_id: str) -> np.random.Generator:
    """[V3-NEW] Graine par enregistrement : indépendante de l'ordre de parcours."""
    import zlib
    return np.random.default_rng([int(seed), zlib.crc32(recording_id.encode())])


def window_starts(lo: int, hi: int, K: int, role: str, rng: Optional[np.random.Generator]) -> np.ndarray:
    """[V3-5] ancien v2 : 1 recadrage de base + 4 copies SpecAugment en entraînement, 1 recadrage centré en test.
    v3 : K fenêtres réelles par enregistrement (même K pour tous), sans SpecAugment ;
    entraînement : décalages aléatoires dans [lo, hi] ; test : K départs régulièrement espacés."""
    if role == "train":
        return rng.integers(lo, hi + 1, size=K)
    if role == "test":
        return np.round(np.linspace(lo, hi, K)).astype(int)
    raise ValueError(f"[V3] role inconnu : {role}")


def scale_db(db: np.ndarray, db_range: dict) -> np.ndarray:
    """[V3-3] ancien v2 : (dB + 80) / 80 (dB relatif au max du fichier). v3 : plage gelée sur le split 42."""
    lo, hi = db_range["DB_MIN"], db_range["DB_MAX"]
    return np.clip((db - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def build_windows(split_seed: int, role: str, K: Optional[int] = None, window_seed: Optional[int] = None,
                  out_dir=DEFAULT_OUT_DIR, config_path=CONFIG_PATH, scaled: bool = True):
    """X (N, 128, 128) float32 dans [0, 1] et métadonnées (DataFrame : recording_id, speaker_id, label,
    start_frame, looped, n_distinct). Chaque enregistrement du rôle fournit exactement K fenêtres.
    [V3-1] ancien v2 : crop_or_pad_time (zéros) ; ici aucune colonne de remplissage, aucun redimensionnement
    temporel. `scaled=False` rend les dB bruts (audit)."""
    import pandas as pd
    cfg = load_config(Path(config_path), require_frozen=True)
    df = load_manifest(out_dir)
    check_manifest_hash(df, cfg, require_full=True)
    w = cfg["params"]["window"]
    W = w["W"]
    K = int(w["K_TRAIN"] if role == "train" else w["K_TEST"]) if K is None else int(K)
    window_seed = split_seed if window_seed is None else window_seed
    tr, te = get_split(df, split_seed, cfg["params"]["split"]["test_size"])
    idx = {"train": tr, "test": te, "all": np.arange(len(df))}[role]
    start_role = "test" if role == "all" else role
    X, meta = [], []
    for i in idx:
        r = df.iloc[i]
        mel = np.load(mel_path(out_dir, r.class_dir, r.recording_id))
        m, lo, hi = window_bounds(mel.shape[1], cfg)
        assert (lo, hi) == (r.lo, r.hi)
        rng = recording_rng(window_seed, r.recording_id) if start_role == "train" else None
        starts = window_starts(lo, hi, K, start_role, rng)
        nd = len(np.unique(starts))
        for s in starts:
            win = mel[:, s:s + W]
            assert win.shape == (mel.shape[0], W)
            X.append(scale_db(win, cfg["db_range"]) if scaled else win.astype(np.float32))
            meta.append({"recording_id": r.recording_id, "speaker_id": r.speaker_id, "label": int(r.label),
                         "start_frame": int(s), "looped": int(r.looped), "n_distinct": int(nd)})
    return np.stack(X).astype(np.float32), pd.DataFrame(meta)


def make_train_test_tensors(split_seed: int, out_dir=DEFAULT_OUT_DIR, config_path=CONFIG_PATH,
                            window_seed: Optional[int] = None, as_torch: bool = True):
    """(train_data, test_data) au même format que `get_dataloaders` du v2 :
    np.column_stack([X.reshape(N, -1), y]) en float32 (tenseur torch par défaut, comme le v2).
    Entraînement : K_TRAIN fenêtres par enregistrement ; test : K_TEST fenêtres.
    [V3-5] Les « réels propres » du v3 sont TOUTES les fenêtres d'entraînement : il n'y a plus de copies
    SpecAugment, donc plus de distinction « copie de base / copies augmentées »."""
    out = []
    for role in ("train", "test"):
        X, meta = build_windows(split_seed, role, window_seed=window_seed, out_dir=out_dir, config_path=config_path)
        arr = np.column_stack([X.reshape(len(X), -1), meta["label"].to_numpy()]).astype(np.float32)
        if as_torch:
            import torch
            arr = torch.tensor(arr, dtype=torch.float32)
        out.append(arr)
    return tuple(out)


# ==============================================================================
# P7. AUDIT (aucun classifieur)
# ==============================================================================
# [V3-NEW] Valeurs de référence du §1 du cahier des charges (contrôle du code, jamais ajustées).
EXPECTED = {
    "auc": {"voiced_width_v2": 0.643, "dur_s": 0.615, "peak_in": 0.626, "rms_in": 0.616},
    "auc_ci": {"voiced_width_v2": (0.537, 0.746), "dur_s": (0.502, 0.725)},
    "p": {"peak_in": 0.030, "rms_in": 0.047},
    "auc_tol": 0.01,
    "padded_v2": {0: 84, 1: 49}, "short_v3": {0: 14, 1: 10},
    "speakers_with_short": 21, "two_disjoint": {0: 62, 1: 93},
}


def legacy_v2_mels(wav_dir, out_dir) -> Path:
    """Spectrogrammes v2 par la copie littérale `legacy_v2.convert_wavs_to_mels` (mis en cache)."""
    from preprocess_v3 import legacy_v2
    npy = Path(out_dir) / "legacy_v2_npy"
    n = sum(1 for _ in npy.glob("*/*.npy")) if npy.exists() else 0
    n_wav = sum(1 for _ in Path(wav_dir).glob("*/*.wav"))
    if n != n_wav:
        legacy_v2.WAV_DIR, legacy_v2.NPY_DIR = str(wav_dir), str(npy)
        legacy_v2.convert_wavs_to_mels()
    return npy


def legacy_features(df, npy_dir) -> "pd.DataFrame":
    """Largeur v2 (trames) et largeur voisée telle que le modèle v2 la voyait : colonnes non entièrement nulles
    après load_single_mel_npy + crop_or_pad_time(train=False) (copie littérale)."""
    import pandas as pd
    from preprocess_v3 import legacy_v2
    rows = []
    for r in df.itertuples():
        f = Path(npy_dir) / r.class_dir / f"{r.recording_id}.npy"
        mel = legacy_v2.load_single_mel_npy(str(f))
        img = legacy_v2.crop_or_pad_time(mel, 128, None, train=False)
        rows.append({"recording_id": r.recording_id, "n_frames_v2": int(mel.shape[1]),
                     "padded_v2": int(mel.shape[1] < 128), "voiced_width_v2": int(np.any(img != 0, axis=0).sum())})
    return pd.DataFrame(rows)


def speaker_auc(df, col: str, B: int = 2000, seed: int = 0) -> dict:
    """AUC par locuteur (PD > HC) sur la moyenne des enregistrements, IC95 bootstrap sur les locuteurs (percentiles),
    p de Mann-Whitney bilatéral."""
    from scipy.stats import mannwhitneyu
    from sklearn.metrics import roc_auc_score
    s = df.groupby("speaker_id").agg(v=(col, "mean"), y=("label", "first"))
    v, y = s.v.to_numpy(float), s.y.to_numpy(int)
    auc = float(roc_auc_score(y, v))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(B):
        i = rng.integers(0, len(v), len(v))
        if 0 < y[i].sum() < len(i):
            boots.append(roc_auc_score(y[i], v[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = float(mannwhitneyu(v[y == 1], v[y == 0], alternative="two-sided").pvalue)
    return {"auc": auc, "ci95": (float(lo), float(hi)), "p": p, "n_speakers": int(len(v)), "B": len(boots)}


def audit(wav_dir, out_dir, config_path=CONFIG_PATH, B: int = 2000, seed: int = 0) -> dict:
    out_dir = Path(out_dir)
    cfg = load_config(Path(config_path), require_frozen=True)
    df = load_manifest(out_dir)
    check_manifest_hash(df, cfg, require_full=True)
    df = df.merge(legacy_features(df, legacy_v2_mels(wav_dir, out_dir)), on="recording_id")
    W = cfg["params"]["window"]["W"]
    K = cfg["params"]["window"]["K_TEST"]
    # Niveau moyen en dB (dB bruts après normalisation RMS) de chaque fenêtre v3, départs déterministes (mode test)
    Xdb, meta = build_windows(42, "all", out_dir=out_dir, config_path=config_path, scaled=False)
    meta["mean_db"] = Xdb.reshape(len(Xdb), -1).mean(axis=1)
    meta["k"] = meta.groupby("recording_id").cumcount()
    for k in range(K):
        df = df.merge(meta[meta.k == k][["recording_id", "mean_db"]].rename(columns={"mean_db": f"v3_win{k + 1}_mean_db"}),
                      on="recording_id")
    df["v3_win_mean_db"] = df[[f"v3_win{k + 1}_mean_db" for k in range(K)]].mean(axis=1)
    feats = {"voiced_width_v2": "largeur voisée v2 (legacy_v2)", "dur_s": "durée", "looped": "drapeau looped",
             "peak_in": "crête brute", "rms_in": "RMS brut",
             **{f"v3_win{k + 1}_mean_db": f"fenêtre v3 n° {k + 1} : niveau moyen (dB)" for k in range(K)},
             "v3_win_mean_db": f"fenêtres v3 : niveau moyen des {K} (dB)"}
    aucs = {c: {"label": lab, **speaker_auc(df, c, B=B, seed=seed)} for c, lab in feats.items()}
    # Fenêtres de l'entraînement / test du split 42 telles que fournies au modèle : colonnes entièrement nulles
    zc = {}
    for role in ("train", "test"):
        X, _ = build_windows(42, role, out_dir=out_dir, config_path=config_path)
        zc[role] = {"n_windows": int(len(X)), "frac_zero_columns": float(np.mean(np.all(X == 0, axis=1)))}
    g = df.groupby("speaker_id").short.sum()
    res = {
        "full_config_hash": cfg["full_hash"], "B": B, "seed": seed, "auc": aucs, "zero_columns": zc,
        "padded_v2": {int(c): int(df[df.label == c].padded_v2.sum()) for c in (0, 1)},
        "short_v3": {int(c): int(df[df.label == c].short.sum()) for c in (0, 1)},
        "speakers_with_short": int((g > 0).sum()), "speakers_all_short": int((g == 3).sum()),
        "max_short_per_speaker": int(g.max()),
        "two_disjoint": {int(c): int(((df.hi - df.lo) >= W)[df.label == c].sum()) for c in (0, 1)},
        "dur_median": {int(c): float(df[df.label == c].dur_s.median()) for c in (0, 1)},
        "dur_min": {int(c): float(df[df.label == c].dur_s.min()) for c in (0, 1)},
        "dur_max": {int(c): float(df[df.label == c].dur_s.max()) for c in (0, 1)},
        "n_clipped": {int(c): int(df[df.label == c].clipped.sum()) for c in (0, 1)},
    }
    return res


def _cmp(exp, got, tol=None) -> str:
    if tol is None:
        return "oui" if exp == got else "**NON**"
    return "oui" if abs(exp - got) <= tol + 1e-12 else "**NON**"


def write_audit_report(res: dict, out_dir, cfg: dict) -> list:
    """audit_report_v3.md ; renvoie la liste des écarts aux attendus du §1."""
    E = EXPECTED
    gaps = []
    L = ["# Audit du prétraitement v3", "",
         f"Config gelée : `{cfg['full_hash']}`. Aucun classifieur n'est entraîné ici.", "",
         f"AUC par locuteur (PD > HC ; moyenne des enregistrements de chaque locuteur ; 100 locuteurs) ; IC95 bootstrap "
         f"sur les locuteurs (B = {res['B']}, graine {res['seed']}, percentiles) ; p : Mann-Whitney bilatéral sur les "
         "moyennes par locuteur. Fenêtres v3 : départs déterministes (mode test, K_TEST) sur les 300 enregistrements, "
         "dB bruts après normalisation RMS.", "",
         "| Variable | AUC obtenue | IC95 | p | AUC attendue | écart | dans ±0,01 |", "|---|---|---|---|---|---|---|"]
    for c, a in res["auc"].items():
        exp = E["auc"].get(c)
        ok = "" if exp is None else _cmp(exp, a["auc"], E["auc_tol"])
        if ok == "**NON**":
            gaps.append(f"AUC {c} : attendu {exp:.3f}, obtenu {a['auc']:.3f}")
        L.append(f"| {a['label']} | {a['auc']:.3f} | [{a['ci95'][0]:.3f} ; {a['ci95'][1]:.3f}] | {a['p']:.3f} | "
                 + ("—" if exp is None else f"{exp:.3f}") + " | " + ("—" if exp is None else f"{a['auc'] - exp:+.3f}")
                 + f" | {ok or '—'} |")
    L += ["", "Attendus du §1 pour les IC et les p (informatifs ; seule l'AUC a une tolérance) : "
          + "; ".join(f"{c} IC [{lo:.3f} ; {hi:.3f}]" for c, (lo, hi) in E["auc_ci"].items()) + " ; "
          + "; ".join(f"{c} p = {p:.3f}" for c, p in E["p"].items()) + ".", ""]
    L += ["## Comptes", "", "| Mesure | HC attendu | HC obtenu | PD attendu | PD obtenu | conforme |", "|---|---|---|---|---|---|"]
    for key, lab in (("padded_v2", "complétés par des zéros en v2 (n_frames < 128, saut 256)"),
                     ("short_v3", "courts en v3 (n_frames < 128, saut 128) = bouclés"),
                     ("two_disjoint", "≥ 2 fenêtres disjointes (marge comprise)")):
        ok = all(E[key][c] == res[key][c] for c in (0, 1))
        if not ok:
            gaps.append(f"{key} : attendu {E[key]}, obtenu {res[key]}")
        L.append(f"| {lab} | {E[key][0]} | {res[key][0]} | {E[key][1]} | {res[key][1]} | {'oui' if ok else '**NON**'} |")
    L += ["", f"- Locuteurs ayant au moins un enregistrement court en v3 : **{res['speakers_with_short']}** "
          f"(attendu ≈ {E['speakers_with_short']}) ; locuteurs dont les 3 enregistrements sont courts : "
          f"**{res['speakers_all_short']}** (attendu 0) ; maximum par locuteur : {res['max_short_per_speaker']}.",
          f"- Durées (s) : médiane HC {res['dur_median'][0]:.3f} / PD {res['dur_median'][1]:.3f} ; "
          f"min HC {res['dur_min'][0]:.3f} / PD {res['dur_min'][1]:.3f} ; max HC {res['dur_max'][0]:.3f} / PD {res['dur_max'][1]:.3f}.",
          f"- Enregistrements écrêtés (crête ≥ 0,99) : HC {res['n_clipped'][0]}, PD {res['n_clipped'][1]}.", ""]
    if res["speakers_all_short"] != 0:
        gaps.append(f"locuteurs à 3 enregistrements courts : {res['speakers_all_short']} (attendu 0)")
    notes = []
    if res["speakers_with_short"] != E["speakers_with_short"]:   # attendu donné comme approché (« ≈ ») : signalé, non bloquant
        notes.append(f"locuteurs avec ≥ 1 enregistrement court : {res['speakers_with_short']} "
                     f"(attendu ≈ {E['speakers_with_short']}, valeur approchée du §1 ; consigné dans DEVIATIONS.md)")
    L += ["## Colonnes entièrement nulles (fenêtres du split 42, échelle [0, 1])", "",
          "| Rôle | Fenêtres | Fraction de colonnes nulles |", "|---|---|---|"]
    for role, z in res["zero_columns"].items():
        L.append(f"| {role} | {z['n_windows']} | {z['frac_zero_columns']:.6f} |")
        if z["frac_zero_columns"] != 0:
            gaps.append(f"colonnes nulles ({role}) : {z['frac_zero_columns']}")
    L += ["", "## Écarts aux attendus du §1", ""] + ([f"- {g}" for g in gaps] or ["- aucun écart bloquant"])
    L += [f"- (non bloquant) {n}" for n in notes] + [""]
    (Path(out_dir) / "audit_report_v3.md").write_text("\n".join(L), encoding="utf-8")
    for n in notes:
        print(f"[V3] note : {n}")
    return gaps


# ==============================================================================
# CLI
# ==============================================================================
def cmd_init_config(a) -> int:
    """[V3-NEW] Écrit preprocess_v3_config.json (paramètres du §2, plage dB non calibrée)."""
    path = Path(a.config)
    if path.exists() and not a.force:
        print(f"[V3] {path} existe déjà (utiliser --force pour le réécrire)")
        return 1
    cfg = new_config()
    cfg["mel_filter_check"] = chk = check_mel_filters(cfg)     # hors des paramètres hachés (diagnostic)
    write_config(cfg, path)
    print(f"[V3] config écrite : {path}\n     spec_hash = {cfg['spec_hash']}")
    print(f"[V3] filtres mel vides : {chk['n_empty']} / {chk['n_mels']}" +
          (f" ; indices {chk['empty_indices']} (n_mels inchangé ; voir DEVIATIONS.md)" if chk["n_empty"] else ""))
    return 0


def cmd_extract(a) -> int:
    cfg = load_config(Path(a.config))
    if cfg.get("frozen"):
        print("[V3] config déjà gelée : lancer ensuite `calibrate-range`, qui vérifie la plage gelée et valide le manifeste")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = extract(a.wav_dir, out, cfg)
    print(f"[V3] {len(df)} enregistrements -> {out / 'manifest_v3.csv'}")
    for c in (0, 1):
        d = df[df.label == c]
        print(f"     classe {c} : {len(d)} fichiers, courts (n_frames < W) = {int(d.short.sum())}, "
              f"durée médiane = {d.dur_s.median():.3f} s, min/max = {d.dur_s.min():.3f} / {d.dur_s.max():.3f} s")
    issues = check_speakers(df)
    for i in issues:
        print(f"[V3] ÉCART aux attendus du §1 : {i}")
    return 1 if issues else 0


def cmd_calibrate_range(a) -> int:
    path = Path(a.config)
    cfg = load_config(path)
    out = Path(a.out)
    df = load_manifest(out)
    check_manifest_hash(df, cfg, require_full=False)
    if cfg.get("frozen") and not a.force:
        # [V3-NEW] Plage déjà gelée (autre machine, ex. Colab) : on la recalcule pour CONTRÔLE seulement. Si elle
        #   retombe sur la valeur gelée (mêmes enregistrements, écart ≤ DB_REPRO_TOL_DB), le manifeste reçoit le
        #   hash complet gelé ; la plage gelée n'est jamais remplacée.
        fz, new = cfg["db_range"], calibrate_range(df, out, cfg)
        dmin, dmax = new["DB_MIN"] - fz["DB_MIN"], new["DB_MAX"] - fz["DB_MAX"]
        print(f"[V3] plage gelée : DB_MIN = {fz['DB_MIN']:.4f}, DB_MAX = {fz['DB_MAX']:.4f} ; "
              f"recalcul ici : {new['DB_MIN']:.4f} / {new['DB_MAX']:.4f} (écarts {dmin:+.4f} / {dmax:+.4f} dB)")
        if new["recordings_sha256"] != fz["recordings_sha256"] or max(abs(dmin), abs(dmax)) > DB_REPRO_TOL_DB:
            print(f"[V3] ÉCART : enregistrements de calibration différents ou écart > {DB_REPRO_TOL_DB} dB ; "
                  "manifeste non validé (vérifier les WAV et les versions de librosa / scipy)")
            return 1
        df["full_config_hash"] = cfg["full_hash"]
        df.to_csv(out / "manifest_v3.csv", index=False)
        print(f"[V3] plage gelée conservée ; manifeste validé avec full_hash = {cfg['full_hash']}")
        return 0
    cfg["db_range"] = calibrate_range(df, out, cfg)
    cfg["full_hash"] = full_hash(cfg["params"], cfg["db_range"])
    cfg["frozen"] = True
    write_config(cfg, path)
    df["full_config_hash"] = cfg["full_hash"]
    df.to_csv(out / "manifest_v3.csv", index=False)
    d = cfg["db_range"]
    print(f"[V3] split {d['calibration_split']} (train, {d['n_recordings']} enregistrements, {d['n_values']} valeurs)")
    print("     percentiles dB : " + ", ".join(f"p{k} = {v:.3f}" for k, v in d["percentiles"].items()))
    print(f"     DB_MIN = {d['DB_MIN']:.4f}  DB_MAX = {d['DB_MAX']:.4f}\n     full_hash = {cfg['full_hash']} (gelé)")
    return 0


def _frozen_inputs(a):
    """Config gelée + manifeste du même hash complet, sinon HashMismatch."""
    cfg = load_config(Path(a.config), require_frozen=True)
    df = load_manifest(Path(a.out))
    check_manifest_hash(df, cfg, require_full=True)
    return cfg, df


def cmd_splits(a) -> int:
    import json
    cfg, df = _frozen_inputs(a)
    res = make_splits(df, cfg)
    (Path(a.out) / "splits_v3.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for s, d in res["splits"].items():
        print(f"[V3] split {s} ({res['roles'][s]}) : train {d['n_train']} {d['n_train_per_class']} | "
              f"test {d['n_test']} {d['n_test_per_class']}, {d['n_test_speakers']} locuteurs")
    return 0


def cmd_build_windows(a) -> int:
    out = Path(a.out)
    X, meta = build_windows(a.split_seed, a.role, K=a.K, window_seed=a.window_seed, out_dir=out, config_path=a.config)
    d = out / "windows"
    d.mkdir(parents=True, exist_ok=True)
    stem = d / f"split{a.split_seed}_{a.role}"
    np.savez_compressed(f"{stem}.npz", X=X, y=meta["label"].to_numpy(np.int64))
    meta.to_csv(f"{stem}_meta.csv", index=False)
    per = meta.groupby("recording_id").size()
    print(f"[V3] split {a.split_seed} {a.role} : X {X.shape}, {len(per)} enregistrements × {per.iloc[0]} fenêtres, "
          f"min/max = {X.min():.3f} / {X.max():.3f} -> {stem}.npz")
    return 0


def cmd_audit(a) -> int:
    import json
    cfg, _ = _frozen_inputs(a)
    res = audit(a.wav_dir, a.out, a.config, B=a.B, seed=a.seed)
    gaps = write_audit_report(res, a.out, cfg)
    (Path(a.out) / "audit_report_v3.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[V3] audit -> {Path(a.out) / 'audit_report_v3.md'}")
    for g in gaps:
        print(f"[V3] ÉCART aux attendus du §1 : {g}")
    return 1 if gaps else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Prétraitement v3 WAV -> mel (PC-GITA, voyelle /a/)")
    ap.add_argument("--config", default=str(CONFIG_PATH))
    ap.add_argument("--wav-dir", default=str(DEFAULT_WAV_DIR))
    ap.add_argument("--out", default=str(DEFAULT_OUT_DIR))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init-config"); p.add_argument("--force", action="store_true"); p.set_defaults(fn=cmd_init_config)
    sub.add_parser("extract").set_defaults(fn=cmd_extract)
    p = sub.add_parser("calibrate-range"); p.add_argument("--force", action="store_true"); p.set_defaults(fn=cmd_calibrate_range)
    sub.add_parser("splits").set_defaults(fn=cmd_splits)
    p = sub.add_parser("build-windows")
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--role", choices=["train", "test"], required=True)
    p.add_argument("--K", type=int, default=None, help="défaut : K_TRAIN / K_TEST de la config")
    p.add_argument("--window-seed", type=int, default=None, help="défaut : split-seed")
    p.set_defaults(fn=cmd_build_windows)
    p = sub.add_parser("audit")
    p.add_argument("--B", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_audit)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
