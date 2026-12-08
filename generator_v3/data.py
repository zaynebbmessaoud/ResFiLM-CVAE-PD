"""
G1. Données du VAE v3 : fenêtres de `preprocess_v3` (entraînement uniquement), sans enregistrement bouclé,
validation par locuteurs prise DANS l'entraînement du split 42.

[GEN-8] ancien v2 : 240 recadrages + 4 copies SpecAugment par enregistrement (1 200 images), aucune validation,
tous les enregistrements (y compris complétés par des zéros). v3 : K_TRAIN = 5 fenêtres réelles par
enregistrement, sans les `looped = 1`, et 10 locuteurs de validation tirés parmi ceux de l'entraînement.
Le test n'est jamais chargé : on n'appelle `build_windows` qu'avec role = "train".
"""
from pathlib import Path
from typing import Optional

import numpy as np

from generator_v3.config import DEFAULTS, HashMismatch


def _pre():
    from preprocess_v3 import preprocess_v3 as pv
    return pv


def _assert_not_test(role: str) -> None:
    # [GEN-8] garde explicite : aucune fenêtre de test dans le code d'entraînement du VAE
    assert role != "test", "[GEN] le test ne doit jamais être chargé par le générateur"


def val_split(meta_kept, params: dict = DEFAULTS):
    """[GEN-8] GroupShuffleSplit(test_size=0.125, random_state=4242) sur les enregistrements conservés
    (ordre du manifeste), groupes = speaker_id. Renvoie (rec_train, rec_val) : listes de recording_id."""
    from sklearn.model_selection import GroupShuffleSplit
    v = params["data"]["val"]
    recs = meta_kept.drop_duplicates("recording_id")[["recording_id", "speaker_id", "label"]].reset_index(drop=True)
    gss = GroupShuffleSplit(n_splits=1, test_size=v["test_size"], random_state=v["random_state"])
    tr, va = next(gss.split(np.arange(len(recs)), recs["label"].to_numpy(), recs["speaker_id"].to_numpy()))
    return list(recs.recording_id.iloc[tr]), list(recs.recording_id.iloc[va])


def val_windows(recording_ids, K: int, pre_out=None, pre_config=None):
    """Fenêtres de validation : K départs régulièrement espacés (mode test de preprocess_v3, déterministe),
    calculées uniquement pour les enregistrements d'entraînement donnés."""
    import pandas as pd
    pv = _pre()
    pre_out = Path(pre_out or pv.DEFAULT_OUT_DIR)
    cfg = pv.load_config(Path(pre_config or pv.CONFIG_PATH), require_frozen=True)
    df = pv.load_manifest(pre_out).set_index("recording_id")
    W = cfg["params"]["window"]["W"]
    X, meta = [], []
    for rid in recording_ids:
        r = df.loc[rid]
        mel = np.load(pv.mel_path(pre_out, r.class_dir, rid))
        _, lo, hi = pv.window_bounds(mel.shape[1], cfg)
        starts = pv.window_starts(lo, hi, K, "test", None)
        for s in starts:
            X.append(pv.scale_db(mel[:, s:s + W], cfg["db_range"]))
            meta.append({"recording_id": rid, "speaker_id": r.speaker_id, "label": int(r.label),
                         "start_frame": int(s), "looped": int(r.looped), "n_distinct": len(np.unique(starts))})
    return np.stack(X).astype(np.float32), pd.DataFrame(meta)


def load_vae_data(split_seed: int, purpose: str = "ablation", role: str = "train", pre_out=None, pre_config=None,
                  params: dict = DEFAULTS, expected_pre_hash: Optional[str] = None) -> dict:
    """Fenêtres d'entraînement (et de validation pour purpose='ablation') du VAE, à plat (N, 16384).
    Contrôle du `full_hash` de preprocess_v3 (et comparaison à `expected_pre_hash` si donné)."""
    _assert_not_test(role)
    pv = _pre()
    pre_out = Path(pre_out or pv.DEFAULT_OUT_DIR)
    pre_config = Path(pre_config or pv.CONFIG_PATH)
    cfg = pv.load_config(pre_config, require_frozen=True)
    pv.check_manifest_hash(pv.load_manifest(pre_out), cfg, require_full=True)
    if expected_pre_hash is not None and cfg["full_hash"] != expected_pre_hash:
        raise HashMismatch("[GEN] full_hash de preprocess_v3 différent de celui de la configuration")

    X, meta = pv.build_windows(split_seed, role, out_dir=pre_out, config_path=pre_config)
    keep = (meta["looped"] == 0).to_numpy() if params["data"]["exclude_looped"] else np.ones(len(meta), bool)
    X, meta = X[keep], meta[keep].reset_index(drop=True)
    out = {"pre_full_hash": cfg["full_hash"], "split_seed": split_seed, "purpose": purpose}
    if purpose == "ablation":
        rec_tr, rec_va = val_split(meta, params)
        m_tr = meta["recording_id"].isin(rec_tr).to_numpy()
        Xv, mv = val_windows(rec_va, params["data"]["val"]["K_val"], pre_out, pre_config)
        out.update(X_train=X[m_tr].reshape(int(m_tr.sum()), -1), meta_train=meta[m_tr].reset_index(drop=True),
                   X_val=Xv.reshape(len(Xv), -1), meta_val=mv)
    elif purpose == "final":
        out.update(X_train=X.reshape(len(X), -1), meta_train=meta, X_val=None, meta_val=None)
    else:
        raise ValueError(purpose)
    out["y_train"] = out["meta_train"]["label"].to_numpy(np.int64)
    out["y_val"] = None if out["meta_val"] is None else out["meta_val"]["label"].to_numpy(np.int64)
    out["counts"] = {
        "train_windows": int(len(out["X_train"])),
        "train_recordings": int(out["meta_train"].recording_id.nunique()),
        "train_speakers": int(out["meta_train"].speaker_id.nunique()),
        "val_windows": 0 if out["X_val"] is None else int(len(out["X_val"])),
        "val_recordings": 0 if out["meta_val"] is None else int(out["meta_val"].recording_id.nunique()),
        "val_speakers": 0 if out["meta_val"] is None else int(out["meta_val"].speaker_id.nunique()),
        "kept_recordings": int(meta.recording_id.nunique()), "kept_speakers": int(meta.speaker_id.nunique()),
        "excluded_looped_recordings": int((~keep).sum() // max(1, pv.load_config(pre_config)["params"]["window"]["K_TRAIN"])),
    }
    return out
