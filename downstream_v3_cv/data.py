"""
Data sources of the component ablation: roles of each fold come from `folds.json`. The test speakers of a fold are
never read.
"""
from pathlib import Path

import numpy as np

from downstream_v3.data import FakeSource, RealSource, TestAccessError  # noqa: F401
from downstream_v3_cv.config import CV_PARAMS


class _FoldMixin:
    """Rôles d'un pli à partir de `folds.json` ; remplace `Source.__init__` (câblé sur get_split)."""

    def _init_fold(self, fold: int, folds: dict):
        from generator_v3.config import DEFAULTS as GDEF
        from generator_v3.data import val_split
        self.split = self.fold = int(fold)
        self._unlocked = False
        f = folds[str(fold)] if str(fold) in folds else folds[fold]
        df = self._recordings()
        self.rec_all = df
        test = set(f["test"])
        self.rec_train80 = df[~df.speaker_id.isin(test)].reset_index(drop=True)
        self.rec_test = df[df.speaker_id.isin(test)].reset_index(drop=True)
        self.test_speakers = sorted(test)
        kept = self._kept_for_vae(self.rec_train80)
        rec_tr, rec_va = val_split(kept, GDEF)
        self.val_recordings = list(rec_va)
        self.val_speakers = sorted(set(kept.set_index("recording_id").loc[rec_va].speaker_id))
        self.train80_speakers = sorted(set(self.rec_train80.speaker_id))
        self.train70_speakers = sorted(set(self.train80_speakers) - set(self.val_speakers))
        if self.val_speakers != sorted(f["val"]) or self.train70_speakers != sorted(f["train70"]):
            raise TestAccessError(f"[CV] pli {fold} : rôles recalculés ≠ folds.json")
        self._check_disjoint()

    def unlock_test(self, token) -> None:
        raise TestAccessError("the ablation never reads test speakers")


class RealCVSource(_FoldMixin, RealSource):
    """preprocess_v3 (manifeste, spectrogrammes) ; fenêtres d'entraînement tirées avec la graine de la CV."""

    def __init__(self, fold: int, folds: dict, pre_out=None, wav_dir=None):
        from preprocess_v3 import preprocess_v3 as pv
        from downstream_v3.config import WAV_DIR
        self.pv = pv
        self.pre_out = Path(pre_out or pv.DEFAULT_OUT_DIR)
        self.cfg = pv.load_config(pv.CONFIG_PATH, require_frozen=True)
        self.pre_hash = self.cfg["full_hash"]
        p = self.cfg["params"]
        self.hop, self.W, self.sr = p["stft"]["hop_length"], p["window"]["W"], p["target_sr"]
        self.wav_dir = Path(wav_dir or WAV_DIR)
        self._init_fold(fold, folds)

    def _train_windows(self, rec_ids):
        """K_TRAIN fenêtres aléatoires par enregistrement (même procédure que `preprocess_v3.build_windows`,
        rôle « train »), graine `recording_rng(window_seed, recording_id)` ; refuse tout locuteur de test."""
        import pandas as pd
        pv, cfg = self.pv, self.cfg
        t = self.rec_all.set_index("recording_id").loc[list(rec_ids)]
        self.assert_no_test(t.speaker_id, "_train_windows")
        W, K = cfg["params"]["window"]["W"], int(cfg["params"]["window"]["K_TRAIN"])
        X, meta = [], []
        for rid, r in t.iterrows():
            mel = np.load(pv.mel_path(self.pre_out, r.class_dir, rid))
            _, lo, hi = pv.window_bounds(mel.shape[1], cfg)
            assert (lo, hi) == (r.lo, r.hi)
            starts = pv.window_starts(lo, hi, K, "train", pv.recording_rng(CV_PARAMS["window_seed"], rid))
            nd = len(np.unique(starts))
            for s in starts:
                X.append(pv.scale_db(mel[:, s:s + W], cfg["db_range"]))
                meta.append({"recording_id": rid, "speaker_id": r.speaker_id, "label": int(r.label),
                             "start_frame": int(s), "looped": int(r.looped), "n_distinct": int(nd)})
        X = np.stack(X).astype(np.float32)
        return X.reshape(len(X), -1), pd.DataFrame(meta)

    def _vae_data(self):
        """Format de `generator_v3.data.load_vae_data(…, 'ablation')` : 70 locuteurs d'entraînement du pli
        (fenêtres d'entraînement, sans les bouclés) et 10 de validation (K_val fenêtres équidistantes)."""
        from generator_v3.config import DEFAULTS as GDEF
        from generator_v3.data import val_windows
        kept = self._kept_for_vae(self.rec_train80)
        r70 = kept[kept.speaker_id.isin(self.train70_speakers)]
        Xtr, mtr = self._train_windows(list(r70.recording_id))
        Xv, mv = val_windows(self.val_recordings, GDEF["data"]["val"]["K_val"], self.pre_out)
        n_loop = int((self.rec_train80.looped == 1).sum())
        return {"pre_full_hash": self.pre_hash, "split_seed": self.fold, "purpose": "ablation",
                "X_train": Xtr, "meta_train": mtr, "y_train": mtr.label.to_numpy(np.int64),
                "X_val": Xv.reshape(len(Xv), -1), "meta_val": mv, "y_val": mv.label.to_numpy(np.int64),
                "counts": {"train_windows": int(len(Xtr)), "train_recordings": int(mtr.recording_id.nunique()),
                           "train_speakers": int(mtr.speaker_id.nunique()), "val_windows": int(len(Xv)),
                           "val_recordings": int(mv.recording_id.nunique()), "val_speakers": int(mv.speaker_id.nunique()),
                           "kept_recordings": int(len(kept)), "kept_speakers": int(kept.speaker_id.nunique()),
                           "excluded_looped_recordings": n_loop}}


class FakeCVSource(_FoldMixin, FakeSource):
    """Jeu factice de l'essai de fumée (≈ 30 locuteurs × 3 enregistrements), mêmes rôles par plis."""

    def __init__(self, fold: int, folds: dict, n_per_class: int = 15, seed: int = 0):
        self.n_per_class, self.seed = n_per_class, seed
        self.hop, self.W, self.sr = 128, 128, 16000
        self._init_fold(fold, folds)

    def _train_windows(self, rec_ids):
        self.assert_no_test(self.rec_all.set_index("recording_id").loc[list(rec_ids)].speaker_id, "_train_windows")
        return FakeSource._train_windows(self, rec_ids)

    @classmethod
    def recordings(cls, n_per_class: int = 15, seed: int = 0):
        obj = cls.__new__(cls)
        obj.n_per_class, obj.seed = n_per_class, seed
        return FakeSource._recordings(obj)
