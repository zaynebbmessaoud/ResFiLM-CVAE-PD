"""
[AVAL-1] Unités, splits et données.

Par split s (0 à 3, et 42 pour la calibration) :
  - test : 20 locuteurs, `preprocess_v3.get_split` (le même découpage que generator_v3) ;
  - entraînement : les 80 autres ; parmi eux, 10 locuteurs de validation par
    `GroupShuffleSplit(test_size=0.125, random_state=4242)` (`generator_v3.data.val_split`, comme l'étape C) ;
  - 70 locuteurs d'entraînement « propres » : générateur v70, sélecteur, évaluateur, pool, classifieurs.

Les fenêtres de test ne sont lues que par `Source.test_windows`, qui refuse tant que la phase D8 n'a pas
déverrouillé la source (après écriture du gel). Toute autre lecture vérifie qu'aucun locuteur de test n'est
présent (garde par identifiants).

Deux sources ont la même interface : `RealSource` (preprocess_v3 + generator_v3) et `FakeSource` (jeu factice de
l'essai de fumée, sans GPU).
"""
from pathlib import Path
from typing import Optional

import zlib

import numpy as np
import pandas as pd


def _h(*parts) -> int:
    """Graine déterministe (indépendante de PYTHONHASHSEED)."""
    return zlib.crc32("|".join(map(str, parts)).encode())


class TestAccessError(RuntimeError):
    """Lecture du test avant D8, ou locuteur de test dans des données d'entraînement / validation."""


class Source:
    """Interface commune. Sous-classes : `_recordings()`, `_train_windows(rec_ids)`, `_eval_windows(rec_ids)`,
    `_waveform(rec_id)`, `pre_hash`."""
    smoke = False
    pre_hash = None

    def __init__(self, split: int):
        from generator_v3.config import DEFAULTS as GDEF
        from generator_v3.data import val_split
        from preprocess_v3.preprocess_v3 import get_split
        self.split = int(split)
        self._unlocked = False
        df = self._recordings()
        tr, te = get_split(df, self.split, 0.2)
        self.rec_all = df
        self.rec_train80 = df.iloc[tr].reset_index(drop=True)
        self.rec_test = df.iloc[te].reset_index(drop=True)
        self.test_speakers = sorted(set(self.rec_test.speaker_id))
        kept = self._kept_for_vae(self.rec_train80)
        rec_tr, rec_va = val_split(kept, GDEF)
        self.val_recordings = list(rec_va)
        self.val_speakers = sorted(set(kept.set_index("recording_id").loc[rec_va].speaker_id))
        self.train80_speakers = sorted(set(self.rec_train80.speaker_id))
        self.train70_speakers = sorted(set(self.train80_speakers) - set(self.val_speakers))
        self._check_disjoint()

    # ------------------------------------------------------------------ garde
    def _check_disjoint(self):
        a, b, c = set(self.train70_speakers), set(self.val_speakers), set(self.test_speakers)
        if a & b or a & c or b & c:
            raise TestAccessError(f"[AVAL] split {self.split} : locuteurs communs entre entraînement, validation, test")

    def assert_no_test(self, speakers, where: str) -> None:
        bad = set(map(str, np.asarray(speakers).tolist())) & set(self.test_speakers)
        if bad:
            raise TestAccessError(f"[AVAL] {where} : locuteurs de test {sorted(bad)[:5]} (split {self.split})")

    def assert_only(self, speakers, allowed, where: str) -> None:
        bad = set(map(str, np.asarray(speakers).tolist())) - set(allowed)
        if bad:
            raise TestAccessError(f"[AVAL] {where} : locuteurs hors du split {self.split} {sorted(bad)[:5]}")

    def unlock_test(self, token) -> None:
        """Appelé seulement par D8 (`d8_score.unlock`), après écriture du gel."""
        if getattr(token, "phase", None) != "D8":
            raise TestAccessError("[AVAL] déverrouillage du test réservé à D8")
        self._unlocked = True

    # ------------------------------------------------------------------ données
    def vae_data(self) -> dict:
        """Format de `generator_v3.data.load_vae_data(split, 'ablation')` : 70 locuteurs d'entraînement (K = 5
        fenêtres aléatoires par enregistrement, sans les bouclés) et 10 de validation (3 fenêtres équidistantes)."""
        d = self._vae_data()
        self.assert_only(d["meta_train"].speaker_id, self.train70_speakers, "vae_data/train")
        self.assert_only(d["meta_val"].speaker_id, self.val_speakers, "vae_data/val")
        return d

    def classifier_data(self, include_looped: bool = True) -> dict:
        """Fenêtres réelles des classifieurs : entraînement (70 locuteurs, K = 5) et validation (10 locuteurs,
        K = 3 équidistantes). Analyse primaire : tous les enregistrements ; sensibilité : sans les bouclés."""
        r70 = self.rec_train80[self.rec_train80.speaker_id.isin(self.train70_speakers)]
        rva = self.rec_train80[self.rec_train80.speaker_id.isin(self.val_speakers)]
        if not include_looped:
            r70, rva = r70[r70.looped == 0], rva[rva.looped == 0]
        Xtr, mtr = self._train_windows(list(r70.recording_id))
        Xva, mva = self._eval_windows(list(rva.recording_id))
        self.assert_only(mtr.speaker_id, self.train70_speakers, "classifier_data/train")
        self.assert_only(mva.speaker_id, self.val_speakers, "classifier_data/val")
        return {"X_train": Xtr, "meta_train": mtr, "y_train": mtr.label.to_numpy(np.int64),
                "X_val": Xva, "meta_val": mva, "y_val": mva.label.to_numpy(np.int64)}

    def cv_data(self) -> dict:
        """D1 (split 42) : les 80 locuteurs d'entraînement ; fenêtres d'entraînement (K = 5) et fenêtres
        d'évaluation (K = 3 équidistantes) des mêmes enregistrements. Jamais le test."""
        rec = list(self.rec_train80.recording_id)
        Xtr, mtr = self._train_windows(rec)
        Xev, mev = self._eval_windows(rec)
        for m in (mtr, mev):
            self.assert_no_test(m.speaker_id, "cv_data")
        return {"X_train": Xtr, "meta_train": mtr, "X_eval": Xev, "meta_eval": mev}

    def test_windows(self, include_looped: bool = True):
        if not self._unlocked:
            raise TestAccessError(f"[AVAL] lecture du test du split {self.split} avant D8 : refusée")
        rec = self.rec_test if include_looped else self.rec_test[self.rec_test.looped == 0]
        return self._eval_windows(list(rec.recording_id), allow_test=True)

    def recording_table(self, recording_ids) -> pd.DataFrame:
        t = self.rec_all.set_index("recording_id").loc[list(recording_ids)].reset_index()
        if not self._unlocked:
            self.assert_no_test(t.speaker_id, "recording_table")
        return t

    def waveform_windows(self, meta: pd.DataFrame, allow_test: bool = False):
        """Segments du signal prétraité (16 kHz, bouclé si court) correspondant à chaque fenêtre de `meta`
        (mêmes trames) : liste de tableaux, et la fréquence d'échantillonnage."""
        if not (allow_test and self._unlocked):
            self.assert_no_test(meta.speaker_id, "waveform_windows")
        hop, W, sr = self.hop, self.W, self.sr
        cache, out = {}, []
        for rid, s in zip(meta.recording_id, meta.start_frame):
            if rid not in cache:
                cache[rid] = self._waveform(rid)
            x = cache[rid]
            a = int(s) * hop
            out.append(x[a:a + (W - 1) * hop])
        return out, sr

    # à définir
    def _kept_for_vae(self, rec80):
        return rec80[rec80.looped == 0].reset_index(drop=True)


# ============================================================================================================
class RealSource(Source):
    """preprocess_v3 (fenêtres, manifeste) et generator_v3 (`load_vae_data`, `val_windows`)."""

    def __init__(self, split: int, pre_out=None, wav_dir=None):
        from preprocess_v3 import preprocess_v3 as pv
        self.pv = pv
        self.pre_out = Path(pre_out or pv.DEFAULT_OUT_DIR)
        self.cfg = pv.load_config(pv.CONFIG_PATH, require_frozen=True)
        self.pre_hash = self.cfg["full_hash"]
        p = self.cfg["params"]
        self.hop, self.W, self.sr = p["stft"]["hop_length"], p["window"]["W"], p["target_sr"]
        from downstream_v3.config import WAV_DIR
        self.wav_dir = Path(wav_dir or WAV_DIR)
        super().__init__(split)

    def _recordings(self):
        df = self.pv.load_manifest(self.pre_out)
        self.pv.check_manifest_hash(df, self.cfg, require_full=True)
        return df

    def _kept_for_vae(self, rec80):
        # même filtre que load_vae_data (exclusion des bouclés), sur l'ordre des fenêtres (manifeste)
        return rec80[rec80.looped == 0].reset_index(drop=True)

    def _vae_data(self):
        from generator_v3.data import load_vae_data
        return load_vae_data(self.split, "ablation", expected_pre_hash=self.pre_hash)

    def _train_windows(self, rec_ids):
        X, meta = self.pv.build_windows(self.split, "train", out_dir=self.pre_out)
        keep = meta.recording_id.isin(rec_ids).to_numpy()
        return X[keep].reshape(int(keep.sum()), -1), meta[keep].reset_index(drop=True)

    def _eval_windows(self, rec_ids, allow_test=False):
        """Fenêtres équidistantes (mode test de preprocess_v3, K = 3) d'enregistrements donnés."""
        from generator_v3.data import val_windows
        if not allow_test:
            self.assert_no_test(self.rec_all.set_index("recording_id").loc[list(rec_ids)].speaker_id, "_eval_windows")
        X, meta = val_windows(rec_ids, self.cfg["params"]["window"]["K_TEST"], self.pre_out)
        return X.reshape(len(X), -1), meta

    def _waveform(self, rid):
        pv = self.pv
        r = self.rec_all.set_index("recording_id").loc[rid]
        path = self.wav_dir / r.class_dir / f"{rid}.wav"
        if not path.exists():
            raise FileNotFoundError(f"[AVAL] {path} absent (référence acoustique)")
        x, sr = pv.load_wav_mono(path)
        p = self.cfg["params"]
        x16 = pv.preprocess_signal(x, sr, self.cfg)
        if 1 + len(x16) // p["stft"]["hop_length"] < p["window"]["W"]:
            x16 = pv.loop_with_crossfade(x16, pv.min_samples_for_window(self.cfg),
                                         int(round(p["short"]["crossfade_ms"] * 1e-3 * p["target_sr"])))
        return x16


# ============================================================================================================
class FakeSource(Source):
    """Jeu factice (essai de fumée) : n_per_class locuteurs par classe × 3 enregistrements, spectrogrammes
    128 × n_frames synthétiques (harmoniques, signal de classe faible), signaux sinusoïdaux. Mêmes découpages
    (get_split, val_split) que les vraies données."""
    smoke = True
    pre_hash = "synthetic"

    def __init__(self, split: int, n_per_class: int = 8, seed: int = 0):
        self.n_per_class, self.seed = n_per_class, seed
        self.hop, self.W, self.sr = 128, 128, 16000
        super().__init__(split)

    def _recordings(self):
        rng = np.random.default_rng(self.seed)
        rows = []
        for cls, cdir, pre in ((0, "A_control", "AVPEPUDEAC"), (1, "A_path", "AVPEPUDEA")):
            for s in range(1, self.n_per_class + 1):
                spk = f"{pre.lower()}{s:04d}"
                for r in range(1, 4):
                    nf = int(rng.integers(120, 200))
                    rows.append({"recording_id": f"{pre}{s:04d}a{r}", "speaker_id": spk, "label": cls,
                                 "class_dir": cdir, "dur_s": nf * 128 / 16000.0, "n_frames": max(nf, 128),
                                 "looped": int(nf < 128)})
        return pd.DataFrame(rows)

    def _mel(self, rid):
        r = self.rec_all.set_index("recording_id").loc[rid]
        rng = np.random.default_rng(_h("mel", rid, self.seed))
        spk_rng = np.random.default_rng(_h("spk", r.speaker_id))
        f0 = spk_rng.uniform(5, 9) + (1.5 if r.label == 1 else 0.0)
        bands = np.arange(128)[:, None]
        prof = sum(0.8 ** h * np.exp(-0.5 * ((bands - f0 * (h + 1)) / (1.2 + 0.8 * r.label)) ** 2) for h in range(10))
        mel = 0.15 + 0.6 * prof + 0.05 * rng.standard_normal((128, int(r.n_frames)))
        return np.clip(mel, 0, 1).astype(np.float32)

    def _windows(self, rec_ids, role):
        from preprocess_v3.preprocess_v3 import recording_rng, window_starts
        X, meta = [], []
        t = self.rec_all.set_index("recording_id")
        for rid in rec_ids:
            r = t.loc[rid]
            mel = self._mel(rid)
            lo, hi = 0, mel.shape[1] - 128
            K = 5 if role == "train" else 3
            starts = window_starts(lo, hi, K, role, recording_rng(self.split, rid) if role == "train" else None)
            for s in starts:
                X.append(mel[:, s:s + 128].reshape(-1))
                meta.append({"recording_id": rid, "speaker_id": r.speaker_id, "label": int(r.label),
                             "start_frame": int(s), "looped": int(r.looped), "n_distinct": len(set(starts))})
        return np.stack(X).astype(np.float32), pd.DataFrame(meta)

    def _vae_data(self):
        r70 = self.rec_train80[self.rec_train80.speaker_id.isin(self.train70_speakers) & (self.rec_train80.looped == 0)]
        rva = [r for r in self.val_recordings]
        Xtr, mtr = self._windows(list(r70.recording_id), "train")
        Xva, mva = self._windows(rva, "test")
        return {"X_train": Xtr, "meta_train": mtr, "y_train": mtr.label.to_numpy(np.int64), "X_val": Xva,
                "meta_val": mva, "y_val": mva.label.to_numpy(np.int64), "pre_full_hash": "synthetic",
                "split_seed": self.split, "purpose": "ablation",
                "counts": {"train_windows": len(Xtr), "train_speakers": int(mtr.speaker_id.nunique()),
                           "val_windows": len(Xva), "val_speakers": int(mva.speaker_id.nunique())}}

    def _train_windows(self, rec_ids):
        return self._windows(rec_ids, "train")

    def _eval_windows(self, rec_ids, allow_test=False):
        if not allow_test:
            self.assert_no_test(self.rec_all.set_index("recording_id").loc[list(rec_ids)].speaker_id, "_eval_windows")
        return self._windows(rec_ids, "test")

    def _waveform(self, rid):
        r = self.rec_all.set_index("recording_id").loc[rid]
        n = int(r.n_frames) * self.hop
        t = np.arange(n) / self.sr
        f0 = 120.0 + 40.0 * r.label + 5.0 * (_h(r.speaker_id) % 7)
        rng = np.random.default_rng(_h("wav", rid))
        x = sum(0.5 ** h * np.sin(2 * np.pi * f0 * (h + 1) * t) for h in range(6))
        return (x + 0.02 * (1 + r.label) * rng.standard_normal(n)).astype(np.float64)


def make_source(split: int, smoke: bool = False, **kw) -> Source:
    return FakeSource(split, **kw) if smoke else RealSource(split, **kw)
