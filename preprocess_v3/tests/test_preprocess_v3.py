"""Tests du prétraitement v3 (pytest). Les tests sur données réelles sont ignorés si les WAV sont absents."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from preprocess_v3 import preprocess_v3 as pv
from preprocess_v3.config import new_config

CFG = new_config()
SR_IN = 44100


def _tone(f0, dur, sr, amp=0.3, seed=0, harmonics=4, noise=0.002):
    t = np.arange(int(round(dur * sr))) / sr
    x = sum(amp / h * np.sin(2 * np.pi * f0 * h * t + h) for h in range(1, harmonics + 1))
    return x + noise * np.random.default_rng(seed).standard_normal(len(t))


# ------------------------------------------------------------------ P2 mel
def test_level_invariance():
    x = _tone(180, 1.5, SR_IN)
    a = pv.mel_db_full(pv.preprocess_signal(x, SR_IN, CFG), CFG)
    b = pv.mel_db_full(pv.preprocess_signal(0.1 * x, SR_IN, CFG), CFG)
    assert np.max(np.abs(a - b)) < 1e-3


@pytest.mark.parametrize("L", [16000, 16255, 16256, 33333])
def test_frame_count(L):
    x = np.random.default_rng(L).standard_normal(L) * 0.05
    m = pv.mel_db_full(x, CFG)
    assert m.shape == (128, 1 + L // 128) and m.dtype == np.float32


# ------------------------------------------------------------------ P3 bornes des fenêtres
@pytest.mark.parametrize("n", [128, 130, 160, 400, 2000])
def test_window_bounds(n):
    m, lo, hi = pv.window_bounds(n, CFG)
    assert 0 <= lo <= hi and hi + 128 <= n - m and 0 <= m <= 12


def test_short_recording_is_looped():
    rec = pv.signal_and_mel(_tone(150, 0.7, SR_IN), SR_IN, CFG)
    assert rec["short"] == rec["looped"] == 1 and rec["n_frames"] < 128
    assert rec["n_frames_stored"] == 128 and rec["margin_frames"] == 0 and rec["lo"] == rec["hi"] == 0


# ------------------------------------------------------------------ P5 split 42 (structure des noms PC-GITA)
def _fake_manifest():
    import pandas as pd
    rows = []
    for c, (cls, pre) in enumerate([("A_control", "AVPEPUDEAC"), ("A_path", "AVPEPUDEA")]):
        for s in range(1, 51):
            for k in (1, 2, 3):
                stem = f"{pre}{s:04d}a{k}"
                rows.append({"recording_id": stem, "speaker_id": pv.speaker_id_of(stem), "label": c, "class_dir": cls})
    return pd.DataFrame(rows).sort_values(["label", "recording_id"]).reset_index(drop=True)


def test_split42():
    df = _fake_manifest()
    tr, te = pv.get_split(df, 42)
    assert len(tr) == 240 and len(te) == 60
    assert [(df.label.iloc[tr] == c).sum() for c in (0, 1)] == [126, 114]
    assert [(df.label.iloc[te] == c).sum() for c in (0, 1)] == [24, 36]
    assert df.speaker_id.iloc[te].nunique() == 20
    assert not set(df.speaker_id.iloc[tr]) & set(df.speaker_id.iloc[te])


# ------------------------------------------------------------------ P6 fenêtres (jeu synthétique complet)
@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    """Petit jeu au format PC-GITA (44,1 kHz, 6 locuteurs × 3 par classe, durées 0,6 à 3,5 s), passé par
    init-config -> extract -> calibrate-range."""
    import soundfile as sf
    root = tmp_path_factory.mktemp("v3")
    wav, out, cfgp = root / "wav", root / "out", root / "cfg.json"
    rng = np.random.default_rng(0)
    for c, (cls, pre) in enumerate([("A_control", "AVPEPUDEAC"), ("A_path", "AVPEPUDEA")]):
        (wav / cls).mkdir(parents=True)
        for s in range(1, 7):
            for k in (1, 2, 3):
                dur = float(rng.uniform(0.6, 3.5))
                x = _tone(120 + 40 * c + 5 * s, dur, SR_IN, amp=float(rng.uniform(0.05, 0.6)), seed=s * 10 + k)
                sf.write(wav / cls / f"{pre}{s:04d}a{k}.wav", x, SR_IN, subtype="PCM_16")
    assert pv.main(["--config", str(cfgp), "init-config"]) == 0
    pv.main(["--config", str(cfgp), "--wav-dir", str(wav), "--out", str(out), "extract"])
    assert pv.main(["--config", str(cfgp), "--out", str(out), "calibrate-range"]) == 0
    return {"out": out, "cfg": cfgp, "wav": wav}


def test_equal_K(synth):
    for role, K in (("train", 5), ("test", 3)):
        X, meta = pv.build_windows(42, role, out_dir=synth["out"], config_path=synth["cfg"])
        assert X.shape[1:] == (128, 128) and X.dtype == np.float32
        assert (meta.groupby("recording_id").size() == K).all()
        assert X.min() >= 0 and X.max() <= 1


def test_determinism(synth):
    kw = dict(out_dir=synth["out"], config_path=synth["cfg"])
    a, ma = pv.build_windows(42, "train", window_seed=7, **kw)
    b, mb = pv.build_windows(42, "train", window_seed=7, **kw)
    c, mc = pv.build_windows(42, "train", window_seed=8, **kw)
    assert np.array_equal(a, b) and ma.equals(mb)
    long_ = ma.groupby("recording_id").start_frame.nunique() > 1
    assert (ma.start_frame.to_numpy() != mc.start_frame.to_numpy()).any() and long_.any()
    t1, _ = pv.build_windows(42, "test", **kw)
    t2, _ = pv.build_windows(42, "test", window_seed=99, **kw)
    assert np.array_equal(t1, t2)


def test_no_zero_columns(synth):
    for role in ("train", "test"):
        X, _ = pv.build_windows(42, role, out_dir=synth["out"], config_path=synth["cfg"])
        assert not np.any(np.all(X == 0, axis=1))


def test_tensors_format(synth):
    tr, te = pv.make_train_test_tensors(42, out_dir=synth["out"], config_path=synth["cfg"], as_torch=False)
    assert tr.shape[1] == 128 * 128 + 1 and tr.dtype == np.float32 and set(np.unique(tr[:, -1])) <= {0.0, 1.0}


def test_hash_gate(synth, tmp_path):
    import json
    from preprocess_v3.config import HashMismatch, spec_hash
    cfg = json.loads(Path(synth["cfg"]).read_text(encoding="utf-8"))
    bad = tmp_path / "bad.json"
    cfg["params"]["stft"]["hop_length"] = 256                 # paramètre changé, hash non recalculé
    bad.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(HashMismatch):
        pv.build_windows(42, "train", out_dir=synth["out"], config_path=bad)
    cfg["spec_hash"] = spec_hash(cfg["params"])              # hash recalculé mais manifeste produit autrement
    bad.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(HashMismatch):
        pv.build_windows(42, "train", out_dir=synth["out"], config_path=bad)
    with pytest.raises(HashMismatch):
        pv.main(["--config", str(bad), "--out", str(synth["out"]), "build-windows", "--role", "train"])


# ------------------------------------------------------------------ P1 signal
def test_resample_and_hpf():
    t = np.arange(int(SR_IN * 1.0)) / SR_IN
    x = 0.5 * np.sin(2 * np.pi * 1000 * t)
    y = pv.resample_to(x, SR_IN, 16000)
    assert abs(len(y) - len(x) * 16000 / SR_IN) <= 1
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    f_peak = np.argmax(spec) * 16000 / len(y)
    assert abs(f_peak - 1000) <= 2
    t16 = np.arange(16000 * 2) / 16000
    lo = np.sin(2 * np.pi * 20 * t16)
    out = pv.highpass(lo, 16000, 4, 50.0)
    mid = slice(4000, -4000)
    att = 20 * np.log10(pv.rms(out[mid]) / pv.rms(lo[mid]))
    assert att <= -20, att


def test_loop_crossfade():
    # Signal d'essai : sinusoïde de 150 Hz + bruit faible. Avec des harmoniques, le signal lui-même a des sauts
    # > 3 × médiane (rapport max/médiane ≈ 8), le critère ne mesurerait plus la jonction ; on vérifie aussi que
    # la jonction ne dépasse pas le plus grand saut du fichier d'origine (pas de clic).
    x = pv.preprocess_signal(_tone(150, 0.7, SR_IN, harmonics=1), SR_IN, CFG)
    n_min = pv.min_samples_for_window(CFG)
    fade = int(CFG["params"]["short"]["crossfade_ms"] * 1e-3 * 16000)
    y = pv.loop_with_crossfade(x, n_min, fade)
    assert len(y) == n_min and len(x) < n_min
    assert np.array_equal(y[:len(x) - fade], x[:len(x) - fade])
    jumps = np.abs(np.diff(y))
    med = np.median(np.abs(np.diff(x)))
    j0 = len(x) - fade
    junction = jumps[j0 - 1: j0 + fade + 1]
    assert junction.max() <= 3 * med, (junction.max(), med)
    xh = pv.preprocess_signal(_tone(150, 0.7, SR_IN, harmonics=4), SR_IN, CFG)
    yh = pv.loop_with_crossfade(xh, n_min, fade)
    jh = np.abs(np.diff(yh))[len(xh) - fade - 1: len(xh) + 1]
    assert jh.max() <= np.abs(np.diff(xh)).max()


# ------------------------------------------------------------------ données réelles (PC-GITA, voyelle /a/)
REAL_WAV = pv.DEFAULT_WAV_DIR


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    if not all((REAL_WAV / c).is_dir() and any((REAL_WAV / c).glob("*.wav")) for c in ("A_control", "A_path")):
        pytest.skip(f"WAV PC-GITA absents de {REAL_WAV} (A_control/, A_path/) : tests sur données réelles ignorés")
    root = tmp_path_factory.mktemp("v3_real")
    out, cfgp = root / "out", root / "cfg.json"
    assert pv.main(["--config", str(cfgp), "init-config"]) == 0
    assert pv.main(["--config", str(cfgp), "--wav-dir", str(REAL_WAV), "--out", str(out), "extract"]) == 0
    assert pv.main(["--config", str(cfgp), "--out", str(out), "calibrate-range"]) == 0
    res = pv.audit(REAL_WAV, out, cfgp, B=200, seed=0)
    return {"out": out, "cfg": cfgp, "res": res}


def test_real_counts(real):
    r, E = real["res"], pv.EXPECTED
    assert r["padded_v2"] == E["padded_v2"]          # 84 / 49
    assert r["short_v3"] == E["short_v3"]            # 14 / 10
    assert r["speakers_all_short"] == 0
    assert r["two_disjoint"] == E["two_disjoint"]    # 62 / 93
    df = pv.load_manifest(real["out"])
    assert not pv.check_speakers(df)


def test_real_auc(real):
    for c, exp in pv.EXPECTED["auc"].items():
        assert abs(real["res"]["auc"][c]["auc"] - exp) <= pv.EXPECTED["auc_tol"], (c, real["res"]["auc"][c]["auc"], exp)


def test_real_no_zero_columns(real):
    assert all(z["frac_zero_columns"] == 0 for z in real["res"]["zero_columns"].values())


def test_real_split42(real):
    df = pv.load_manifest(real["out"])
    tr, te = pv.get_split(df, 42)
    assert (len(tr), len(te)) == (240, 60) and df.speaker_id.iloc[te].nunique() == 20
    assert [(df.label.iloc[te] == c).sum() for c in (0, 1)] == [24, 36]


def test_frozen_range_on_new_machine(synth, tmp_path):
    """Config déjà gelée + nouvelle extraction (ex. Colab) : la plage est vérifiée, pas recalculée."""
    import json
    import shutil
    cfgp, out2 = tmp_path / "cfg.json", tmp_path / "out2"
    shutil.copy(synth["cfg"], cfgp)
    before = json.loads(cfgp.read_text(encoding="utf-8"))
    pv.main(["--config", str(cfgp), "--wav-dir", str(synth["wav"]), "--out", str(out2), "extract"])
    with pytest.raises(pv.HashMismatch):
        pv.build_windows(42, "train", out_dir=out2, config_path=cfgp)
    assert pv.main(["--config", str(cfgp), "--out", str(out2), "calibrate-range"]) == 0
    assert json.loads(cfgp.read_text(encoding="utf-8")) == before          # plage gelée inchangée
    X, _ = pv.build_windows(42, "train", out_dir=out2, config_path=cfgp)
    X0, _ = pv.build_windows(42, "train", out_dir=synth["out"], config_path=synth["cfg"])
    assert np.array_equal(X, X0)
