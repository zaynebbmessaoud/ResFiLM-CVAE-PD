"""Tests de l'amendement A1 (§4 de l'addendum). Jeux synthétiques : fenêtres 128 × 128 = gabarit par classe +
décalage lisse par locuteur + bruit par blocs de 4 px ; trois ensembles disjoints de locuteurs (entraînement,
validation, inconnus). « Flou » = filtre gaussien σ = 3 px."""
import hashlib
import inspect
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from generator_v3 import audit as A  # noqa: E402
from generator_v3.config import DEFAULTS, MODES  # noqa: E402

P_FAST = dict(A.A1_PARAMS, bootstrap_B=200)


def _up(a):
    return F.interpolate(torch.as_tensor(a, dtype=torch.float32)[:, None], size=(128, 128), mode="bilinear",
                         align_corners=False)[:, 0].numpy()


def blur(X, s):
    k = int(6 * s) | 1
    ax = np.arange(k) - k // 2
    g = np.exp(-ax ** 2 / (2 * s * s))
    g = torch.as_tensor(g / g.sum(), dtype=torch.float32)
    x = torch.as_tensor(np.asarray(X, np.float32)).view(-1, 1, 128, 128)
    x = F.conv2d(F.pad(x, (k // 2,) * 4, mode="reflect"), g.view(1, 1, 1, k))
    return F.conv2d(x, g.view(1, 1, k, 1)).flatten(1).numpy()


def synth(rng, n_spk, per, spk0, a_spk=0.08, a_noise=0.08):
    tpl = _up(np.random.default_rng(123).uniform(0.3, 0.7, (2, 4, 4)))
    X, y, s = [], [], []
    for i in range(n_spk):
        c = (spk0 + i) % 2
        off = a_spk * _up(rng.standard_normal((1, 8, 8)))[0]
        noise = a_noise * np.kron(rng.standard_normal((per, 32, 32)), np.ones((1, 4, 4)))
        X.append(np.clip(tpl[c] + off + noise, 0, 1).reshape(per, -1))
        y += [c] * per
        s += [spk0 + i] * per
    return np.concatenate(X).astype(np.float32), np.array(y), np.array(s)


def by_cls(X, y):
    return {c: X[y == c] for c in (0, 1)}


@pytest.fixture(scope="module")
def sets():
    rng = np.random.default_rng(0)
    return {"train": synth(rng, 40, 10, 0), "val": synth(rng, 30, 8, 1000), "unk": synth(rng, 20, 10, 2000)}


def _n1(sets, s=3):
    Xv, yv, sv = sets["val"]
    return {"X": by_cls(blur(Xv, s), yv), "speakers": by_cls(sv, yv)}


# ---------------------------------------------------------------------------------------------- mesure d'origine
ORIG_SRC_SHA = "0fcf8ba48ce6c82c1da84cad9e050d1e1a600ec425b295310a5003fff12103c6"  # source avant A1 (tag pre-gen-A1)
ORIG_NAMES = ["pool_features", "min_dist", "mean_pairwise", "near_copy_stats", "memorization_audit", "gen_seed",
              "audit_run"]


def test_original_audit_unchanged():
    src = "".join(inspect.getsource(getattr(A, n)) for n in ORIG_NAMES)
    assert hashlib.sha256(src.encode()).hexdigest() == ORIG_SRC_SHA, "fonctions de l'audit d'origine modifiées"
    run_dir = Path(os.environ.get("GENERATOR_V3_OUT", ROOT / "generator_v3_out")) / "runs" / "gap_legacy_s42"
    if not (run_dir / "best.pt").exists():
        pytest.skip("point de contrôle de l'étape A absent : seule la source est vérifiée")
    from generator_v3.amend_a1 import compare_original, original_audit
    from generator_v3.api import load
    from generator_v3.data import load_vae_data
    model = load(run_dir / "best.pt")
    data = load_vae_data(42, expected_pre_hash=model.run_config["preprocess_full_hash"])
    _, res = original_audit(model, data, model.run_config["seed"])
    stored = json.loads((run_dir / "audit_gap_legacy_s42.json").read_text(encoding="utf-8"))
    assert compare_original("gap_legacy_s42", res, stored)["max_abs_diff"] <= 0.005


# ---------------------------------------------------------------------------------------------- critère amendé
def test_null_blur_not_flagged(sets):
    Xt, yt, _ = sets["train"]
    Xv, yv, sv = sets["val"]
    Xu, yu, _ = sets["unk"]
    gen = by_cls(blur(Xu, 3), yu)
    orig = A.memorization_audit(gen, Xt, yt, Xv, yv, sv)
    assert orig["near_copy_rate"] > 0.5  # la mesure d'origine est trompée par le flou
    r = A.near_copy_vs_null(gen, {"N1": _n1(sets)}, Xt, yt, P_FAST)
    assert r["status"] == "ok" and r["nc_star"] <= 0.15


def test_null_copy_flagged(sets):
    Xt, yt, _ = sets["train"]
    r = A.near_copy_vs_null(by_cls(blur(Xt, 3), yt), {"N1": _n1(sets)}, Xt, yt, P_FAST)
    assert r["nc_star"] >= 0.8 and r["status"] == "rejeté"


def test_blur_mismatch(sets):
    Xt, yt, _ = sets["train"]
    Xu, yu, _ = sets["unk"]
    r = A.near_copy_vs_null(by_cls(blur(Xu, 3), yu), {"N1": _n1(sets, s=2)}, Xt, yt, P_FAST)
    assert r["refs"]["N1"]["sharp_ratio"] < 0.85
    assert r["status"] == "non_apparié" and r["nc_star"] is None


def test_small_null_set(sets):
    Xt, yt, _ = sets["train"]
    Xv, yv, sv = sets["val"]
    small = {"X": {c: blur(Xv, 3)[yv == c][:20] for c in (0, 1)}, "speakers": {c: sv[yv == c][:20] for c in (0, 1)}}
    r = A.near_copy_vs_null(by_cls(blur(Xt, 3), yt), {"N1": small}, Xt, yt, P_FAST)
    assert r["refs"]["N1"]["dropped"] and "30" in r["refs"]["N1"]["reason"]
    assert r["status"] == "non_informatif"


def test_cluster_bootstrap():
    spk = np.repeat(np.arange(10), [3, 5, 2, 7, 4, 4, 6, 1, 8, 3])
    sizes = {s: int((spk == s).sum()) for s in np.unique(spk)}
    rng = np.random.default_rng(4243)
    for _ in range(50):
        idx = A.cluster_resample(spk, rng)
        drawn = spk[idx]
        for s, n in sizes.items():
            assert (drawn == s).sum() % n == 0  # un locuteur entre ou sort avec toutes ses fenêtres
        assert len(set(drawn)) <= 10


def test_same_reference_set(sets, monkeypatch):
    Xt, yt, _ = sets["train"]
    Xu, yu, _ = sets["unk"]
    calls = []
    orig = A.min_dist
    monkeypatch.setattr(A, "min_dist", lambda a, b, **k: (calls.append(b), orig(a, b, **k))[1])
    n2 = {"X": by_cls(blur(Xu, 3), yu), "speakers": None}
    A.near_copy_vs_null(by_cls(blur(Xu, 3), yu), {"N1": _n1(sets), "N2": n2}, Xt, yt, dict(P_FAST, bootstrap_B=5))
    ft = A.pool_features(Xt, DEFAULTS["audit"]["pool"])
    expected = [ft[yt == c] for c in (0, 1)]
    assert len(calls) == 6  # gen, N1, N2 × 2 classes, même fonction de distance que l'audit d'origine
    for b in calls:
        assert any(b.shape == e.shape and np.array_equal(b, e) for e in expected)


def test_stage_A_thresholds_unchanged():
    e = DEFAULTS["eligibility"]
    assert (e["min_au"], e["max_near_copy"], e["max_floor_frac"], e["tie_rel"]) == (10, 0.15, 0.05, 0.01)
    p = A.A1_PARAMS
    assert (p["max_near_copy"], p["min_sharp_ratio"], p["min_null_per_class"]) == (0.15, 0.85, 30)
    assert (p["bootstrap_B"], p["seed"], p["quantile"]) == (2000, 4243, 5.0)


def _fake_run(tmp_path, sets):
    """Run factice (modèle `gap` non entraîné, données synthétiques) au format de l'étape A."""
    import pandas as pd
    from generator_v3.amend_a1 import original_audit
    from generator_v3.api import load
    from generator_v3.config import run_config, write_json
    from generator_v3.model import CBVAEv3, count_params
    Xt, yt, _ = sets["train"]
    Xv, yv, sv = sets["val"]
    data = {"X_train": Xt, "y_train": yt, "X_val": Xv, "y_val": yv,
            "meta_val": pd.DataFrame({"speaker_id": sv}), "pre_full_hash": "synthetic"}
    cfg = run_config("gap", "legacy", 42, pre_hash="synthetic")
    d = tmp_path / "runs" / "gap_legacy_s42"
    d.mkdir(parents=True)
    torch.manual_seed(0)
    m = CBVAEv3("gap").eval()
    torch.save({"state_dict": m.state_dict(), "run_config": cfg, "config_hash": cfg["config_hash"],
                "preprocess_full_hash": "synthetic", "arch": "gap", "best_epoch": 1,
                "train_mu": np.zeros((len(Xt), 64), np.float32), "train_y": yt}, d / "best.pt")
    write_json(cfg, d / "run_config.json")
    c = count_params(m)
    write_json({"run": d.name, "status": "done", "config_hash": cfg["config_hash"], "preprocess_full_hash": "synthetic",
                "arch": "gap", "loss": "legacy", "seed": 42, "params_total": c["total"], "params_mu_only": c["mu_only"],
                "best_epoch": 1, "stop_epoch": 1, "floor_frac": 0.0, "train_time_s": 0.0,
                "best": {"val_au": 20, "val_nelbo": 1.0}}, d / "summary.json")
    model = load(d / "best.pt")
    from generator_v3.api import encode
    model.train_mu = encode(model, Xt, yt)
    torch.save({**torch.load(d / "best.pt", weights_only=False), "train_mu": model.train_mu}, d / "best.pt")
    _, res = original_audit(load(d / "best.pt"), data, 42, n_per_class=40)
    write_json({"run": d.name, "config_hash": cfg["config_hash"], "status": "done",
                "modes": {k: {**v, "finite": True} for k, v in res.items()}}, d / "audit_gap_legacy_s42.json")
    return d, data


def test_no_retraining(tmp_path, sets, monkeypatch):
    from generator_v3.amend_a1 import evaluate_run, file_sha256
    d, data = _fake_run(tmp_path, sets)
    before = {f.name: file_sha256(f) for f in d.iterdir()}

    def forbid(*a, **k):
        raise AssertionError("pas d'optimiseur dans l'amendement A1")
    monkeypatch.setattr(torch.optim.Optimizer, "step", forbid)
    monkeypatch.setattr(torch.Tensor, "backward", forbid)
    out = evaluate_run(d, data, tmp_path / "amendA1", "synthetic", p=dict(A.A1_PARAMS, bootstrap_B=20, n_interp_null=40),
                       n_per_class=40, expected={}, verbose=False)
    assert {f.name: file_sha256(f) for f in d.iterdir()} == before  # points de contrôle et fichiers A intacts
    assert out["original_check"]["max_abs_diff"] <= 0.005
    assert set(out["modes"]) == set(MODES) and (tmp_path / "amendA1" / "audit_null_gap_legacy_s42.json").exists()


def test_no_test_data():
    from generator_v3.data import load_vae_data
    with pytest.raises(AssertionError):
        load_vae_data(42, role="test")
    src = (ROOT / "generator_v3" / "amend_a1.py").read_text(encoding="utf-8")
    src += inspect.getsource(A.null_rec_val) + inspect.getsource(A.null_interp_val) + inspect.getsource(A.near_copy_vs_null)
    assert not re.search(r"role\s*=\s*[\"']test|build_windows\([^)]*[\"']test[\"']|X_test|y_test", src)
    assert "load_vae_data(42, expected_pre_hash=pre_hash)" in src  # rôle par défaut : entraînement + validation


def test_amendment_hash(tmp_path):
    from generator_v3.amend_a1 import A1Stop, write_amendment
    from generator_v3.config import sha256_json
    doc = write_amendment(tmp_path, "synthetic")
    disk = json.loads((tmp_path / "amendment_A1.json").read_text(encoding="utf-8"))
    assert disk["sha256"] == sha256_json({k: v for k, v in disk.items() if k != "sha256"}) == doc["sha256"]
    assert disk["params"]["max_near_copy"] == 0.15 and disk["params"]["min_sharp_ratio"] == 0.85
    assert write_amendment(tmp_path, "synthetic")["sha256"] == doc["sha256"]  # relance : identique
    with pytest.raises(A1Stop):
        write_amendment(tmp_path, "autre_hash")  # la règle n'est jamais réécrite


def test_sharpness_definition():
    x = np.zeros((1, 128, 128))
    x[0, :, 64:] = 1.0  # un seul saut vertical : différences horizontales = 1 sur une colonne
    assert np.isclose(A.sharpness(x), 0.5 * (128 / (128 * 127)))
