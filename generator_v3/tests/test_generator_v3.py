"""Tests du générateur v3 (§4 du cahier des charges). Les tests sur données réelles sont sautés si les
sorties de preprocess_v3 (spectrogram_v3/mel_db) sont absentes."""
import ast
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from generator_v3 import config as C  # noqa: E402
from generator_v3.losses import (D, compute_loss, kl_per_dim, kl_per_sample, residual_views,  # noqa: E402
                                 sigma_nll, val_nelbo)
from generator_v3.model import CBVAEv3, count_params  # noqa: E402

from preprocess_v3.config import DEFAULT_OUT_DIR as PRE_OUT  # noqa: E402  (variable PREPROCESS_V3_OUT_DIR sur Colab)
HAS_REAL = (PRE_OUT / "mel_db").is_dir() and (PRE_OUT / "manifest_v3.csv").exists()
real = pytest.mark.skipif(not HAS_REAL, reason="sorties de preprocess_v3 absentes")


# ---------------------------------------------------------------------------------------------- modèle
def test_legacy_param_count():
    c = count_params(CBVAEv3("legacy"))
    assert abs(c["total"] - 73.67e6) <= 0.005 * 73.67e6
    assert abs(c["mu_only"] - 40.0e6) <= 0.005 * 40.0e6
    from generator_v3.legacy_model import ImprovedCBVAE
    assert count_params(ImprovedCBVAE())["total"] == c["total"]
    for arch, exp in (("gap", 2.5e6), ("tpool", 3.5e6)):
        t = count_params(CBVAEv3(arch))["total"]
        assert abs(t - exp) <= 0.10 * exp, (arch, t)
    p = copy.deepcopy(C.DEFAULTS["model"])
    p["param_budget_non_legacy"] = 1_000_000
    with pytest.raises(ValueError):
        CBVAEv3("tpool", p)


@pytest.mark.parametrize("arch", C.ARCHS)
def test_shapes(arch):
    torch.manual_seed(0)
    m = CBVAEv3(arch)
    x, y = torch.rand(3, D), torch.tensor([0, 1, 1])
    for mode in (m.train, m.eval):
        mode()
        r, mu, lv, z = m(x, y)
        assert r.shape == (3, D) and mu.shape == (3, 64) and lv.shape == (3, 64)
        assert float(r.min()) >= 0.0 and float(r.max()) <= 1.0


# ---------------------------------------------------------------------------------------------- pertes
def test_legacy_loss_equivalence():
    from generator_v3.legacy_model import ImprovedCBVAE, legacy_v2_loss
    torch.manual_seed(1)
    old = ImprovedCBVAE()
    new = CBVAEv3("legacy")
    new.load_state_dict(old.state_dict())
    x, y = torch.rand(4, D), torch.tensor([0, 1, 0, 1])
    old.train(), new.train()
    torch.manual_seed(7)
    r1, mu1, lv1, _ = old(x, y)
    l_old = legacy_v2_loss(old, r1, x, mu1, lv1, 3e-4)[0]
    torch.manual_seed(7)
    r2, mu2, lv2, _ = new(x, y)
    l_new, _ = compute_loss("legacy", new, r2, x, mu2, lv2, 3e-4)
    assert abs(float(l_old) - float(l_new)) < 1e-6


def test_kl_formula():
    from torch.distributions import Normal, kl_divergence
    torch.manual_seed(0)
    mu, lv = torch.randn(16, 64), torch.randn(16, 64)
    ref = kl_divergence(Normal(mu, torch.exp(0.5 * lv)), Normal(0.0, 1.0)).mean(0)
    assert torch.allclose(kl_per_dim(mu, lv), ref, atol=1e-5)
    assert torch.allclose(kl_per_sample(mu, lv).mean(), ref.sum(), atol=1e-4)


class _NoBayes(torch.nn.Module):
    class _E(torch.nn.Module):
        def kl_loss(self):
            return torch.tensor(0.0)

    def __init__(self):
        super().__init__()
        self.encoder = self._E()


def test_free_bits():
    lam = C.DEFAULTS["loss"]["free_bits_lambda"]
    x = torch.rand(8, D)
    rec = (x * 0.9 + 0.05).detach()
    # toutes les kl_j < λ : gradient du terme KL nul
    mu = torch.full((8, 64), 0.05, requires_grad=True)
    lv = torch.zeros(8, 64, requires_grad=True)
    loss, _ = compute_loss("sigma_ms_fb", _NoBayes(), rec, x, mu, lv, beta=1.0)
    loss.backward()
    assert torch.all(kl_per_dim(mu, lv) < lam)
    assert float(mu.grad.abs().max()) == 0.0 and float(lv.grad.abs().max()) == 0.0
    # toutes les kl_j > λ : même gradient que la KL ordinaire
    grads = []
    for name in ("sigma_ms_fb", "sigma_ms"):
        mu = torch.full((8, 64), 2.0, requires_grad=True)
        lv = torch.zeros(8, 64, requires_grad=True)
        loss, _ = compute_loss(name, _NoBayes(), rec, x, mu, lv, beta=1.0)
        loss.backward()
        grads.append(mu.grad.clone())
    assert torch.allclose(grads[0], grads[1])
    assert float(grads[0].abs().max()) > 0


def test_sigma_vae():
    smin = C.DEFAULTS["loss"]["sigma_min"]
    x = torch.rand(4, D)
    rec = torch.rand(4, D, requires_grad=True)
    loss, t = compute_loss("sigma", _NoBayes(), rec, x, torch.zeros(4, 64), torch.zeros(4, 64), beta=1.0)
    loss.backward()
    assert torch.isfinite(loss) and float(rec.grad.abs().sum()) > 0
    assert t["floor_pix"] == 0.0 and t["sigma_pix"] >= smin
    nll, sig, floor = sigma_nll(torch.full((2, 100), 1e-4), smin)
    assert floor and abs(float(sig) - smin) < 1e-9 and torch.isfinite(nll)
    _, t = compute_loss("sigma_ms", _NoBayes(), x + 1e-4, x, torch.zeros(4, 64), torch.zeros(4, 64), beta=1.0)
    assert t["floor_any"] == 1.0 and t["floor_pix"] == 1.0


def test_views_zero():
    x = torch.rand(3, D)
    for n, r in residual_views(x.clone(), x, ["pix", "grad", "pool2", "pool4"]).items():
        assert float(r.abs().max()) == 0.0, n
    dims = {n: r.shape[1] for n, r in residual_views(x, x, ["pix", "grad", "pool2", "pool4"]).items()}
    assert dims == {"pix": 16384, "grad": 2 * 128 * 127, "pool2": 4096, "pool4": 1024}


def test_val_nelbo_common_sigma():
    import inspect
    import math
    from generator_v3.train import validate
    assert C.DEFAULTS["loss"]["sigma_c"] == 0.05
    assert "loss" not in inspect.signature(validate).parameters  # ne dépend pas de la perte
    x, rec, kl = torch.rand(5, D), torch.rand(5, D), torch.rand(5) * 10
    ref = ((D * math.log(0.05) + ((rec - x) ** 2).sum(1) / (2 * 0.05 ** 2) + kl) / D).mean()
    assert abs(float(val_nelbo(rec, x, kl, 0.05)) - float(ref)) < 1e-5
    torch.manual_seed(0)
    m = CBVAEv3("gap")
    X, y = np.random.rand(6, D).astype(np.float32), np.array([0, 1, 0, 1, 0, 1])
    v = validate(m, X, y, C.DEFAULTS["loss"], device="cpu")
    mu, lv = m.eval().encoder(torch.as_tensor(X), torch.as_tensor(y))
    r = m.decoder(mu, torch.as_tensor(y)).clamp(0, 1)
    assert abs(v["val_nelbo"] - float(val_nelbo(r, torch.as_tensor(X), kl_per_sample(mu, lv), 0.05))) < 1e-4


def test_no_perceptual_net():
    banned = ("lpips", "torchvision", "cbvae_core", "ResNet18Evaluator", "AuxSpectrogramCNN")
    for f in ("losses.py", "train.py"):
        src = (ROOT / "generator_v3" / f).read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] + ([node.module] if getattr(node, "module", None) else [])
                for n in names:
                    assert not any(b.lower() in n.lower() for b in banned), (f, n)
            if isinstance(node, ast.Name):
                assert node.id not in banned, (f, node.id)


# ---------------------------------------------------------------------------------------------- données
@pytest.fixture(scope="module")
def vae_data():
    if not HAS_REAL:
        pytest.skip("sorties de preprocess_v3 absentes")
    from preprocess_v3 import preprocess_v3 as pv
    roles = []
    orig = pv.build_windows

    def spy(split_seed, role, *a, **k):
        roles.append(role)
        return orig(split_seed, role, *a, **k)

    pv.build_windows = spy
    try:
        from generator_v3.data import load_vae_data
        d = load_vae_data(42, pre_out=PRE_OUT)
    finally:
        pv.build_windows = orig
    d["_roles"] = roles
    return d


@real
def test_no_test_data(vae_data):
    from generator_v3.data import load_vae_data
    from preprocess_v3 import preprocess_v3 as pv
    assert vae_data["_roles"] == ["train"]
    with pytest.raises(AssertionError):
        load_vae_data(42, role="test", pre_out=PRE_OUT)
    df = pv.load_manifest(PRE_OUT)
    _, te = pv.get_split(df, 42)
    test_ids = set(df.recording_id.iloc[te])
    used = set(vae_data["meta_train"].recording_id) | set(vae_data["meta_val"].recording_id)
    assert not used & test_ids


@real
def test_no_looped_in_vae_train(vae_data):
    assert (vae_data["meta_train"].looped == 0).all() and (vae_data["meta_val"].looped == 0).all()
    c = vae_data["counts"]
    assert c["kept_recordings"] == 221 and c["kept_speakers"] == 80
    assert c["train_windows"] + c["val_recordings"] * 5 == 1105


@real
def test_val_speakers_disjoint(vae_data):
    tr, va = set(vae_data["meta_train"].speaker_id), set(vae_data["meta_val"].speaker_id)
    assert not tr & va and len(va) == 10 and len(tr) == 70
    assert (vae_data["meta_val"].groupby("recording_id").size() == 3).all()


# ---------------------------------------------------------------------------------------------- génération
def test_generate_modes():
    from generator_v3.api import generate
    torch.manual_seed(0)
    m = CBVAEv3("gap").eval()
    m.train_mu, m.train_y = np.random.default_rng(0).standard_normal((20, 64)), np.array([0, 1] * 10)
    for mode in ("interp", "prior"):
        a, b = generate(m, 1, 7, mode, seed=3), generate(m, 1, 7, mode, seed=3)
        assert a.shape == (7, D) and a.min() >= 0 and a.max() <= 1
        assert np.array_equal(a, b)
        assert not np.array_equal(a, generate(m, 1, 7, mode, seed=4))
    t = generate(m, 0, 5, "prior", seed=1, post_threshold=0.6)
    assert set(np.unique(t[t < 0.6])) <= {0.0}


def _smooth_images(rng, n, offset):
    base = rng.standard_normal((n, 1, 8, 8)).astype(np.float32)
    x = torch.nn.functional.interpolate(torch.as_tensor(base), size=(128, 128), mode="bilinear")
    return (torch.sigmoid(x + offset).flatten(1)).numpy()


def test_memorization_audit():
    from generator_v3.audit import memorization_audit
    rng = np.random.default_rng(0)
    Xtr = np.concatenate([_smooth_images(rng, 300, 0.0), _smooth_images(rng, 300, 0.5)])
    ytr = np.repeat([0, 1], 300)
    Xva = np.concatenate([_smooth_images(rng, 200, 0.0), _smooth_images(rng, 200, 0.5)])
    yva = np.repeat([0, 1], 200)
    spk = np.repeat(np.arange(80), 5)
    p = dict(C.DEFAULTS["audit"], bootstrap_B=300, n_diversity=150)
    copies = {c: Xtr[ytr == c][:150] for c in (0, 1)}
    r = memorization_audit(copies, Xtr, ytr, Xva, yva, spk, p)
    assert r["near_copy_rate"] > 0.99 and r["r"] < 1e-6
    vals = {c: Xva[yva == c] for c in (0, 1)}
    r = memorization_audit(vals, Xtr, ytr, Xva, yva, spk, p)
    assert abs(r["near_copy_rate"] - 0.05) < 0.02
    lo, hi = r["near_copy_ci95"]
    assert lo <= 0.05 <= hi and abs(r["r"] - 1.0) < 1e-9


# ---------------------------------------------------------------------------------------------- entraînement
def test_early_stopping():
    from generator_v3.train import EarlyStopper
    curve = [10.0 - 0.1 * e for e in range(1, 51)] + [5.0 + 0.01 * e for e in range(1, 101)]  # minimum en 50
    curve[5] = -100.0  # avant l'époque 30 : ignoré
    es, stop_at = EarlyStopper(30, 20), None
    for e, v in enumerate(curve, start=1):
        _, stop = es.step(e, v)
        if stop:
            stop_at = e
            break
    assert es.best_epoch == 50 and stop_at == 70


def test_early_stopping_restores_best(tmp_path):
    """Intégration rapide (CPU) : le point de contrôle rendu est celui de la meilleure époque du journal."""
    import pandas as pd
    from generator_v3.api import load
    from generator_v3.train import train_run, validate
    params = copy.deepcopy(C.DEFAULTS)
    params["train"].update(max_epochs=6, early_stop_start=2, patience=2, batch_size=8, checkpoint_every=2)
    cfg = C.run_config("gap", "sigma", 0, params=params, pre_hash="fake")
    rng = np.random.default_rng(0)
    X = np.concatenate([_smooth_images(rng, 12, 0.0), _smooth_images(rng, 12, 0.5)])
    y = np.repeat([0, 1], 12)
    meta = pd.DataFrame({"speaker_id": [f"s{i // 3}" for i in range(24)], "recording_id": [f"r{i}" for i in range(24)]})
    data = {"pre_full_hash": "fake", "X_train": X[::2], "y_train": y[::2], "X_val": X[1::2], "y_val": y[1::2],
            "meta_train": meta.iloc[::2], "meta_val": meta.iloc[1::2].reset_index(drop=True), "counts": {}}
    s = train_run(cfg, data=data, out_root=tmp_path, device="cpu", verbose=False)
    log = pd.read_csv(tmp_path / "runs" / C.run_name(cfg) / "log.csv")
    elig = log[log.epoch >= 2]
    assert s["best_epoch"] == int(elig.loc[elig.val_nelbo.idxmin(), "epoch"])
    m = load(tmp_path / "runs" / C.run_name(cfg) / "best.pt", device="cpu")
    v = validate(m, data["X_val"], data["y_val"], params["loss"], device="cpu")
    assert abs(v["val_nelbo"] - float(elig.val_nelbo.min())) < 1e-4
    assert train_run(cfg, data=data, out_root=tmp_path, device="cpu", verbose=False)["status"] == "done"


def test_config_hash_gate(tmp_path):
    from generator_v3.pipeline import train_final
    path = tmp_path / C.FROZEN_NAME
    C.write_json(C.make_frozen("tpool", "sigma_ms", "prior", 40, {}, pre_hash="ph"), path)
    assert C.load_frozen(path, pre_hash="ph")["E_star"] == 40
    fz = json.loads(path.read_text(encoding="utf-8"))
    fz["E_star"] = 41  # paramètre modifié sans recalcul du hash
    path.write_text(json.dumps(fz), encoding="utf-8")
    with pytest.raises(C.HashMismatch):
        C.load_frozen(path, pre_hash="ph")
    with pytest.raises(C.HashMismatch):
        train_final(0, out_root=tmp_path, frozen_path=path)
    cfg = C.run_config("gap", "l1", 1, pre_hash="ph")
    cfg["params"]["loss"]["sigma_c"] = 0.1
    with pytest.raises(C.HashMismatch):
        C.check_run_config(cfg)
