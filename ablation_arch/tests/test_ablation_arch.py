"""Tests de l'ablation d'architecture. Jeu factice ; CPU ; aucune fenêtre de test lue ; code gelé non modifié."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "code"):
    if (p / "generator_v3").exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ablation_arch import config as C  # noqa: E402
from ablation_arch import metrics as M  # noqa: E402
from ablation_arch import stats as S  # noqa: E402
from ablation_arch.variants import AblBlock, build_model, patched_model  # noqa: E402
from generator_v3.config import check_run_config  # noqa: E402
from generator_v3.legacy_model import FiLMResBlock  # noqa: E402
from generator_v3.model import CBVAEv3, count_params  # noqa: E402

EXPECTED_FULL_PARAMS = 3_484_721   # valeur publiée du modèle gelé


# ---------------------------------------------------------------------------------------------- variantes
def test_full_is_original_model():
    torch.manual_seed(0)
    a = build_model("full")
    torch.manual_seed(0)
    b = CBVAEv3("tpool")
    assert type(a) is CBVAEv3 and count_params(a)["total"] == EXPECTED_FULL_PARAMS
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)
    assert type(build_model("nograd")) is CBVAEv3


@pytest.mark.parametrize("arm", C.ALL_ARMS)
def test_arms_forward(arm):
    torch.manual_seed(1)
    m = build_model(arm).eval()
    x, y = torch.rand(4, 16384), torch.tensor([0, 1, 0, 1])
    r, mu, lv, z = m(x, y)
    assert r.shape == (4, 16384) and mu.shape == (4, 64) and torch.isfinite(r).all()
    assert m.encoder.kl_loss().ndim == 0          # couche bayésienne présente dans tous les bras
    kinds = [type(t).__name__ for t in m.modules()]
    spec = C.ABL_PARAMS["arms"][arm]
    assert ("FiLM" in kinds) == spec["film"]
    assert ("ConvTranspose2d" in kinds) == (spec["up"] == "transpose")


def test_nofilm_uses_label():
    """Sans FiLM, le label entre par concaténation : changer c change la sortie (et l'encodage)."""
    torch.manual_seed(2)
    m = build_model("nofilm").eval()
    z = torch.randn(3, 64)
    assert not torch.allclose(m.decoder(z, torch.zeros(3, dtype=torch.long)), m.decoder(z, torch.ones(3, dtype=torch.long)))
    x = torch.rand(3, 16384)
    assert not torch.allclose(m.encoder(x, torch.zeros(3, dtype=torch.long))[0], m.encoder(x, torch.ones(3, dtype=torch.long))[0])


def test_ablblock_matches_filmresblock():
    """Avec FiLM, raccourci et `nearest`, `AblBlock` calcule exactement `FiLMResBlock` (mêmes poids)."""
    for kw in ({"downsample": True}, {"upsample": True}):
        torch.manual_seed(3)
        ref = FiLMResBlock(8, 16, 64, **kw).eval()
        blk = AblBlock(8, 16, 64, **kw).eval()
        blk.load_state_dict(ref.state_dict())
        x, c = torch.randn(2, 8, 16, 16), torch.randn(2, 64)
        assert torch.allclose(ref(x, c), blk(x, c), atol=1e-6)


def test_nores_has_no_shortcut():
    blk = AblBlock(8, 16, 64, upsample=True, residual=False)
    assert not hasattr(blk, "shortcut")
    x, c = torch.randn(2, 8, 8, 8), torch.randn(2, 64)
    assert blk(x, c).shape == (2, 16, 16, 16)
    t = AblBlock(8, 16, 64, upsample=True, up="transpose")
    assert t(x, c).shape == (2, 16, 16, 16)


def test_patch_restores():
    import generator_v3.api as A
    import generator_v3.train as T
    before = (T.CBVAEv3, A.CBVAEv3)
    with patched_model("nonn"):
        assert "ConvTranspose2d" in [type(t).__name__ for t in T.CBVAEv3("tpool").modules()]
    assert (T.CBVAEv3, A.CBVAEv3) == before
    with pytest.raises(RuntimeError):
        with patched_model("nores"):
            raise RuntimeError("x")
    assert (T.CBVAEv3, A.CBVAEv3) == before


# ---------------------------------------------------------------------------------------------- configuration et gel
def test_arm_config():
    from ablation_arch.train import arm_config
    seen = set()
    for a in C.ALL_ARMS:
        for k in C.FOLDS:
            cfg = arm_config(a, k, "p" * 64)
            check_run_config(cfg)
            assert cfg["split_seed"] == k and cfg["purpose"] == "ablation" and cfg["ablation_arch"]["arm"] == a
            assert cfg["params"]["loss"]["grad_weight"] == C.ABL_PARAMS["arms"][a]["grad_weight"]
            seen.add(cfg["config_hash"])
    assert len(seen) == len(C.ALL_ARMS) * len(C.FOLDS)
    from generator_v3.config import DEFAULTS
    assert DEFAULTS["loss"]["grad_weight"] == 1.0          # DEFAULTS du générateur gelé non modifiés


def test_freeze(tmp_path, monkeypatch):
    gate = {"preprocess_full_hash": "a", "frozen_hash": "b", "amendments": {}, "cbvae_core_sha256": "c"}
    C.write_freeze(gate, "f", tmp_path)
    assert C.check_freeze(tmp_path)["abl_params_hash"] == C.abl_params_hash()
    C.write_freeze(gate, "f", tmp_path)               # idempotent
    with pytest.raises(C.AblError):
        C.write_freeze(gate, "autre", tmp_path)       # jamais réécrit
    p2 = copy.deepcopy(C.ABL_PARAMS)
    p2["bootstrap"]["B"] = 10
    monkeypatch.setattr(C, "ABL_PARAMS", p2)
    with pytest.raises(C.AblError):
        C.check_freeze(tmp_path)


def test_protected_paths_exist():
    from ablation_arch.pipeline import protected_paths
    p = protected_paths()
    for k in ("preprocess_v3", "generator_v3", "downstream_v3", "downstream_v3_cv", "cbvae_core.py"):
        assert p[k].exists()


# ---------------------------------------------------------------------------------------------- mesures
def test_checkerboard_detects_pattern():
    rng = np.random.default_rng(0)
    smooth = np.clip(0.5 + 0.1 * rng.standard_normal((4, 128, 128)), 0, 1)
    ii, jj = np.meshgrid(np.arange(128), np.arange(128), indexing="ij")
    cb = smooth + 0.2 * ((ii + jj) % 2)
    n0, d0 = M.checkerboard_parts(smooth)
    n1, d1 = M.checkerboard_parts(cb)
    assert (n1 / d1).mean() > 5 * (n0 / d0).mean()


def test_sharpness_matches_audit():
    from generator_v3.audit import sharpness
    X = np.random.default_rng(1).random((5, 16384))
    assert np.isclose(M.per_image_sharpness(X).mean(), sharpness(X))


def test_auc_and_corr():
    assert M.auc_mw([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert M.auc_mw([0.5, 0.5], [0, 1]) == 0.5
    assert np.isnan(M.auc_mw([0.1, 0.2], [1, 1]))
    r, rho = M.corr_ratio([1, 2, 3], [2, 4, 6])
    assert np.isclose(r, 1) and np.isclose(rho, 0.5)


def _fake_stats(rng, shift=0.0, n=30, nv=12):
    st = {"val_nelbo": rng.normal(1 + shift, 0.1, nv), "val_mse": rng.random(nv), "val_ssim": rng.random(nv),
          "gen_sharp": {c: rng.random(n) + shift for c in (0, 1)},
          "gen_cb_num": {c: rng.random(n) for c in (0, 1)}, "gen_cb_den": {c: 10 + rng.random(n) for c in (0, 1)},
          "gen_prof": {c: rng.random((n, 128)) + c * np.linspace(0, 1, 128) for c in (0, 1)},
          "swap_diff": rng.random((n, 128)) * 0.1 + np.linspace(0, 1, 128) * (1 - shift),
          "tstr_prob": rng.random(nv), "lpips": {c: rng.random(5) for c in (0, 1)}}
    return st


def _fake_real(rng, nv=12):
    return {"val_y": np.repeat([0, 1], nv // 2), "val_spk": np.repeat([f"s{i}" for i in range(4)], nv // 4),
            "val_sharp": rng.random(nv) + 0.5, "val_cb_num": rng.random(nv), "val_cb_den": 10 + rng.random(nv),
            "delta_real": np.linspace(0, 1, 128)}


def test_metrics_from_and_draw():
    rng = np.random.default_rng(3)
    st, real = _fake_stats(rng), _fake_real(rng)
    m = M.metrics_from(st, real)
    assert set(C.SECONDARY) <= set(m)
    d = S.draw(real, st, np.random.default_rng(0))
    mb = M.metrics_from(st, real, d["wi"], d["g"], d["sw"], d["lp"], d["grp"])
    assert set(mb) == set(m) and len(np.unique(d["grp"])) == len(np.unique(real["val_spk"]))


def test_decide_rule():
    f = {str(k): 0.1 for k in range(5)}
    assert S.decide(f, [0.02, 0.2], ">0") == "soutenu"
    assert S.decide(f, [-0.01, 0.2], ">0") == "non soutenu"
    f2 = {"0": 0.1, "1": 0.1, "2": 0.1, "3": -0.1, "4": -0.1}
    assert S.decide(f2, [0.01, 0.2], ">0") == "non soutenu"      # 3 plis sur 5 seulement
    assert S.decide({"0": -0.1, "1": -0.2, "2": -0.1, "3": -0.3}, [-0.3, -0.05], "<0") == "soutenu"
    assert S.decide({"0": 0.1, "1": 0.1, "2": 0.1}, [0.05, 0.2], ">0") == "non évaluable"


def test_run_stats_on_fake(tmp_path):
    rng = np.random.default_rng(4)
    for k in C.FOLDS:
        real = _fake_real(rng)
        M.save_real(real, k, tmp_path)
        M.save_stats(_fake_stats(rng), k, "full", tmp_path)
        M.save_stats(_fake_stats(rng, shift=0.5), k, "nofilm", tmp_path)
    res = S.run_stats(out_root=tmp_path, B=100)
    d = res["decisions"]["nofilm"]
    assert d["metric"] == "swap_r" and d["n_folds"] == 5 and d["decision"] in ("soutenu", "non soutenu")
    assert res["contrasts"]["nofilm"]["val_nelbo"]["diff_mean"] < 0     # nofilm décalé de +0,5


# ---------------------------------------------------------------------------------------------- aucune fenêtre de test
def test_no_test_speakers(tmp_path):
    from downstream_v3_cv.data import FakeCVSource
    from downstream_v3_cv.folds import make_folds
    rec = FakeCVSource.recordings(15)
    folds = {str(k): v for k, v in make_folds(rec).items()}
    for k in (0, 3):
        src = FakeCVSource(k, folds, n_per_class=15)
        real = M.real_stats(src)
        d = real["data"]
        used = set(d["meta_train"].speaker_id) | set(d["meta_val"].speaker_id)
        assert not used & set(src.test_speakers)
        assert set(real["val_spk"]) == set(folds[str(k)]["val"])
        with pytest.raises(Exception):
            src.test_windows()
