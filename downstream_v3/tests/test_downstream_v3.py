"""Tests de l'expérience en aval v3 (§4). Jeu factice ; aucun GPU ; aucune fenêtre de test réelle n'est lue."""
import inspect
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from downstream_v3 import config as CF  # noqa: E402
from downstream_v3 import metrics as M  # noqa: E402
from downstream_v3 import scenarios as SC  # noqa: E402
from downstream_v3.data import FakeSource, TestAccessError  # noqa: E402

PROTECTED_AT_START = CF.protected_hashes()


# ---------------------------------------------------------------------------------------------- portes de hachage
def test_hash_gate():
    real = (ROOT / "generator_v3_out" / "generator_v3_config.json").exists()
    if real:
        g = CF.hash_gate()
        assert g["frozen_hash"].startswith(CF.EXPECTED_FROZEN_PREFIX)
    fz = {"frozen_hash": CF.EXPECTED_FROZEN_PREFIX + "x", "amendments": dict(CF.EXPECTED_AMENDMENTS), "arch": "tpool",
          "loss": "l1", "mode": "prior", "E_star": 112}
    ok = dict(pre_hash=CF.EXPECTED_PRE_HASH, frozen=fz, cbvae_sha=CF.CBVAE_CORE_SHA256)
    CF.hash_gate(**ok)
    for bad in ({"pre_hash": "0" * 64}, {"frozen": {**fz, "frozen_hash": "deadbeef"}},
                {"frozen": {**fz, "amendments": {**fz["amendments"], "A3": "x"}}}, {"frozen": {**fz, "mode": "interp"}},
                {"cbvae_sha": "1" * 64}):
        with pytest.raises(CF.HashGateError):
            CF.hash_gate(**{**ok, **bad})


# ---------------------------------------------------------------------------------------------- splits
@pytest.mark.parametrize("split", [0, 1, 2, 3])
def test_split_disjoint(split):
    if not (ROOT / "spectrogram_v3" / "manifest_v3.csv").exists():
        pytest.skip("données réelles absentes")
    import json
    from downstream_v3.data import RealSource
    s = RealSource(split)
    a, b, c = set(s.train70_speakers), set(s.val_speakers), set(s.test_speakers)
    assert len(a) == 70 and len(b) == 10 and len(c) == 20 and not (a & b or a & c or b & c)
    sp = json.loads((ROOT / "spectrogram_v3" / "splits_v3.json").read_text(encoding="utf-8"))["splits"][str(split)]
    assert sorted(s.rec_test.recording_id) == sorted(sp["test"])          # test = celui du générateur (preprocess_v3)
    from generator_v3.data import load_vae_data
    d = load_vae_data(split, "ablation")
    assert sorted(set(d["meta_val"].speaker_id)) == s.val_speakers
    assert set(d["meta_train"].speaker_id) == a


def test_no_cross_split_objects():
    import cbvae_core as cc
    import torch
    m = torch.nn.Linear(2, 2)
    cc.register_split_model(m, 0)
    with pytest.raises(AssertionError):
        cc.register_split_model(m, 1)
    s0, s1 = FakeSource(0), FakeSource(1)
    d = s0.vae_data()
    assert set(d["meta_train"].speaker_id) <= set(s0.train70_speakers)
    with pytest.raises(TestAccessError):
        s0.assert_only(s1.test_speakers + s0.test_speakers, s0.train70_speakers, "x")
    src = inspect.getsource(__import__("downstream_v3.d2_pools", fromlist=["x"]).run_D2)
    assert "register_split_model(selector" in src and "register_split_model(evaluator" in src and "register_split_model(model" in src
    from downstream_v3.d0_generators import v70_config
    assert v70_config(2, "synthetic")["split_seed"] == 2


def test_no_test_before_D8():
    s = FakeSource(0)
    with pytest.raises(TestAccessError):
        s.test_windows()

    class Bad:
        phase = "D4"
    with pytest.raises(TestAccessError):
        s.unlock_test(Bad())
    for f in ("vae_data", "classifier_data", "cv_data"):
        d = getattr(s, f)()
        for k, v in d.items():
            if isinstance(v, pd.DataFrame):
                assert not set(v.speaker_id) & set(s.test_speakers), (f, k)
    with pytest.raises(TestAccessError):
        s._eval_windows(list(s.rec_test.recording_id))
    with pytest.raises(TestAccessError):
        s.waveform_windows(pd.DataFrame({"recording_id": s.rec_test.recording_id[:1], "speaker_id": s.rec_test.speaker_id[:1],
                                         "start_frame": [0]}))
    pkg = ROOT / "downstream_v3"
    for f in pkg.glob("*.py"):
        txt = f.read_text(encoding="utf-8")
        for m in re.finditer(r"\.test_windows\(", txt):
            assert f.name == "units.py", f.name
    src = (pkg / "units.py").read_text(encoding="utf-8")
    assert src.index("write_freeze(out_root)") < src.index("src.unlock_test(") < src.index("src.test_windows(")
    for f in ("vae_data", "classifier_data", "cv_data", "build_windows(self.split, \"test\""):
        assert "build_windows(self.split, \"test\"" not in (pkg / "data.py").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------- portes G0, G1
def test_G0_rule():
    ok = {0: "ok", 1: "ok", 2: "ok", 3: "rejeté"}
    assert M.gate_G0(ok, {0: 0.05, 1: 0.06, 2: 0.04, 3: 0.20})["passed"]           # 3 sur 4, moyenne 0,0875
    assert not M.gate_G0(ok, {0: 0.10, 1: 0.10, 2: 0.10, 3: 0.40})["passed"]        # moyenne 0,175
    assert not M.gate_G0({0: "ok", 1: "ok", 2: "rejeté", 3: "rejeté"}, {0: .01, 1: .01, 2: .2, 3: .2})["passed"]
    r = M.gate_G0({0: "ok", 1: "ok", 2: "ok", 3: "non_apparié"}, {0: .05, 1: .05, 2: .05, 3: None})
    assert r["passed"] and r["mean_nc_star_defined"] == pytest.approx(0.05)
    assert not M.gate_G0({0: "ok", 1: "ok", 2: "ok"}, {0: .05, 1: .05, 2: .05})["passed"]   # 4 splits exigés


def test_G1_rule():
    base = {"light_cnn": 0.70, "floor_duration": 0.60, "floor_level": 0.64}
    assert M.gate_G1(base)["passed"] and M.gate_G1(base)["margin"] == pytest.approx(0.06)
    assert not M.gate_G1({**base, "floor_level": 0.66})["passed"]
    assert M.gate_G1({**base, "floor_level": 0.65})["passed"]          # marge exactement 0,05 atteinte


# ---------------------------------------------------------------------------------------------- scénarios
def test_scenario_sizes():
    rng = np.random.default_rng(0)
    Xr, yr = rng.uniform(0, 1, (10, 16384)).astype(np.float32), np.arange(10) % 2
    syn = {n: (rng.uniform(0, 1, (6, 16384)).astype(np.float32), np.repeat([0, 1], 3)) for n in
           ["recon", "util"] + [f"random_s{k}" for k in range(5)]}
    exp = SC.expected_sizes(10, 3)
    for sc in CF.SCENARIOS:
        X, y, s = SC.build(sc, Xr, yr, syn.__getitem__, 42, 0)
        assert len(X) == exp[sc] == len(y), sc
        if sc.startswith("S6"):
            assert s.all()
    X5, _, s5 = SC.build("S5", Xr, yr, syn.__getitem__, 42, 0)
    X1, _, _ = SC.build("S1", Xr, yr, syn.__getitem__, 42, 0)
    assert np.array_equal(X5[:len(X1)], X1) and s5.sum() == 6
    assert SC.expected_sizes(1050)["S4"] == 2050 and SC.expected_sizes(1050)["S1"] == 5250


def test_random_variant_mapping():
    assert [SC.random_variant(k) for k in range(3)] == ["random_s0", "random_s1", "random_s2"]
    from downstream_v3.units import unit_list
    u = [x for x in unit_list(0) if x[1] == "S2" and x[2] == "light_cnn"]
    assert [x[3] for x in u] == [42, 43, 44]
    seen = []
    SC.build("S2", np.zeros((2, 16384), np.float32), np.array([0, 1]), lambda n: (seen.append(n) or (np.zeros((2, 16384), np.float32), np.array([0, 1]))), 43, 1)
    assert seen == ["random_s1"]


# ---------------------------------------------------------------------------------------------- sélection v2.1
def _fake_pool(cls, n=40, seed=0):
    rng = np.random.default_rng(seed + cls)
    p = {"x": rng.uniform(0, 1, (n, 16384)).astype(np.float32), "z": rng.standard_normal((n, 8)).astype(np.float32),
         "cls": np.full(n, cls)}
    for t in ("psnr", "ssim", "ssim_ms", "conf_sel", "conf_eval", "lpips_cross", "maha_score", "nn_score", "nn_dist"):
        p[t] = rng.uniform(0, 1, n).astype(np.float32)
    p["ssim_ms"] = (p["ssim"] + 0.01 * rng.standard_normal(n)).astype(np.float32)
    return p


def test_selection_unchanged():
    import cbvae_core as cc
    assert CF.file_sha256(ROOT / "cbvae_core.py") == CF.CBVAE_CORE_SHA256
    from downstream_v3.d2_pools import selh_rules
    pools = {c: _fake_pool(c) for c in (0, 1)}
    rules = selh_rules(cc, pools, {"SELECTOR_VALID": False})
    v1, _ = cc.build_variants(pools, k=10, seed=5000, rules=rules)
    v2, _ = cc.build_variants(pools, k=10, seed=5000, rules=rules)
    for name in ("recon", "util", "random_s0", "first500"):
        for c in (0, 1):
            assert np.array_equal(v1["main"][name][c][0], v2["main"][name][c][0])
    s = cc.compute_scores(pools[0], w_recon=rules["w_recon"], w_util=rules["w_util"], conf_mode="off")
    ref, _ = cc.select_topk_with_diversity(s["util"], pools[0]["z"], 10, rules["eps"][0])
    assert np.array_equal(ref, v1["main"]["util"][0][0])
    assert np.array_equal(np.sort(cc.random_permutation(40, 5000, 0, 0)[:10]), v1["main"]["random_s0"][0][0])
    assert rules["eps"][0] == pytest.approx(np.percentile(cc.cosine_nn_distances(pools[0]["z"]), 5))


def test_active_terms_reported(tmp_path):
    import cbvae_core as cc
    from downstream_v3.d2_pools import selh_rules
    from downstream_v3.report import write_report
    pools = {c: _fake_pool(c) for c in (0, 1)}
    r = selh_rules(cc, pools, {"SELECTOR_VALID": False})
    assert r["drop_ssim_ms"] and r["conf_off"]
    assert set(r["active_terms"]["recon"]) == {"psnr", "ssim"} and set(r["active_terms"]["util"]) == {"lpips", "real"}
    assert "diagnostique" in r["active_terms"]["note"]
    r2 = selh_rules(cc, pools, {"SELECTOR_VALID": True})
    assert "conf" in r2["active_terms"]["util"] and r2["active_terms"]["note"] is None
    for s, rr in ((0, r), (1, r2)):
        CF.write_json({"rules": rr, "validity": {"SELECTOR_VALID": rr is r2, "balanced_accuracy_oof": .6, "ci95_low": .5,
                                                 "ci95_high": .7}, "counters": {0: {"n_rejected_std": 0, "n_rejected_mse": 0}}},
                      tmp_path / "pools" / f"split{s}" / "selection.json")
    txt = write_report([0, 1], tmp_path).read_text(encoding="utf-8")
    assert "split 0" in txt and "split 1" in txt and "`util` = {'lpips': 0.5, 'real': 0.5}" in txt
    assert "pas « diagnostique »" in txt


# ---------------------------------------------------------------------------------------------- agrégation, métriques
def test_aggregation_levels():
    meta = pd.DataFrame({"recording_id": ["a1", "a1", "a1", "a2", "b1", "b1"], "speaker_id": ["a", "a", "a", "a", "b", "b"],
                         "label": [1, 1, 1, 1, 0, 0]})
    p = np.array([0.9, 0.6, 0.3, 0.2, 0.1, 0.3])
    r = M.to_recording(meta, p)
    assert r.set_index("recording_id").prob.to_dict() == pytest.approx({"a1": 0.6, "a2": 0.2, "b1": 0.2})
    s = M.to_speaker(meta, p).set_index("speaker_id").prob
    assert s["a"] == pytest.approx(0.4) and s["b"] == pytest.approx(0.2)   # moyenne des enregistrements, pas des fenêtres
    f = M.to_speaker(meta, p)
    assert M.seed_average([f, f.assign(prob=f.prob + 0.2)]).prob.tolist() == pytest.approx([0.5, 0.3])


def test_metrics_vs_sklearn():
    from sklearn.metrics import balanced_accuracy_score, brier_score_loss, f1_score, recall_score, roc_auc_score
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 50); p = np.clip(0.3 * y + rng.uniform(0, 0.7, 50), 0, 1)
    m = M.binary_metrics(y, p)
    pred = (p >= 0.5).astype(int)
    assert m["auc"] == pytest.approx(roc_auc_score(y, p))
    assert m["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y, pred))
    assert m["sensitivity"] == pytest.approx(recall_score(y, pred, pos_label=1))
    assert m["specificity"] == pytest.approx(recall_score(y, pred, pos_label=0))
    assert m["f1_pd"] == pytest.approx(f1_score(y, pred)) and m["macro_f1"] == pytest.approx(f1_score(y, pred, average="macro"))
    assert m["brier"] == pytest.approx(brier_score_loss(y, p))


def test_bootstrap_by_speaker():
    spk = [f"s{i}" for i in range(12)]
    rng = np.random.default_rng(0)

    def frame(ids, shift=0.0):
        y = np.array([int(i[1:]) % 2 for i in ids])
        return pd.DataFrame({"speaker_id": ids, "label": y, "prob": np.clip(0.4 * y + rng.uniform(0, .6, len(ids)) + shift, 0, 1)})
    sc = {"A": {0: frame(spk[:6]), 1: frame(spk[4:10])}}
    sc["B"] = {k: v.copy() for k, v in sc["A"].items()}
    b = M.bootstrap_auc(sc, spk, B=300, seed=4243)
    assert b["n_valid"] + b["n_degenerate"] == 300 and b["n_speakers"] == 12
    assert np.allclose(b["samples"]["A"], b["samples"]["B"])              # appariement : mêmes rééchantillons
    c = M.contrast(b, "A", "B", {"A": 0.7, "B": 0.7})
    assert c["ci95"] == [0.0, 0.0] and c["verdict"] == "aucun gain détecté"
    b2 = M.bootstrap_auc(sc, spk, B=300, seed=4243)
    assert np.array_equal(b["samples"]["A"], b2["samples"]["A"])
    tiny = {"A": {0: frame(spk[:2])}}                                    # 2 locuteurs : beaucoup de rééchantillons à classe unique
    assert M.bootstrap_auc(tiny, spk, B=200, seed=1)["n_degenerate"] > 0


def test_thresholds_fixed():
    P = CF.PARAMS
    assert P["metrics"]["threshold"] == 0.5 and P["gate_G1"]["min_margin_auc"] == 0.05
    assert P["gate_G0"] == {"min_ok_splits": 3, "n_splits": 4, "max_mean_nc_star": 0.15}
    assert P["scenarios"]["N_per_class"] == 500 and P["pool"]["n_selected_per_class"] == 500
    assert P["pool"]["n_candidates_per_class"] == 3000 and P["bootstrap"] == {"B": 2000, "seed": 4243, "unit": "locuteurs uniques (100)"}
    from generator_v3.audit import A1_PARAMS
    assert (A1_PARAMS["max_near_copy"], A1_PARAMS["min_sharp_ratio"]) == (0.15, 0.85)
    assert P["metrics"]["primary_contrast"] == ["S4", "S1"] and P["metrics"]["primary_classifier"] == "light_cnn"
    assert CF.CLASSIFIERS == ("light_cnn", "cdil_cnn", "logreg_stats")


# ---------------------------------------------------------------------------------------------- reprise, déterminisme
def _unit_env(tmp_path):
    from downstream_v3 import units as U
    s = FakeSource(0)
    rng = np.random.default_rng(3)
    syn = {n: (rng.uniform(0, 1, (8, 16384)).astype(np.float32), np.repeat([0, 1], 4)) for n in
           ["recon", "util"] + [f"random_s{k}" for k in range(5)]}
    return U, s, syn.__getitem__


def test_resume(tmp_path, monkeypatch):
    U, s, synth = _unit_env(tmp_path)
    u = ("primary", "S4", "light_cnn", 42)
    r1 = U.train_unit(s, u, {}, synth, tmp_path, tiny=True, max_epochs=1, verbose=False)
    from downstream_v3 import classifiers as C
    monkeypatch.setattr(C, "train_cnn", lambda *a, **k: (_ for _ in ()).throw(AssertionError("recalcul")))
    r2 = U.train_unit(s, u, {}, synth, tmp_path, tiny=True, max_epochs=1, verbose=False)
    assert r1 == r2


def test_determinism(tmp_path):
    U, s, synth = _unit_env(tmp_path)
    for u in (("primary", "S1", "light_cnn", 43), ("primary", "S2", "logreg_stats", 44)):
        a = U.train_unit(s, u, {}, synth, tmp_path / "a", tiny=True, max_epochs=1, verbose=False)
        b = U.train_unit(s, u, {}, synth, tmp_path / "b", tiny=True, max_epochs=1, verbose=False)
        pa = np.load(U.unit_dir(0, *u, out_root=tmp_path / "a") / "val_pred.npz")["prob"]
        pb = np.load(U.unit_dir(0, *u, out_root=tmp_path / "b") / "val_pred.npz")["prob"]
        assert a["unit_hash"] == b["unit_hash"] and np.array_equal(pa, pb)
    X1, _ = SC.classic_copies(np.ones((3, 16384), np.float32) * 0.5, [0, 1, 0], 42)
    X2, _ = SC.classic_copies(np.ones((3, 16384), np.float32) * 0.5, [0, 1, 0], 42)
    assert np.array_equal(X1, X2)


def test_no_retraining_of_frozen():
    """Les générateurs d'origine (runs_cyc/), les amendements et le code antérieur sont intacts."""
    assert CF.protected_hashes() == PROTECTED_AT_START
    assert set(CF.protected_paths()) >= {"gen_out/runs_cyc", "gen_out/amendA3", "code/generator_v3", "code/cbvae_core.py"}
    src = inspect.getsource(__import__("downstream_v3.d0_generators", fromlist=["x"]))
    assert "generators_v70" in src and "final_split" not in src.split('"""', 2)[2].replace("final_split*`", "")
