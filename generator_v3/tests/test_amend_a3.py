"""Tests de l'amendement A3 (§4 de l'addendum) : règle d'agrégation de l'étape C, gel, rapports complets,
figures déterministes, aucun entraînement, fichiers protégés intacts. Données synthétiques minuscules."""
import inspect
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from generator_v3 import amend_a3 as A3  # noqa: E402
from generator_v3 import cycle as CY  # noqa: E402
from generator_v3.config import DEFAULTS, FROZEN_NAME, MODES, sha256_json  # noqa: E402

AM = {"A1": "a1_synthetique", "A2": "a2_synthetique"}


# ---------------------------------------------------------------------------------------------- outils
def rec(seed=42, epoch=112, cyc=3, interp=("rejeté", 0.5), prior=("ok", 0.05), checks=None):
    def mode(st, nc):
        return {"status_A1": st, "nc_star": nc, "nc_star_ci95": None if nc is None else [nc - 0.01, nc + 0.1],
                "eligible": st == "ok", "near_copy_ok": st == "ok", "fragile_A1": False, "nc_orig": 0.9}
    return {"run": f"tpool_l1_s{seed}", "arch": "tpool", "loss": "l1", "seed": seed, "best_epoch": epoch,
            "selected_cycle": cyc, "checks": checks or {"no_nan": True, "au": True, "floor": True},
            "modes": {"interp": mode(*interp), "prior": mode(*prior)}}


def three(**kw):
    return [rec(seed=s, **{k: (v[i] if isinstance(v, list) else v) for k, v in kw.items()})
            for i, s in enumerate((42, 43, 44))]


def _data(n_train=12, n_val=16, seed=0):
    import pandas as pd
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (n_train + n_val, 128 * 128)).astype(np.float32)
    y = np.arange(n_train + n_val) % 2
    return {"X_train": X[:n_train], "y_train": y[:n_train], "X_val": X[n_train:], "y_val": y[n_train:],
            "meta_val": pd.DataFrame({"speaker_id": [f"spk{i // 2}" for i in range(n_val)]}),
            "pre_full_hash": "synthetic", "counts": {}}


@pytest.fixture(scope="module")
def synth_run(tmp_path_factory):
    """Run `runs_cyc/` synthétique (2 époques) + audits factices cohérents avec best.pt."""
    from generator_v3.amend_a1 import file_sha256
    from generator_v3.train import train_run_cycle_end
    root = tmp_path_factory.mktemp("a3")
    cfg = CY.run_config_cyc("gap", "l1", 42, AM, pre_hash="synthetic")
    data = _data()
    s = train_run_cycle_end(cfg, data=data, runs_dir=root / "runs_cyc", device="cpu", max_epochs=2, verbose=False)
    d = root / "runs_cyc" / s["run"]
    assert (d / "run_config.json").exists()
    a = {"config_hash": cfg["config_hash"],
         "modes": {m: {"r": 0.7 + i / 10, "diversity_ratio": 0.5 + i / 10, "median_d_gen": 2.0, "median_d_val": 3.0,
                       "near_copy_rate": 0.9} for i, m in enumerate(MODES)}}
    (d / f"audit_{d.name}.json").write_text(json.dumps(a), encoding="utf-8")
    na = {"config_hash": cfg["config_hash"], "ckpt_sha256": file_sha256(d / "best.pt"),
          "modes": {m: {"r_orig": a["modes"][m]["r"], "nc_star": 0.05, "nc_star_ci95": [0.01, 0.2], "status": "ok",
                        "fragile": True, "finite": True, "sharpness_gen": 0.01, "nc_orig": 0.9} for m in MODES}}
    (d / f"audit_null_{d.name}.json").write_text(json.dumps(na), encoding="utf-8")
    return {"root": root, "dir": d, "cfg": cfg, "data": data, "summary": s}


# ---------------------------------------------------------------------------------------------- règle C
def test_C_rule_all_ok():
    r = A3.decide_stage_C(three(interp=("rejeté", 0.5), prior=("ok", 0.05)))
    assert r["modes"]["prior"]["eligible"] and not r["modes"]["interp"]["eligible"]
    assert r["winner"]["mode"] == "prior"


def test_C_rule_two_of_three():
    e = A3.mode_eligibility(three(prior=[("ok", 0.05), ("ok", 0.10), ("rejeté", 0.20)]), "prior")
    assert e["eligible"] and e["n_ok"] == 2 and abs(e["mean_nc_star"] - 0.35 / 3) < 1e-12
    e = A3.mode_eligibility(three(prior=[("ok", 0.10), ("ok", 0.14), ("rejeté", 0.40)]), "prior")
    assert not e["eligible"] and e["mean_nc_star"] > 0.15


def test_C_rule_one_ok():
    e = A3.mode_eligibility(three(prior=[("ok", 0.01), ("rejeté", 0.16), ("rejeté", 0.16)]), "prior")
    assert e["n_ok"] == 1 and not e["eligible"]


def test_C_non_apparie():
    e = A3.mode_eligibility(three(prior=[("ok", 0.05), ("ok", 0.06), ("non_apparié", None)]), "prior")
    assert e["n_ok"] == 2 and e["n_defined"] == 2 and e["eligible"] and abs(e["mean_nc_star"] - 0.055) < 1e-12
    e = A3.mode_eligibility(three(prior=[("ok", 0.05), ("non_informatif", None), ("non_apparié", None)]), "prior")
    assert e["n_defined"] == 1 and not e["eligible"]
    # un nc* présent sous un statut non_apparié n'entre pas dans la moyenne
    rs = three(prior=[("ok", 0.05), ("ok", 0.05), ("non_apparié", 0.9)])
    assert A3.mode_eligibility(rs, "prior")["nc_star_defined"] == [0.05, 0.05]


def test_C_mode_choice():
    r = A3.decide_stage_C(three(interp=("ok", 0.08), prior=("ok", 0.05)))
    assert r["winner"]["mode"] == "prior"
    r = A3.decide_stage_C(three(interp=("ok", 0.04), prior=("ok", 0.05)))
    assert r["winner"]["mode"] == "interp"
    r = A3.decide_stage_C(three(interp=("ok", 0.05), prior=("ok", 0.05)))
    assert r["winner"]["mode"] == "prior"  # égalité
    r = A3.decide_stage_C(three(interp=("ok", 0.05), prior=("non_apparié", None)))
    assert r["winner"]["mode"] == "interp"
    r = A3.decide_stage_C(three(interp=("rejeté", 0.5), prior=("rejeté", 0.3)))
    assert r["winner"] is None and r["E_star"] is None
    with pytest.raises(A3.A3Error):
        A3.freeze_config(r, Path("."), AM, "pre", [])


@pytest.mark.parametrize("bad", [{"no_nan": False, "au": True, "floor": True},
                                 {"no_nan": True, "au": False, "floor": True},
                                 {"no_nan": True, "au": True, "floor": False}])
def test_C_hard_checks_all_seeds(bad):
    rs = three()
    rs[2]["checks"] = bad
    r = A3.decide_stage_C(rs)
    assert r["winner"] is None and r["modes"] == {}


def test_Estar_median():
    assert A3.A3_RULE["plateau_ends"] == [38, 75, 112, 149]
    for eps, exp in (([112, 38, 75], 75), ([149, 149, 38], 149), ([112, 112, 112], 112)):
        r = A3.decide_stage_C(three(epoch=eps))
        assert r["E_star"] == exp and r["E_star"] in A3.A3_RULE["plateau_ends"]
        assert r["E_dispersion"]["E_min"] == min(eps) and r["E_dispersion"]["E_max"] == max(eps)


def test_no_freeze_when_stopped(tmp_path):
    rs = three(interp=("rejeté", 0.5), prior=("rejeté", 0.3))
    r = A3.decide_stage_C(rs)
    with pytest.raises(A3.A3Error):
        A3.freeze_config(r, tmp_path, AM, "pre", [])
    assert not (tmp_path / FROZEN_NAME).exists()
    dB = {"records": [rec()]}
    dry = A3.dryrun_C(dB, tmp_path / "amendA3" / "_dryrun")
    assert dry["dryrun"] and dry["winner"]["mode"] == "prior"
    assert not list(tmp_path.rglob(FROZEN_NAME))
    assert "freeze_config(" not in inspect.getsource(A3.dryrun_C).split('"""')[-1]
    ok = A3.decide_stage_C(three())
    with pytest.raises(A3.A3Error):
        A3.freeze_config(ok, tmp_path / "amendA3" / "_dryrun", AM, "pre", [])
    fz = A3.freeze_config(ok, tmp_path, {**AM, "A3": "a3"}, "pre", ["x"])
    assert fz["amendments"]["A3"] == "a3" and fz["protocol"] == "cycle_end_v1" and fz["E_star"] == 112
    assert fz["frozen_hash"] == sha256_json({k: v for k, v in fz.items() if k != "frozen_hash"})
    with pytest.raises(A3.A3Error):  # jamais réécrit
        A3.freeze_config(ok, tmp_path, {**AM, "A3": "a3"}, "pre", ["x"])


# ---------------------------------------------------------------------------------------------- rapports
def test_report_columns(synth_run, tmp_path):
    m = A3.run_metrics(synth_run["dir"], synth_run["data"], "synthetic", device="cpu")
    for k in ("val_mse", "val_psnr", "val_ssim", "val_kl", "val_au", "selected_cycle", "selected_epoch",
              "train_time_s"):
        assert k in m
    for md in MODES:
        assert {"r", "diversity_ratio", "nc_star", "status_A1"} <= set(m["modes"][md])
    rows = A3.metric_rows([m])
    assert len(rows) == len(MODES) and all(len(r) == len(A3.REPORT_COLUMNS) for r in rows)
    for c in ("r", "diversity_ratio", "PSNR (dB)", "SSIM", "MSE", "KL (nats)", "AU", "cycle / époque"):
        assert c in A3.REPORT_COLUMNS
    res = A3.decide_stage_C(three())
    p = A3.write_report_C(res, [m, m, m], tmp_path / "rC.md")
    txt = p.read_text(encoding="utf-8")
    assert "| r |" in txt and "diversity_ratio" in txt and "nc* moyen" in txt and "Décision pas à pas" in txt


def test_B_complete_recomputed_matches(synth_run):
    m = A3.run_metrics(synth_run["dir"], synth_run["data"], "synthetic", device="cpu")
    s = synth_run["summary"]
    r = {"val_mse": s["best"]["val_mse"], "val_kl": s["best"]["val_kl"], "val_au": s["best"]["val_au"],
         "selected_cycle": s["selected_cycle"], "best_epoch": s["selected_epoch"]}
    d = A3.check_recomputed(m, r)
    assert d["val_mse"] <= 1e-4 and d["val_kl_rel"] <= 1e-4 and d["val_au"] == 0
    with pytest.raises(A3.A3Error):
        A3.check_recomputed(m, {**r, "val_mse": r["val_mse"] + 1e-3})
    # contrôle contre le tableau du §1 : un point de contrôle qui ne correspond pas est refusé
    fake = {**m, "run": "tpool_l1_s42"}
    with pytest.raises(A3.A3Error):
        A3.check_table(fake)


# ---------------------------------------------------------------------------------------------- figures
def test_figures_deterministic(synth_run, tmp_path):
    from generator_v3.api import load
    data = synth_run["data"]
    a, b = A3.figure_draws(data), A3.figure_draws(data)
    assert a["val_idx"] == b["val_idx"] and all(np.array_equal(a["z_prior"][c], b["z_prior"][c]) for c in (0, 1))
    for c in (0, 1):  # 4 locuteurs différents, ordre de tirage (pas trié)
        assert len(set(a["val_speakers"][c])) == A3.N_FIG
    model = load(synth_run["dir"] / "best.pt", "cpu")
    p1, p2 = A3.sample_panels(model, data, a), A3.sample_panels(model, data, b)
    for c in (0, 1):
        for g in ("validation", "reconstruction", "prior", "interp"):
            assert np.array_equal(p1[c][g], p2[c][g])
    # mêmes z prior pour tous les modèles : sample_panels décode draws["z_prior"] tel quel
    from generator_v3.api import decode
    assert np.array_equal(p1[0]["prior"], decode(model, a["z_prior"][0], np.zeros(A3.N_FIG, int)))
    sharp = A3.plot_samples({"m1": p1, "m2": p2}, a, tmp_path / "samples.png")
    assert (tmp_path / "samples.png").exists() and "0/m1/prior" in sharp


def test_nn_pairs_labelled(synth_run, tmp_path):
    from generator_v3.api import load
    model = load(synth_run["dir"] / "best.pt", "cpu")
    p = A3.nn_pairs(model, synth_run["data"], n_per_class=10)
    q = A3.nn_pairs(model, synth_run["data"], n_per_class=10)
    for m in MODES:
        assert set(p[m]["groups"]) == {"au hasard", "les plus proches"}
        assert p[m]["groups"] == q[m]["groups"]
        close = p[m]["groups"]["les plus proches"]
        assert list(p[m]["d"][close]) == sorted(p[m]["d"])[:A3.N_NN]
        # plus proche voisin : même classe
        assert all(synth_run["data"]["y_train"][p[m]["nn"][i]] == p[m]["cls"][i] for i in close)
    A3.plot_nn_pairs(p, synth_run["data"]["X_train"], tmp_path / "nn.png", "synth")
    assert (tmp_path / "nn.png").exists()


# ---------------------------------------------------------------------------------------------- intégrité
def test_no_retraining(synth_run, monkeypatch):
    from generator_v3.amend_a1 import file_sha256
    from generator_v3.api import load
    sha = file_sha256(synth_run["dir"] / "best.pt")

    def boom(*a, **k):
        raise AssertionError("optimiseur créé")
    monkeypatch.setattr(torch.optim.Optimizer, "__init__", boom)
    A3.run_metrics(synth_run["dir"], synth_run["data"], "synthetic", device="cpu")
    model = load(synth_run["dir"] / "best.pt", "cpu")
    w = [p.detach().clone() for p in model.parameters()]
    A3.sample_panels(model, synth_run["data"], A3.figure_draws(synth_run["data"]))
    A3.nn_pairs(model, synth_run["data"], n_per_class=4)
    assert all(torch.equal(a, b) for a, b in zip(w, model.parameters()))
    assert file_sha256(synth_run["dir"] / "best.pt") == sha
    src = inspect.getsource(A3)
    for f in ("prepare", "run_metrics", "sample_panels", "nn_pairs", "dryrun_C", "decide_C_A3"):
        s = inspect.getsource(getattr(A3, f))
        assert "train_run" not in s and ".backward(" not in s and "optim" not in s, f
    assert "train_run_cycle_end" not in src  # l'entraînement de C passe par pipeline_a2.run_stage_cyc


def test_runs_untouched(synth_run, tmp_path, monkeypatch):
    """Enchaînement `prepare` complet sur une arborescence synthétique : fichiers protégés intacts, aucune
    configuration gelée, sorties dans amendA3/ seulement."""
    import shutil
    root = tmp_path / "out"
    shutil.copytree(synth_run["dir"], root / "runs_cyc" / synth_run["dir"].name)
    for rel, txt in (("runs/tpool_legacy_s42/summary.json", "{}"), ("amendA1/amendment_A1.json", "{}"),
                     ("amendA2/amendment_A2.json", "{}"), ("amendA2/decision_B_cyc.json", "{}"),
                     ("amendA2/ablation_report_B.md", "x"), ("decision_A.json", "{}"), ("ablation_report.md", "x")):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(txt, encoding="utf-8")
    before = A3.protected_hashes_A3(root)
    run = synth_run["dir"].name
    s = synth_run["summary"]
    r = {**rec(), "run": run, "val_mse": s["best"]["val_mse"], "val_kl": s["best"]["val_kl"],
         "val_au": s["best"]["val_au"], "selected_cycle": s["selected_cycle"], "best_epoch": s["selected_epoch"]}
    ctx = {"pre_hash": "synthetic", "amendments_all": {**AM, "A3": "a3_synthetique"}, "a3": {"sha256": "a3"},
           "decision_B": {"records": [r]}}
    monkeypatch.setattr(A3, "context_A3", lambda out_root, write=False: ctx)
    monkeypatch.setattr(A3, "B_RUNS", [run])
    monkeypatch.setattr(A3, "FIG_RUNS", [run, run])
    monkeypatch.setattr(A3, "NN_RUN", run)
    import generator_v3.data as D
    monkeypatch.setattr(D, "load_vae_data", lambda *a, **k: synth_run["data"])
    # run synthétique de 2 époques : sa « fin de cycle » (2) est ajoutée aux fins admises pour l'essai à blanc
    monkeypatch.setitem(A3.A3_RULE, "plateau_ends", A3.A3_RULE["plateau_ends"] + [s["selected_epoch"]])
    out = A3.prepare(root, n_nn_per_class=6, verbose=False)  # DEVICE = cpu ici
    assert A3.protected_hashes_A3(root) == before
    assert not list(root.rglob(FROZEN_NAME))
    for f in ("ablation_report_B_complete.md", "samples_B.png", "nn_pairs_B.png", "metrics_B_complete.json",
              "figures_B.json", "_dryrun/decision_C_dryrun.json", "_dryrun/report_C_dryrun.md"):
        assert (root / "amendA3" / f).exists(), f
    assert out["dryrun"]["winner"]["mode"] == "prior"
    # une modification d'un fichier protégé est détectée
    (root / "amendA2" / "ablation_report_B.md").write_text("y", encoding="utf-8")
    with pytest.raises(A3.A3Error, match="modifiés"):
        A3.check_protected_A3(before, root)


def test_no_test_data():
    from generator_v3.data import load_vae_data
    with pytest.raises(AssertionError):
        load_vae_data(42, role="test")
    src = (ROOT / "generator_v3" / "amend_a3.py").read_text(encoding="utf-8")
    assert not re.search(r"role\s*=\s*[\"']test|build_windows\([^)]*[\"']test[\"']|X_test|y_test", src)
    assert re.findall(r"load_vae_data\(([^)]*)\)", src) and all(
        "ablation" in a for a in re.findall(r"load_vae_data\(([^)]*)\)", src))


def test_thresholds_unchanged():
    from generator_v3.audit import A1_PARAMS
    e = DEFAULTS["eligibility"]
    assert (e["min_au"], e["max_near_copy"], e["max_floor_frac"], e["tie_rel"]) == (10, 0.15, 0.05, 0.01)
    assert (A1_PARAMS["max_near_copy"], A1_PARAMS["min_sharp_ratio"], A1_PARAMS["min_null_per_class"]) == (0.15, 0.85, 30)
    assert A3.A3_RULE == {"min_ok_seeds": 2, "n_seeds": 3, "max_mean_nc_star": 0.15, "min_defined": 2,
                          "defined_status": ["ok", "rejeté"], "tie_break": "prior",
                          "plateau_ends": [38, 75, 112, 149]}
    assert A3.A3_RULE["max_mean_nc_star"] == A1_PARAMS["max_near_copy"]


def test_amendment_A3_hash(tmp_path):
    doc = A3.write_amendment_A3(tmp_path, "a1", "a2", "pre", "dB")
    disk = json.loads((tmp_path / "amendA3" / "amendment_A3.json").read_text(encoding="utf-8"))
    assert disk["sha256"] == sha256_json({k: v for k, v in disk.items() if k != "sha256"}) == doc["sha256"]
    assert disk["amendment_A1_sha256"] == "a1" and disk["amendment_A2_sha256"] == "a2"
    assert A3.load_amendment_A3(tmp_path)["sha256"] == doc["sha256"]
    assert A3.write_amendment_A3(tmp_path, "a1", "a2", "pre", "dB")["sha256"] == doc["sha256"]
    with pytest.raises(A3.A3Error):
        A3.write_amendment_A3(tmp_path, "autre", "a2", "pre", "dB")


def test_A2_stage_C_decision_redirected():
    from generator_v3 import pipeline_a2 as P2
    with pytest.raises(CY.A2Error, match="A3"):
        P2.decide_cyc("C", Path("."))
