"""Tests de l'amendement A2 (§4 de l'addendum) : plateaux de β, sélection de fin de cycle, entraînement
`cycle_end_v1` (données synthétiques minuscules, 150 époques), audit nul obligatoire, fichiers de A et A1 intacts."""
import ast
import inspect
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from generator_v3 import cycle as CY  # noqa: E402
from generator_v3 import pipeline_a2 as P2  # noqa: E402
from generator_v3.config import DEFAULTS, MODES, sha256_json  # noqa: E402
from generator_v3.losses import beta_schedule  # noqa: E402

AM = {"A1": "a1_synthetique", "A2": "a2_synthetique"}


def _data(n_train=8, n_val=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (n_train + n_val, 128 * 128)).astype(np.float32)
    y = np.arange(n_train + n_val) % 2
    import pandas as pd
    return {"X_train": X[:n_train], "y_train": y[:n_train], "X_val": X[n_train:], "y_val": y[n_train:],
            "meta_val": pd.DataFrame({"speaker_id": np.arange(n_val)}), "pre_full_hash": "synthetic", "counts": {}}


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    from generator_v3.train import train_run_cycle_end
    root = tmp_path_factory.mktemp("a2")
    cfg = CY.run_config_cyc("gap", "legacy", 42, AM, pre_hash="synthetic")
    s = train_run_cycle_end(cfg, data=_data(), runs_dir=root / "runs_cyc", device="cpu", verbose=False)
    return {"root": root, "cfg": cfg, "summary": s, "dir": root / "runs_cyc" / "gap_legacy_s42"}


# ---------------------------------------------------------------------------------------------- calendrier
def test_cycle_plateaus():
    p = CY.cycle_plateaus(150, 4, 0.9)
    assert sorted(p) == [1, 2, 3, 4]
    seen = set()
    for c, eps in p.items():
        assert len(eps) >= 3 and not (set(eps) & seen)
        seen |= set(eps)
        assert all(beta_schedule(e - 1, 1.0, 150, 4, 0.9) == 1.0 for e in eps)
        assert all(CY.cycle_index(e, 150, 4) == c for e in eps)
    assert p == {1: [35, 36, 37, 38], 2: [72, 73, 74, 75], 3: [110, 111, 112], 4: [147, 148, 149]}


def test_select_cycle_end():
    assert CY.select_cycle_end({1: 1.2, 2: 1.0, 3: 1.1, 4: 1.05}) == 2
    plats = CY.cycle_plateaus()
    base = {e: 1.0 + 0.01 * CY.cycle_index(e, 150, 4) for e in range(1, 151)}
    base.update({e: 0.9 for e in plats[3]})
    rng = np.random.default_rng(0)
    noisy = {e: v + rng.normal(0, 0.5) for e, v in base.items()}  # bruit hors plateau
    for c, eps in plats.items():  # sur le plateau : bruit de somme nulle (moyenne inchangée)
        z = rng.normal(0, 0.05, len(eps))
        for e, dz in zip(eps, z - z.mean()):
            noisy[e] = base[e] + dz
    assert CY.select_cycle_end(CY.plateau_scores(base, plats)) == CY.select_cycle_end(
        CY.plateau_scores(noisy, plats)) == 3


# ---------------------------------------------------------------------------------------------- entraînement
def test_no_per_epoch_early_stop(full_run):
    s = full_run["summary"]
    log = (full_run["dir"] / "log.csv").read_text(encoding="utf-8").strip().splitlines()
    assert s["stop_epoch"] == 150 and len(log) - 1 == 150 and not s["truncated"]
    assert [c["cycle"] for c in s["candidates"]] == [1, 2, 3, 4]


def test_checkpoint_is_plateau_end(full_run):
    from generator_v3.train import state_sha256
    s = full_run["summary"]
    ck = torch.load(full_run["dir"] / "best.pt", map_location="cpu", weights_only=False)
    plats = CY.cycle_plateaus()
    sel = s["selected_cycle"]
    assert sel == CY.select_cycle_end({c["cycle"]: c["score"] for c in s["candidates"]})
    assert ck["selected_epoch"] == ck["best_epoch"] == plats[sel][-1]
    cand = next(c for c in s["candidates"] if c["cycle"] == sel)
    assert state_sha256(ck["state_dict"]) == cand["state_sha256"] == ck["state_sha256"]
    assert ck["protocol"] == CY.PROTOCOL and ck["amendments"] == AM
    assert ck["run_config"]["protocol"] == CY.PROTOCOL and ck["config_hash"] == full_run["cfg"]["config_hash"]
    assert not list(full_run["dir"].glob("cand_c*.pt"))  # seul le meilleur est gardé (best.pt)
    import pandas as pd
    log = pd.read_csv(full_run["dir"] / "log.csv").set_index("epoch")
    assert np.isclose(cand["score"], log.loc[plats[sel], "val_nelbo"].mean())


def test_truncated_schedule_identical(full_run, tmp_path):
    from generator_v3.train import train_run_cycle_end
    import pandas as pd
    full_cfg = full_run["cfg"]
    e_star = 5
    fcfg = CY.run_config_cyc("gap", "legacy", 42, AM, split_seed=0, purpose="final", fixed_epochs=e_star,
                             pre_hash="synthetic")
    assert CY.beta_trajectory(fcfg, 112) == CY.beta_trajectory(full_cfg, 150)[:112]
    train_run_cycle_end(fcfg, data=_data(), runs_dir=tmp_path / "runs_cyc", device="cpu", verbose=False)
    lf = pd.read_csv(tmp_path / "runs_cyc" / "final_split0_gap_legacy_s42" / "log.csv")
    lb = pd.read_csv(full_run["dir"] / "log.csv")
    assert len(lf) == e_star and np.allclose(lf["beta"], lb["beta"][:e_star])


def test_runs_cyc_only(tmp_path):
    from generator_v3.train import train_run_cycle_end
    cfg = CY.run_config_cyc("gap", "legacy", 42, AM, pre_hash="synthetic")
    with pytest.raises(CY.A2Error):
        train_run_cycle_end(cfg, data=_data(), runs_dir=tmp_path / "runs", device="cpu", max_epochs=1, verbose=False)


# ---------------------------------------------------------------------------------------------- décision
def _with_null_audit(full_run, tmp_path, nc_orig=0.99, status="ok"):
    from generator_v3.amend_a1 import file_sha256
    d = tmp_path / "runs_cyc" / full_run["dir"].name
    shutil.copytree(full_run["dir"], d)
    mode = {"finite": True, "status": status, "fragile": False, "nc_star": 0.05, "nc_star_ci95": [0.01, 0.1],
            "nc_orig": nc_orig, "refs": {}}
    na = {"run": d.name, "config_hash": full_run["cfg"]["config_hash"], "ckpt_sha256": file_sha256(d / "best.pt"),
          "modes": {m: dict(mode) for m in MODES}}
    (d / f"audit_null_{d.name}.json").write_text(json.dumps(na), encoding="utf-8")
    s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    s["best"]["val_au"] = 20  # données aléatoires : AU forcé pour isoler le critère de quasi-copie
    (d / "summary.json").write_text(json.dumps(s), encoding="utf-8")
    return d


def test_decision_requires_null_audit(full_run, tmp_path):
    d = _with_null_audit(full_run, tmp_path)
    assert P2.record_cyc(d)["eligible"]
    na_path = d / f"audit_null_{d.name}.json"
    na = json.loads(na_path.read_text(encoding="utf-8"))
    na["ckpt_sha256"] = "0" * 64
    na_path.write_text(json.dumps(na), encoding="utf-8")
    with pytest.raises(CY.A2Error, match="ckpt_sha256"):
        P2.record_cyc(d)
    na_path.unlink()
    with pytest.raises(CY.A2Error, match="absent"):
        P2.record_cyc(d)
    assert "record_cyc(" in inspect.getsource(P2.decide_cyc)


def test_original_near_copy_not_used(full_run, tmp_path):
    for f in (P2.record_cyc, P2.decide_cyc, P2.decide_final_cyc):
        src = inspect.getsource(f)
        assert "near_copy_ok_orig" not in src and "near_copy_rate" not in src, f.__name__
    d = _with_null_audit(full_run, tmp_path, nc_orig=0.99, status="ok")
    r = P2.record_cyc(d)
    assert r["eligible"] and all(m["near_copy_ok"] for m in r["modes"].values())  # nc_orig ignoré
    d2 = _with_null_audit(full_run, tmp_path / "b", nc_orig=0.0, status="rejeté")
    assert not P2.record_cyc(d2)["eligible"]


def test_stage_A_files_untouched(tmp_path, monkeypatch):
    for rel, txt in (("runs/tpool_legacy_s42/summary.json", "{}"), ("amendA1/amendment_A1.json", "{}"),
                     ("decision_A.json", "{}"), ("ablation_report.md", "x")):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(txt, encoding="utf-8")
    before = CY.protected_hashes(tmp_path)
    ctx = {"amendments": AM, "pre_hash": "synthetic", "a1": {"params": {}}}
    monkeypatch.setattr(P2, "context", lambda out_root: ctx)
    monkeypatch.setattr(P2, "stage_configs_cyc", lambda *a, **k: [
        CY.run_config_cyc("gap", "legacy", 42, AM, pre_hash="synthetic")])

    def job_ok(cfg, out_root, *a, **k):
        p = P2.dirs(out_root, False)["runs"] / "gap_legacy_s42" / "summary.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(P2, "run_job_cyc", job_ok)
    P2.run_stage_cyc("B", tmp_path)
    assert CY.protected_hashes(tmp_path) == before and (tmp_path / "runs_cyc" / "gap_legacy_s42").exists()

    def job_bad(cfg, out_root, *a, **k):
        (Path(out_root) / "runs" / "tpool_legacy_s42" / "summary.json").write_text('{"x": 1}', encoding="utf-8")
    monkeypatch.setattr(P2, "run_job_cyc", job_bad)
    with pytest.raises(CY.A2Error, match="modifiés"):
        P2.run_stage_cyc("B", tmp_path)
    with pytest.raises(CY.A2Error):
        P2.run_stage_cyc("B", tmp_path, max_epochs=3)  # max_epochs réservé à la fumée


def test_no_test_data():
    from generator_v3.data import load_vae_data
    from generator_v3.train import train_run_cycle_end
    with pytest.raises(AssertionError):
        load_vae_data(42, role="test")
    src = "".join((ROOT / "generator_v3" / f).read_text(encoding="utf-8")
                  for f in ("cycle.py", "pipeline_a2.py", "report_a2.py")) + inspect.getsource(train_run_cycle_end)
    assert not re.search(r"role\s*=\s*[\"']test|build_windows\([^)]*[\"']test[\"']|X_test|y_test", src)


def test_no_perceptual_net():
    banned = ("lpips", "torchvision", "cbvae_core", "ResNet18Evaluator", "AuxSpectrogramCNN", "vgg")
    for f in ("cycle.py", "pipeline_a2.py", "report_a2.py", "train.py", "losses.py"):
        for node in ast.walk(ast.parse((ROOT / "generator_v3" / f).read_text(encoding="utf-8"))):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] + ([node.module] if getattr(node, "module", None) else [])
                assert not any(b.lower() in n.lower() for n in names for b in banned), (f, names)


def test_thresholds_unchanged():
    from generator_v3.audit import A1_PARAMS
    e = DEFAULTS["eligibility"]
    assert (e["min_au"], e["max_near_copy"], e["max_floor_frac"], e["tie_rel"]) == (10, 0.15, 0.05, 0.01)
    assert (A1_PARAMS["max_near_copy"], A1_PARAMS["min_sharp_ratio"], A1_PARAMS["min_null_per_class"]) == (0.15, 0.85, 30)
    t = DEFAULTS["train"]
    assert (t["max_epochs"], t["kl_cycles"], t["kl_ramp_ratio"], CY.MIN_PLATEAU, CY.PROTOCOL) == (150, 4, 0.9, 3, "cycle_end_v1")
    assert CY.PLAN_A2 == {"head": "tpool", "B": {"losses": ["legacy", "l1", "sigma", "sigma_ms", "sigma_ms_fb"],
                                                  "seed": 42}, "C": {"seeds": [42, 43, 44]}, "modes": ["interp", "prior"]}


def test_amendment_A2_hash(tmp_path):
    doc = CY.write_amendment_A2(tmp_path, "a1", "pre")
    disk = json.loads((tmp_path / CY.A2_DIR / "amendment_A2.json").read_text(encoding="utf-8"))
    assert disk["sha256"] == sha256_json({k: v for k, v in disk.items() if k != "sha256"}) == doc["sha256"]
    assert disk["protocol"] == "cycle_end_v1" and disk["plateaus"]["1"] == [35, 36, 37, 38]
    assert CY.write_amendment_A2(tmp_path, "a1", "pre")["sha256"] == doc["sha256"]
    with pytest.raises(CY.A2Error):
        CY.write_amendment_A2(tmp_path, "autre", "pre")
