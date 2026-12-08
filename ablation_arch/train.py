"""
Phase A1 : entraînement d'un bras sur un pli (`cycle_end_v1`, validation du pli) puis audit A1 inchangé.

La configuration part de `run_config_cyc("tpool", "l1", 42, purpose="ablation")` (même paramètres que le
générateur gelé), puis : `split_seed` = pli, bloc `ablation_arch` (bras, pli, hash des paramètres de l'ablation),
`grad_weight` du bras ; `config_hash` recalculé. Un bras qui échoue (NaN, plancher, AU < 10) est enregistré tel
quel : pas d'arrêt, pas d'autre graine.
"""
import copy
from pathlib import Path

from ablation_arch.config import ABL_PARAMS, AblError, abl_params_hash, out, read_json, write_json
from ablation_arch.variants import arm_spec, patched_model


def arm_config(arm: str, fold: int, pre_hash: str) -> dict:
    from downstream_v3_cv.config import EXPECTED_AMENDMENTS
    from generator_v3.config import sha256_json
    from generator_v3.cycle import run_config_cyc
    g = ABL_PARAMS["generator"]
    spec = arm_spec(arm)
    am = {**EXPECTED_AMENDMENTS, "ablation_arch": f"{ABL_PARAMS['version']}/{arm}/fold{fold}"}
    cfg = run_config_cyc(g["arch"], g["loss"], g["seed"], am, split_seed=42, purpose="ablation", pre_hash=pre_hash)
    cfg.pop("config_hash")
    cfg["split_seed"] = int(fold)
    cfg["params"] = copy.deepcopy(cfg["params"])
    cfg["params"]["loss"]["grad_weight"] = float(spec["grad_weight"])
    cfg["ablation_arch"] = {"arm": arm, "fold": int(fold), "spec": spec, "abl_params_hash": abl_params_hash()}
    cfg["config_hash"] = sha256_json(cfg)
    return cfg


def runs_dir(arm: str, fold: int, out_root=None) -> Path:
    return out(out_root) / "runs" / f"fold{fold}" / arm / "runs_cyc"


def run_dir_of(arm: str, fold: int, out_root=None) -> Path:
    from generator_v3.config import run_name
    return runs_dir(arm, fold, out_root) / run_name(arm_config(arm, fold, "x"))


def hard_checks(summary: dict, val_au) -> dict:
    r = ABL_PARAMS["hard_checks"]
    return {"no_nan": summary.get("status") == "done",
            "floor": summary.get("floor_frac") is not None and summary["floor_frac"] <= r["max_floor_frac"],
            "au": val_au is not None and val_au >= r["min_au"]}


def load_arm(arm: str, fold: int, out_root=None, pre_hash=None):
    """Modèle retenu d'un bras ; vérifie que le point de contrôle est bien celui du bras et du pli."""
    from generator_v3.api import load
    from generator_v3.train import DEVICE
    with patched_model(arm):
        m = load(run_dir_of(arm, fold, out_root) / "best.pt", DEVICE, expected_pre_hash=pre_hash)
    a = m.run_config.get("ablation_arch", {})
    if a.get("arm") != arm or a.get("fold") != fold:
        raise AblError(f"[ABL] point de contrôle de {arm}/pli {fold} : bras ou pli différent ({a})")
    return m


def train_arm(src, arm: str, out_root=None, max_epochs=None, verbose=True) -> dict:
    """Entraîne (reprise possible) et audite un bras sur le pli de `src`. Écrit `abl_checks.json`."""
    import torch
    from generator_v3.audit import A1_PARAMS
    from generator_v3.pipeline_a2 import null_audit_after_training
    from generator_v3.train import train_run_cycle_end, validate
    if max_epochs is not None and not src.smoke:
        raise AblError("[ABL] max_epochs réservé à l'essai de fumée")
    cfg = arm_config(arm, src.fold, src.pre_hash)
    data = src.vae_data()
    if set(data["meta_train"].speaker_id) & set(src.test_speakers) or set(data["meta_val"].speaker_id) & set(src.test_speakers):
        raise AblError("[ABL] locuteur de test dans les données du générateur")
    rdir = runs_dir(arm, src.fold, out_root)
    with patched_model(arm):
        s = train_run_cycle_end(cfg, data=data, runs_dir=rdir, max_epochs=max_epochs, verbose=verbose)
    rd = rdir / s["run"]
    res = {"arm": arm, "fold": src.fold, "run_dir": str(rd), "status": s["status"], "config_hash": cfg["config_hash"],
           "selected_epoch": s.get("selected_epoch"), "selection": s.get("selection"),
           "candidates": s.get("candidates"), "params_total": s.get("params_total"),
           "params_mu_only": s.get("params_mu_only"), "floor_frac": s.get("floor_frac"),
           "train_time_s": s.get("train_time_s"), "truncated": bool(s.get("truncated")),
           "train_speakers": data["counts"]["train_speakers"], "val_speakers": sorted(set(data["meta_val"].speaker_id))}
    val = None
    if s["status"] == "done":
        m = load_arm(arm, src.fold, out_root, src.pre_hash)
        with torch.no_grad():
            val = validate(m, data["X_val"], data["y_val"], m.run_config["params"]["loss"], next(m.parameters()).device)
        res["val"] = {k: v for k, v in val.items() if not k.startswith("val_kl_d")}
    res["checks"] = hard_checks(s, None if val is None else int(val["val_au"]))
    if s["status"] == "done":
        with patched_model(arm):
            na = null_audit_after_training(rd, data, {"pre_hash": src.pre_hash, "a1": {"params": A1_PARAMS}},
                                           verbose=verbose)
        res["modes"] = {k: {"status": v["status"], "nc_star": v["nc_star"], "nc_star_ci95": v["nc_star_ci95"],
                            "fragile": v["fragile"], "nc_orig": v["nc_orig"]} for k, v in na.get("modes", {}).items()}
        res["ckpt_sha256"] = na.get("ckpt_sha256")
    write_json(res, rd / "abl_checks.json")
    return res


def load_checks(arm: str, fold: int, out_root=None):
    p = run_dir_of(arm, fold, out_root) / "abl_checks.json"
    return read_json(p) if p.exists() else None
