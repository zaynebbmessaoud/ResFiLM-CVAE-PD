"""
[GEN-A3] Amendement A3 du générateur v3. Il est POSTÉRIEUR aux résultats de l'étape B (graine 42 vue :
`decision_B_cyc.json`, tête `tpool`, perte `l1`) et ANTÉRIEUR à l'entraînement des graines 43 et 44.

  [GEN-A3-1] règle d'agrégation de l'étape C sur 3 graines (fixée ici, avant exécution) ;
  [GEN-A3-2] rapports complets : r, diversity_ratio, MSE, PSNR, SSIM, KL, AU, cycle et époque, temps ;
  [GEN-A3-3] figures d'échantillons (validation et entraînement uniquement).

Aucun entraînement dans les tâches A3.0 à A3.6 : les points de contrôle de `runs_cyc/` sont lus en lecture seule
(ckpt_sha256, config_hash, full_hash de preprocess_v3 vérifiés). Le test n'est jamais chargé. `runs/`,
`runs_cyc/`, `amendA1/` et `amendA2/` ne sont ni modifiés ni écrasés : les sorties vont dans `amendA3/`.

    python generator_v3/amend_a3.py prepare     # A3.0 – A3.6 (amendement, rapports de B, figures, essai à blanc)
    python generator_v3/amend_a3.py job-C       # étape C : graines 43 et 44 (accord requis)
    python generator_v3/amend_a3.py decide-C    # règle A3, E*, gel de generator_v3_config.json
    python generator_v3/amend_a3.py final --split 0   # splits 0 à 3 (accord requis)
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from generator_v3.config import DEFAULTS, FROZEN_NAME, MODES, OUT_ROOT, make_frozen, run_name, sha256_json, write_json
from generator_v3.cycle import A2_DIR, CYC_DIR, PLAN_A2, PROTOCOL, cycle_plateaus, tree_hash

A3_DIR = "amendA3"
DRYRUN_DIR = "amendA3/_dryrun"
EXPECTED_A2_SHA = "64b9c784184cda0bc8e5bcab65ce60e4dbeadac9746aaa73d50b18df3d41f51b"  # amendA2/amendment_A2.json
CONFIG_C = {"arch": "tpool", "loss": "l1", "seeds": [42, 43, 44], "modes": list(MODES)}
B_RUNS = [f"tpool_{l}_s42" for l in PLAN_A2["B"]["losses"]]
FIG_RUNS = ["tpool_legacy_s42", "tpool_l1_s42", "tpool_sigma_ms_s42"]
NN_RUN = "tpool_l1_s42"
FIG_SEED = 4243
N_FIG = 4
N_NN = 6

# [GEN-A3-1] Règle fixée AVANT les graines 43 et 44. Le seuil de nc* est celui de A1 (0,15), inchangé.
A3_RULE = {"min_ok_seeds": 2, "n_seeds": 3, "max_mean_nc_star": 0.15, "min_defined": 2,
           "defined_status": ["ok", "rejeté"], "tie_break": "prior",
           "plateau_ends": [v[-1] for v in cycle_plateaus().values()]}

# §1 de l'addendum A3 : valeurs de l'étape B (graine 42), seulement pour contrôler les points de contrôle
# rechargés (arrondies comme dans le tableau). Aucune décision n'en dépend.
EXPECTED_B = {
    "tpool_legacy_s42": {"val_mse": 0.02165, "val_kl": 6.0, "val_au": 30, "cycle": 2, "epoch": 75,
                         "interp": (0.191, "rejeté"), "prior": (0.116, "ok")},
    "tpool_l1_s42": {"val_mse": 0.01681, "val_kl": 22.1, "val_au": 64, "cycle": 3, "epoch": 112,
                     "interp": (0.512, "rejeté"), "prior": (0.056, "ok")},
    "tpool_sigma_s42": {"val_mse": 0.01696, "val_kl": 181.0, "val_au": 64, "cycle": 1, "epoch": 38,
                        "interp": (0.529, "rejeté"), "prior": (None, "non_apparié")},
    "tpool_sigma_ms_s42": {"val_mse": 0.01579, "val_kl": 212.3, "val_au": 64, "cycle": 1, "epoch": 38,
                           "interp": (0.572, "rejeté"), "prior": (None, "non_apparié")},
    "tpool_sigma_ms_fb_s42": {"val_mse": 0.01579, "val_kl": 212.3, "val_au": 64, "cycle": 1, "epoch": 38,
                              "interp": (0.572, "rejeté"), "prior": (None, "non_apparié")},
}
TABLE_TOL = {"val_mse": 5e-6, "val_kl": 0.05, "nc_star": 5e-4}   # demi-unité du dernier chiffre affiché
RECOMP_TOL = {"val_mse": 1e-4, "val_kl_rel": 1e-4}                # recalcul contre decision_B_cyc.json


class A3Error(RuntimeError):
    """Arrêt de l'amendement A3 (hash, fichier manquant, valeur non retrouvée, fichier protégé modifié…)."""


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------------------
# A3.0 — intégrité
# ------------------------------------------------------------------------------------------------------------
def protected_hashes_A3(out_root, runs_cyc_whole: bool = True) -> dict:
    """Empreintes de `runs/`, `amendA1/`, `amendA2/`, des fichiers de l'étape A et de `runs_cyc/` (en entier
    pour A3.0 – A3.6 ; seulement les 5 runs de B pendant l'étape C, qui ajoute les graines 43 et 44)."""
    out_root = Path(out_root)
    out = {k: tree_hash(out_root / k) for k in ("runs", "amendA1", A2_DIR)}
    for f in ("decision_A.json", "ablation_report.md"):
        p = out_root / f
        out[f] = file_sha256(p) if p.is_file() else "absent"
    if runs_cyc_whole:  # A3.0 – A3.6 : runs_cyc/ entier, et aucune configuration gelée ne doit apparaître
        out[CYC_DIR] = tree_hash(out_root / CYC_DIR)
        fz = out_root / FROZEN_NAME
        out[FROZEN_NAME] = file_sha256(fz) if fz.is_file() else "absent"
    else:
        for r in B_RUNS:
            out[f"{CYC_DIR}/{r}"] = tree_hash(out_root / CYC_DIR / r)
    return out


def check_protected_A3(before: dict, out_root) -> None:
    after = protected_hashes_A3(out_root, runs_cyc_whole=CYC_DIR in before)
    changed = [k for k in before if before[k] != after[k]]
    if changed:
        raise A3Error(f"[A3] fichiers protégés modifiés : {changed}")


def load_amendment_A2(out_root) -> dict:
    path = Path(out_root) / A2_DIR / "amendment_A2.json"
    if not path.exists():
        raise A3Error(f"[A3] {path} absent")
    doc = _read(path)
    h = sha256_json({k: v for k, v in doc.items() if k != "sha256"})
    if h != doc.get("sha256") or h != EXPECTED_A2_SHA:
        raise A3Error(f"[A3] {path} : hash {h} ≠ {doc.get('sha256')} / attendu {EXPECTED_A2_SHA}")
    return doc


def check_ckpt(run_dir, pre_hash: str) -> dict:
    """Point de contrôle d'un run `runs_cyc/` (lecture seule) : config_hash identique dans run_config.json,
    summary.json, audit_null et best.pt ; ckpt_sha256 de l'audit nul = best.pt ; state_sha256 du résumé =
    poids de best.pt ; protocole cycle_end_v1 ; full_hash de preprocess_v3."""
    import torch
    from generator_v3.config import HashMismatch, check_run_config
    from generator_v3.train import state_sha256
    run_dir = Path(run_dir)
    run = run_dir.name
    need = {"config": run_dir / "run_config.json", "summary": run_dir / "summary.json",
            "audit": run_dir / f"audit_{run}.json", "audit_null": run_dir / f"audit_null_{run}.json",
            "ckpt": run_dir / "best.pt"}
    missing = [str(p) for p in need.values() if not p.exists()]
    if missing:
        raise A3Error(f"[A3] fichiers absents : {missing}")
    cfg, s, a, na = (_read(need[k]) for k in ("config", "summary", "audit", "audit_null"))
    try:
        check_run_config(cfg)
    except HashMismatch as e:
        raise A3Error(f"[A3] {run} : {e}")
    sha = file_sha256(need["ckpt"])
    ck = torch.load(need["ckpt"], map_location="cpu", weights_only=False)
    hashes = {cfg["config_hash"], s["config_hash"], a["config_hash"], na["config_hash"], ck["config_hash"],
              ck["run_config"]["config_hash"]}
    if len(hashes) != 1:
        raise A3Error(f"[A3] {run} : config_hash différents")
    if na.get("ckpt_sha256") != sha:
        raise A3Error(f"[A3] {run} : ckpt_sha256 de l'audit nul ≠ best.pt")
    if s.get("state_sha256") != state_sha256(ck["state_dict"]):
        raise A3Error(f"[A3] {run} : poids de best.pt ≠ state_sha256 du résumé")
    if s.get("protocol") != PROTOCOL or ck.get("protocol") != PROTOCOL:
        raise A3Error(f"[A3] {run} : protocole ≠ {PROTOCOL}")
    if len({cfg["preprocess_full_hash"], s["preprocess_full_hash"], ck["preprocess_full_hash"], pre_hash}) != 1:
        raise A3Error(f"[A3] {run} : full_hash de preprocess_v3 différent")
    return {"config_hash": cfg["config_hash"], "ckpt_sha256": sha, "summary": s, "audit": a, "audit_null": na}


# ------------------------------------------------------------------------------------------------------------
# A3.1 — règle d'agrégation de l'étape C [GEN-A3-1]
# ------------------------------------------------------------------------------------------------------------
def mode_eligibility(records: list, mode: str, rule: dict = A3_RULE) -> dict:
    """Mode éligible si statut `ok` pour au moins 2 graines sur 3 ET moyenne de nc* ≤ 0,15 sur les graines où
    nc* est défini (statuts `ok` ou `rejeté`) ; `non_apparié`, `non_informatif` ou absent : non `ok`, exclu de
    la moyenne ; moins de 2 valeurs définies : non éligible."""
    st = [r["modes"].get(mode, {}).get("status_A1", "absent") for r in records]
    vals = [r["modes"][mode]["nc_star"] for r, s in zip(records, st)
            if s in rule["defined_status"] and r["modes"][mode].get("nc_star") is not None]
    n_ok = sum(s == "ok" for s in st)
    mean = float(np.mean(vals)) if vals else None
    reasons = []
    if n_ok < rule["min_ok_seeds"]:
        reasons.append(f"{n_ok} graine(s) `ok` < {rule['min_ok_seeds']}")
    if len(vals) < rule["min_defined"]:
        reasons.append(f"{len(vals)} valeur(s) de nc* définie(s) < {rule['min_defined']}")
    elif mean > rule["max_mean_nc_star"]:
        reasons.append(f"moyenne de nc* {mean:.3f} > {rule['max_mean_nc_star']}")
    return {"mode": mode, "statuses": st, "n_ok": n_ok, "nc_star_defined": vals, "n_defined": len(vals),
            "mean_nc_star": mean, "min_nc_star": float(min(vals)) if vals else None,
            "max_nc_star": float(max(vals)) if vals else None, "eligible": not reasons, "reasons": reasons}


def decide_stage_C(records: list, rule: dict = A3_RULE) -> dict:
    """Décision de l'étape C (fonction pure : aucun fichier écrit). `records` : sorties de
    `pipeline_a2.record_cyc` pour les 3 graines (champs utilisés : run, seed, checks, best_epoch,
    selected_cycle, modes[m].status_A1, modes[m].nc_star)."""
    steps = []
    if len(records) != rule["n_seeds"]:
        raise A3Error(f"[A3] {len(records)} graines au lieu de {rule['n_seeds']}")
    # 1. contrôles stricts sur chaque graine
    hard = {r["run"]: dict(r["checks"]) for r in records}
    for r in records:
        steps.append(f"{r['run']} (graine {r['seed']}) : contrôles {r['checks']}, fin de cycle {r['best_epoch']} "
                     f"(cycle {r['selected_cycle']}), statuts A1 "
                     f"{ {m: r['modes'].get(m, {}).get('status_A1', 'absent') for m in MODES} }")
    epochs = [int(r["best_epoch"]) for r in records]
    agg = {"E_values": epochs, "E_min": min(epochs), "E_max": max(epochs), "E_distinct": sorted(set(epochs))}
    out = {"rule": rule, "hard_checks": hard, "modes": {}, "E_dispersion": agg}
    failed = [r["run"] for r in records if not all(r["checks"].values())]
    if failed:
        steps.append(f"Contrôles stricts échoués pour {failed} : arrêt, aucune configuration gelée.")
        return {**out, "winner": None, "E_star": None, "steps": steps}
    # 2. éligibilité de chaque mode
    for m in MODES:
        e = mode_eligibility(records, m, rule)
        out["modes"][m] = e
        steps.append(f"Mode {m} : statuts {e['statuses']}, {e['n_ok']} `ok`, nc* définis {e['nc_star_defined']}, "
                     f"moyenne {None if e['mean_nc_star'] is None else round(e['mean_nc_star'], 4)} ⇒ "
                     f"{'éligible' if e['eligible'] else 'non éligible (' + ' ; '.join(e['reasons']) + ')'}")
    elig = [m for m in MODES if out["modes"][m]["eligible"]]
    # 3. mode final
    if not elig:
        steps.append("Aucun mode éligible : arrêt, aucune configuration gelée, aucun contournement.")
        return {**out, "winner": None, "E_star": None, "steps": steps}
    if len(elig) == 1:
        mode = elig[0]
        steps.append(f"Un seul mode éligible : {mode}.")
    else:
        mi, mp = out["modes"]["interp"]["mean_nc_star"], out["modes"]["prior"]["mean_nc_star"]
        mode = rule["tie_break"] if mi == mp else ("interp" if mi < mp else "prior")
        steps.append(f"Deux modes éligibles : moyenne nc* interp {mi:.4f}, prior {mp:.4f} ⇒ {mode}"
                     f"{' (égalité : prior)' if mi == mp else ''}.")
    # 4. E*
    e_star = int(np.median(epochs))
    if e_star not in rule["plateau_ends"]:
        raise A3Error(f"[A3] E* = {e_star} hors de {rule['plateau_ends']}")
    steps.append(f"E* = médiane de {epochs} = {e_star} (dispersion : min {agg['E_min']}, max {agg['E_max']}).")
    r0 = records[0]
    return {**out, "winner": {"arch": r0["arch"], "loss": r0["loss"], "mode": mode, "E_star": e_star},
            "E_star": e_star, "steps": steps}


def freeze_config(res: dict, out_root, amendments: dict, pre_hash: str, runs: list) -> dict:
    """[§2.2] Écrit `generator_v3_config.json` seulement si la règle donne un mode ; jamais réécrit."""
    if not res.get("winner"):
        raise A3Error("[A3] aucune configuration à geler (arrêt de la règle A3)")
    if Path(out_root).resolve().name == "_dryrun" or "_dryrun" in Path(out_root).parts:
        raise A3Error("[A3] pas de gel à partir de l'essai à blanc")
    w = res["winner"]
    path = Path(out_root) / FROZEN_NAME
    if path.exists():
        raise A3Error(f"[A3] {path} existe déjà : il n'est pas réécrit")
    fz = make_frozen(w["arch"], w["loss"], w["mode"], w["E_star"], pre_hash=pre_hash,
                     provenance={"stage_C_runs": runs, "rule": "amendement A3 [GEN-A3-1]", "steps": res["steps"]})
    fz.pop("frozen_hash")
    fz.update(protocol=PROTOCOL, amendments=dict(amendments), selection="fin de cycle de β (cycle_end_v1)",
              final_training={"max_epochs": DEFAULTS["train"]["max_epochs"], "stop_at": w["E_star"],
                              "schedule": "calendrier de β identique (non étiré)"})
    fz["frozen_hash"] = sha256_json(fz)
    write_json(fz, path)
    return fz


# ------------------------------------------------------------------------------------------------------------
# A3.6 — amendement A3 (texte et hash)
# ------------------------------------------------------------------------------------------------------------
RULE_TEXT_A3 = (
    "Amendement A3, postérieur aux résultats de l'étape B (graine 42 : tpool, perte l1) et antérieur aux graines "
    "43 et 44. Étape C : tête tpool, perte l1, graines 42 (reprise de B), 43, 44 ; modes interp et prior ; statut "
    "A1 et nc* lus dans audit_null_<run>.json. (1) Contrôles stricts sur chacune des 3 graines : aucun NaN, "
    "plancher sigma_min <= 5 %, AU >= 10 ; sinon arrêt sans gel. (2) Un mode est éligible si son statut est ok "
    "pour au moins 2 graines sur 3 ET si la moyenne de nc* sur les graines où nc* est défini (ok ou rejeté) est "
    "<= 0,15 ; non_apparié et non_informatif comptent comme non ok et sont exclus de la moyenne ; moins de 2 "
    "valeurs définies : non éligible. (3) Deux modes éligibles : moyenne de nc* la plus basse (égalité : prior) ; "
    "un seul : celui-là ; aucun : arrêt, aucune configuration gelée, aucun contournement. (4) E* = médiane des "
    "trois fins de cycle retenues (dans {38, 75, 112, 149}). (5) Rapportés sans effet : min, moyenne, max de nc* "
    "par mode, dispersion de E*. Seuils de A1 et A2 inchangés.")


def amendment_A3_content(a1_sha: str, a2_sha: str, pre_hash: str, decision_B_sha: str) -> dict:
    return {"id": "A3", "date": "2026-11-04",
            "posterior_to": "résultats de l'étape B, graine 42 (amendA2/decision_B_cyc.json : tpool, l1)",
            "prior_to": "entraînement des graines 43 et 44 (étape C)",
            "rule": RULE_TEXT_A3, "params": A3_RULE, "config_C": CONFIG_C,
            "reports": "r, diversity_ratio (par mode), MSE, PSNR, SSIM (reconstruction par mu, validation), KL, AU, "
                       "cycle et époque retenus, temps ; fonctions existantes (train.validate, audit_run, A1)",
            "figures": {"seed": FIG_SEED, "runs": FIG_RUNS, "nn_run": NN_RUN, "n_per_group": N_FIG, "n_nn": N_NN,
                        "data": "validation et entraînement du split 42, jamais le test"},
            "training_configs": "inchangées (amendements A1 et A2 dans le config_hash des runs) : A3 ne modifie "
                                "pas l'entraînement, seulement la décision C et les rapports",
            "amendment_A1_sha256": a1_sha, "amendment_A2_sha256": a2_sha, "preprocess_full_hash": pre_hash,
            "decision_B_cyc_sha256": decision_B_sha}


def write_amendment_A3(out_root, a1_sha: str, a2_sha: str, pre_hash: str, decision_B_sha: str) -> dict:
    """`amendA3/amendment_A3.json` ; s'il existe, il doit être identique (jamais réécrit après coup)."""
    content = amendment_A3_content(a1_sha, a2_sha, pre_hash, decision_B_sha)
    doc = {**content, "sha256": sha256_json(content)}
    path = Path(out_root) / A3_DIR / "amendment_A3.json"
    if path.exists():
        old = _read(path)
        if old != json.loads(json.dumps(doc, ensure_ascii=False)):
            raise A3Error(f"[A3] {path} existe avec un autre contenu : la règle n'est pas réécrite")
        return old
    write_json(doc, path)
    return doc


def load_amendment_A3(out_root) -> dict:
    path = Path(out_root) / A3_DIR / "amendment_A3.json"
    if not path.exists():
        raise A3Error(f"[A3] {path} absent : écrire l'amendement A3 avant l'étape C (commande prepare)")
    doc = _read(path)
    if sha256_json({k: v for k, v in doc.items() if k != "sha256"}) != doc.get("sha256"):
        raise A3Error(f"[A3] {path} : hash incohérent")
    if doc["params"] != json.loads(json.dumps(A3_RULE)) or doc["rule"] != RULE_TEXT_A3:
        raise A3Error(f"[A3] {path} : règle différente de celle du code")
    return doc


def context_A3(out_root, write: bool = False) -> dict:
    """A1 et A2 relus (hashs vérifiés) ; A3 écrit (write=True, tâche prepare) ou relu."""
    from generator_v3.pipeline_a2 import context
    out_root = Path(out_root)
    ctx = context(out_root)  # A1 vérifié, A2 vérifié (identique, non réécrit)
    load_amendment_A2(out_root)
    dB_path = out_root / A2_DIR / "decision_B_cyc.json"
    if not dB_path.exists():
        raise A3Error(f"[A3] {dB_path} absent")
    dB = _read(dB_path)
    w = dB.get("winner") or {}
    if (w.get("arch"), w.get("loss")) != (CONFIG_C["arch"], CONFIG_C["loss"]):
        raise A3Error(f"[A3] gagnant de B = {w}, attendu tpool / l1")
    args = (ctx["amendments"]["A1"], ctx["amendments"]["A2"], ctx["pre_hash"], file_sha256(dB_path))
    a3 = write_amendment_A3(out_root, *args) if write else load_amendment_A3(out_root)
    if [a3[k] for k in ("amendment_A1_sha256", "amendment_A2_sha256", "preprocess_full_hash",
                        "decision_B_cyc_sha256")] != list(args):
        raise A3Error("[A3] amendment_A3.json ne correspond pas à A1, A2, preprocess_v3 ou decision_B_cyc.json")
    return {**ctx, "a3": a3, "decision_B": dB,
            "amendments_all": {**ctx["amendments"], "A3": a3["sha256"]}}


# ------------------------------------------------------------------------------------------------------------
# A3.2 — métriques complètes d'un run (aucun entraînement) [GEN-A3-2]
# ------------------------------------------------------------------------------------------------------------
def run_metrics(run_dir, data: dict, pre_hash: str, device=None) -> dict:
    """Recalcule MSE, PSNR, SSIM, KL, AU par μ sur la validation (`train.validate`, fonction existante) ; lit
    r et diversity_ratio dans `audit_<run>.json` (fonction existante `audit_run`, même point de contrôle) et
    nc*, statut et netteté dans `audit_null_<run>.json`. Le point de contrôle n'est pas modifié."""
    import torch
    from generator_v3.api import load
    from generator_v3.train import DEVICE, validate
    run_dir = Path(run_dir)
    chk = check_ckpt(run_dir, pre_hash)
    model = load(run_dir / "best.pt", device or DEVICE, expected_pre_hash=pre_hash)
    for prm in model.parameters():
        prm.requires_grad_(False)
    with torch.no_grad():
        v = validate(model, data["X_val"], data["y_val"], model.run_config["params"]["loss"],
                     next(model.parameters()).device)
    if file_sha256(run_dir / "best.pt") != chk["ckpt_sha256"]:
        raise A3Error(f"[A3] {run_dir.name} : best.pt modifié pendant l'évaluation")
    s, a, na = chk["summary"], chk["audit"], chk["audit_null"]
    modes = {}
    for m in MODES:
        am, nm = a.get("modes", {}).get(m), na.get("modes", {}).get(m)
        if am and nm and abs(am["r"] - nm["r_orig"]) > 1e-9:
            raise A3Error(f"[A3] {run_dir.name} {m} : r de audit_{run_dir.name}.json ≠ r_orig de l'audit nul")
        modes[m] = {"r": am["r"] if am else None, "diversity_ratio": am["diversity_ratio"] if am else None,
                    "median_d_gen": am["median_d_gen"] if am else None,
                    "median_d_val": am["median_d_val"] if am else None,
                    "nc_star": nm["nc_star"] if nm else None, "nc_star_ci95": nm["nc_star_ci95"] if nm else None,
                    "status_A1": nm["status"] if nm else "absent", "fragile_A1": bool(nm and nm["fragile"]),
                    "sharpness_gen": nm.get("sharpness_gen") if nm else None,
                    "nc_orig": nm["nc_orig"] if nm else None}
    return {"run": run_dir.name, "loss": s["loss"], "seed": s["seed"], "ckpt_sha256": chk["ckpt_sha256"],
            "config_hash": chk["config_hash"], "val_mse": v["val_mse"], "val_psnr": v["val_psnr"],
            "val_ssim": v["val_ssim"], "val_kl": v["val_kl"], "val_au": v["val_au"], "val_nelbo": v["val_nelbo"],
            "logged": {k: s.get("best", {}).get(k) for k in ("val_mse", "val_psnr", "val_ssim", "val_kl", "val_au")},
            "selected_cycle": s.get("selected_cycle"), "selected_epoch": s.get("selected_epoch"),
            "train_time_s": s["train_time_s"], "floor_frac": s["floor_frac"], "status": s["status"],
            "params_total": s["params_total"], "modes": modes}


def check_recomputed(m: dict, rec: dict, tol: dict = RECOMP_TOL) -> dict:
    """MSE, KL, AU recalculés contre l'enregistrement de `decision_B_cyc.json` (même run)."""
    d = {"val_mse": abs(m["val_mse"] - rec["val_mse"]),
         "val_kl_rel": abs(m["val_kl"] - rec["val_kl"]) / max(abs(rec["val_kl"]), 1e-12),
         "val_au": abs(m["val_au"] - rec["val_au"])}
    bad = [k for k in ("val_mse", "val_kl_rel") if d[k] > tol[k]] + (["val_au"] if d["val_au"] else [])
    bad += [k for k, kk in (("selected_cycle", "selected_cycle"), ("selected_epoch", "best_epoch"))
            if m[k] != rec[kk]]
    if bad:
        raise A3Error(f"[A3] {m['run']} : valeurs recalculées ≠ decision_B_cyc.json ({bad}, écarts {d})")
    return d


def check_table(m: dict, exp: dict = EXPECTED_B) -> dict:
    """Contrôle des points de contrôle rechargés contre le tableau du §1 (arrondi)."""
    e = exp.get(m["run"])
    if e is None:
        return {}
    d = {"val_mse": abs(m["val_mse"] - e["val_mse"]), "val_kl": abs(m["val_kl"] - e["val_kl"])}
    bad = [k for k in d if d[k] > TABLE_TOL[k]]
    if m["val_au"] != e["val_au"] or m["selected_cycle"] != e["cycle"] or m["selected_epoch"] != e["epoch"]:
        bad.append("AU / cycle / époque")
    for md in MODES:
        nc, st = e[md]
        x = m["modes"][md]
        if x["status_A1"] != st or (nc is None) != (x["nc_star"] is None) or \
                (nc is not None and abs(x["nc_star"] - nc) > TABLE_TOL["nc_star"]):
            bad.append(f"{md} : nc* / statut")
    if bad:
        raise A3Error(f"[A3] {m['run']} : valeurs du §1 non retrouvées ({bad}) : mauvais point de contrôle ?")
    return d


# ------------------------------------------------------------------------------------------------------------
# Rapports [GEN-A3-2] (A3.2 : B complet ; A3.3 : C)
# ------------------------------------------------------------------------------------------------------------
REPORT_COLUMNS = ["run", "mode", "MSE", "PSNR (dB)", "SSIM", "KL (nats)", "AU", "cycle / époque", "r",
                  "diversity_ratio", "nc* [IC95]", "statut A1", "netteté gen.", "temps (min)"]


def _f(x, d=3):
    return "—" if x is None else f"{x:.{d}f}"


def _ci(c, d=3):
    return "" if not c else f" [{c[0]:.{d}f} ; {c[1]:.{d}f}]"


def metric_rows(metrics: list) -> list:
    """Une ligne par run et par mode, colonnes REPORT_COLUMNS."""
    rows = []
    for m in metrics:
        for md in MODES:
            x = m["modes"][md]
            rows.append([m["run"], md, _f(m["val_mse"], 5), _f(m["val_psnr"], 2), _f(m["val_ssim"], 3),
                         _f(m["val_kl"], 1), str(m["val_au"]), f"{m['selected_cycle']} / {m['selected_epoch']}",
                         _f(x["r"]), _f(x["diversity_ratio"]), f"{_f(x['nc_star'])}{_ci(x['nc_star_ci95'])}",
                         f"{x['status_A1']}{' (fragile)' if x['fragile_A1'] else ''}", _f(x["sharpness_gen"], 4),
                         _f(m["train_time_s"] / 60, 1)])
    return rows


def _table(header, rows):
    return (["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
            + ["| " + " | ".join(r) + " |" for r in rows])


def write_report_B_complete(metrics: list, checks: dict, ctx: dict, path, figs: dict = None) -> Path:
    L = ["# Générateur v3 — étape B complète (amendement A3, recalcul sans entraînement)", "",
         "**Amendement postérieur à l'étape B (graine 42 vue), antérieur aux graines 43 et 44.** Valeurs recalculées "
         "à partir des points de contrôle de `runs_cyc/` (lecture seule) ; le rapport d'origine "
         "`amendA2/ablation_report_B.md` n'est pas modifié. MSE, PSNR, SSIM, KL, AU : reconstruction par μ sur la "
         "validation (10 locuteurs, `train.validate`). r = médiane d_gen / médiane d_val et diversity_ratio : "
         "`audit_<run>.json` (mesure d'origine, même point de contrôle). nc*, statut et netteté : "
         "`audit_null_<run>.json` (critère A1). Aucune donnée de test.",
         f"Hashs : A1 `{ctx['amendments_all']['A1'][:12]}…`, A2 `{ctx['amendments_all']['A2'][:12]}…`, "
         f"A3 `{ctx['amendments_all']['A3'][:12]}…`.", "", "## Tableau complet", ""]
    L += _table(REPORT_COLUMNS, metric_rows(metrics))
    L += ["", "## Contrôle des valeurs retrouvées", "",
          "Écarts absolus au recalcul contre `decision_B_cyc.json` (tolérance MSE 1e-4, KL relative 1e-4, AU exact) "
          "et contre le tableau du §1 (arrondi : MSE 5e-6, KL 0,05, nc* 5e-4).", ""]
    L += _table(["run", "MSE (décision)", "KL rel. (décision)", "MSE (§1)", "KL (§1)", "PSNR journal → recalcul",
                 "SSIM journal → recalcul"],
                [[m["run"], f"{checks[m['run']]['decision']['val_mse']:.1e}",
                  f"{checks[m['run']]['decision']['val_kl_rel']:.1e}",
                  f"{checks[m['run']]['table'].get('val_mse', float('nan')):.1e}",
                  f"{checks[m['run']]['table'].get('val_kl', float('nan')):.3f}",
                  f"{_f(m['logged']['val_psnr'], 3)} → {_f(m['val_psnr'], 3)}",
                  f"{_f(m['logged']['val_ssim'], 4)} → {_f(m['val_ssim'], 4)}"] for m in metrics])
    if figs:
        L += ["", "## Figures (sans entraînement, validation et entraînement uniquement)", ""]
        L += [f"![{k}]({Path(v).name})" for k, v in figs.items()]
    L += ["", "Limites : un split de calibration (42), une graine par perte, 10 locuteurs de validation."]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


def write_report_C(res: dict, metrics: list, path, title: str = "Générateur v3 — étape C (règle A3)",
                   note: str = "") -> Path:
    """Rapport de C : table par graine et par mode, table agrégée (min, moyenne, max), décision pas à pas."""
    L = [f"# {title}", "", note or "Règle d'agrégation [GEN-A3-1] fixée avant les graines 43 et 44. Aucune donnée "
         "de test.", "", "## Par graine et par mode", ""]
    L += _table(REPORT_COLUMNS, metric_rows(metrics)) if metrics else ["(métriques complètes non calculées)"]
    L += ["", "## Agrégat sur les graines (min, moyenne, max de nc* : rapportés, sans effet sauf la moyenne)", ""]
    agg = []
    for md in MODES:
        e = res.get("modes", {}).get(md)
        if e is None:
            agg.append([md, "—", "—", "—", "—", "—", "—", "non évalué (arrêt aux contrôles stricts)"])
            continue
        agg.append([md, ", ".join(e["statuses"]), str(e["n_ok"]), str(e["n_defined"]), _f(e["min_nc_star"]),
                    _f(e["mean_nc_star"], 4), _f(e["max_nc_star"]),
                    "éligible" if e["eligible"] else "non éligible : " + " ; ".join(e["reasons"])])
    L += _table(["mode", "statuts", "n ok", "n définis", "nc* min", "nc* moyen", "nc* max", "éligibilité"], agg)
    ed = res.get("E_dispersion", {})
    L += ["", f"Fins de cycle retenues : {ed.get('E_values')} (min {ed.get('E_min')}, max {ed.get('E_max')}) ; "
              f"E* = {res.get('E_star')}.", "", "## Décision pas à pas", ""]
    L += [f"{i}. {s}" for i, s in enumerate(res.get("steps", []), 1)]
    L += ["", f"Retenu : `{res.get('winner')}`"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


# ------------------------------------------------------------------------------------------------------------
# A3.4 — figures d'échantillons [GEN-A3-3]
# ------------------------------------------------------------------------------------------------------------
def figure_draws(data: dict, seed: int = FIG_SEED, n: int = N_FIG, latent_dim: int = None) -> dict:
    """Tirages des figures, faits une fois (graine fixe, ordre de tirage conservé, non triés) :
    par classe, n locuteurs de validation distincts puis une fenêtre par locuteur ; z du mode prior
    (communs aux modèles) ; graines du mode interp."""
    latent_dim = latent_dim or DEFAULTS["model"]["latent_dim"]
    rng = np.random.default_rng(seed)
    yv = np.asarray(data["y_val"])
    spk = data["meta_val"]["speaker_id"].to_numpy()
    val_idx = {}
    for c in (0, 1):
        sp = np.unique(spk[yv == c])
        if len(sp) < n:
            raise A3Error(f"[A3] classe {c} : {len(sp)} locuteurs de validation < {n}")
        chosen = rng.choice(sp, size=n, replace=False)
        val_idx[c] = [int(rng.choice(np.flatnonzero((spk == s) & (yv == c)))) for s in chosen]
    z_prior = {c: rng.standard_normal((n, latent_dim)).astype(np.float32) for c in (0, 1)}
    return {"seed": seed, "val_idx": val_idx, "val_speakers": {c: [str(spk[i]) for i in val_idx[c]] for c in (0, 1)},
            "z_prior": z_prior, "interp_seed": {c: seed + 100 + c for c in (0, 1)}}


def sample_panels(model, data: dict, draws: dict) -> dict:
    """{classe: {validation, reconstruction, prior, interp: (n, 16384)}} pour un modèle."""
    from generator_v3.api import decode, encode, generate
    out = {}
    for c in (0, 1):
        idx = draws["val_idx"][c]
        Xv = np.asarray(data["X_val"])[idx]
        yc = np.full(len(idx), c)
        z = draws["z_prior"][c]
        out[c] = {"validation": Xv, "reconstruction": decode(model, encode(model, Xv, yc), yc),
                  "prior": decode(model, z, np.full(len(z), c)),
                  "interp": generate(model, c, len(z), "interp", draws["interp_seed"][c])}
    return out


def _spec_axes():
    """Étendue des images : secondes (hop / sr) et indices de bandes mel ; plage dB gelée de preprocess_v3."""
    from preprocess_v3 import preprocess_v3 as pv
    cfg = pv.load_config(pv.CONFIG_PATH, require_frozen=True)
    p = cfg["params"]
    dur = p["window"]["W"] * p["stft"]["hop_length"] / p["target_sr"]
    return {"extent": [0.0, dur, 0, p["mel"]["n_mels"]], "db": (cfg["db_range"]["DB_MIN"], cfg["db_range"]["DB_MAX"]),
            "fmax": p["mel"]["fmax"]}


def _show(ax, x, ext, label_x=False, label_y=False, title=None):
    im = ax.imshow(np.asarray(x).reshape(128, 128), origin="lower", aspect="auto", cmap="magma", vmin=0.0,
                   vmax=1.0, extent=ext, interpolation="nearest")
    ax.set_xticks([0, 0.5, 1.0] if ext[1] > 1.0 else [0, round(ext[1] / 2, 2)])
    ax.set_yticks([0, 64, 128])
    ax.tick_params(labelsize=5, length=2)
    if not label_x:
        ax.set_xticklabels([])
    else:
        ax.set_xlabel("s", fontsize=6, labelpad=0)
    if not label_y:
        ax.set_yticklabels([])
    else:
        ax.set_ylabel("mel", fontsize=6, labelpad=0)
    if title:
        ax.set_title(title, fontsize=6, pad=2)
    return im


def plot_samples(panels_by_run: dict, draws: dict, path) -> dict:
    """samples_B.png. Par classe : une rangée de validation (commune), puis par modèle une rangée
    reconstruction | prior | interp (4 + 4 + 4). Netteté moyenne (définition A1) indiquée pour chaque groupe de 4."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from generator_v3.audit import sharpness
    ax_info = _spec_axes()
    ext = ax_info["extent"]
    runs = list(panels_by_run)
    n = len(draws["val_idx"][0])
    per = 1 + len(runs)
    ratios = [1] * per + [0.35] + [1] * per            # rangée vide entre les deux classes
    fig, axes = plt.subplots(len(ratios), 3 * n, figsize=(3 * n * 1.2, sum(ratios) * 1.6), squeeze=False,
                             gridspec_kw={"height_ratios": ratios})
    for ax in axes[per]:
        ax.axis("off")
    sharp = {}
    for ci, c in enumerate((0, 1)):
        base = ci * (per + 1)
        last = base + per - 1
        ref = panels_by_run[runs[0]][c]["validation"]
        s_val = sharpness(ref)
        sharp[f"{c}/validation"] = s_val
        for j in range(3 * n):
            ax = axes[base, j]
            if j < n:
                _show(ax, ref[j], ext, label_y=(j == 0))
                ax.set_xlabel(draws["val_speakers"][c][j], fontsize=5, labelpad=1)
            else:
                ax.axis("off")
        axes[base, 0].annotate(f"{'HC' if c == 0 else 'PD'} — 4 fenêtres de validation, locuteurs différents "
                               f"(netteté {s_val:.4f})", xy=(0, 1.08), xycoords="axes fraction", fontsize=8,
                               weight="bold")
        for ri, run in enumerate(runs):
            r = base + 1 + ri
            for gi, g in enumerate(("reconstruction", "prior", "interp")):
                X = panels_by_run[run][c][g]
                s = sharpness(X)
                sharp[f"{c}/{run}/{g}"] = s
                for j in range(n):
                    _show(axes[r, gi * n + j], X[j], ext, label_x=(r == last), label_y=(gi * n + j == 0))
                axes[r, gi * n].annotate(f"{run} — {g} (netteté {s:.4f})", xy=(0, 1.06), xycoords="axes fraction",
                                         fontsize=6.5)
    lo, hi = ax_info["db"]
    fig.suptitle(f"Échantillons (graine {draws['seed']} ; z prior communs aux modèles ; interp : ancres d'entraînement). "
                 f"Échelle [0, 1] = [{lo:.1f} ; {hi:.1f}] dB (plage gelée de preprocess_v3).\nAxes : secondes et "
                 f"bandes mel (0–{ax_info['fmax'] / 1000:.0f} kHz). Validation et entraînement du split 42 ; aucune "
                 f"donnée de test.", fontsize=8)
    sm = plt.cm.ScalarMappable(cmap="magma", norm=plt.Normalize(0, 1))
    fig.subplots_adjust(hspace=0.45, wspace=0.08, top=0.94, bottom=0.04, left=0.04, right=0.9)
    fig.colorbar(sm, cax=fig.add_axes([0.92, 0.35, 0.008, 0.3]), label="niveau normalisé")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return sharp


def nearest_train(G, X_train, y_train, cls_of_G, pool: int = DEFAULTS["audit"]["pool"]) -> tuple:
    """Fenêtre d'entraînement la plus proche (même classe, espace avg_pool2d(4), L2) : (indices globaux,
    distances). Mêmes fonctions que l'audit (pool_features, cdist)."""
    import torch
    from generator_v3.audit import min_dist, pool_features
    ft, fg = pool_features(X_train, pool), pool_features(G, pool)
    y_train, cls_of_G = np.asarray(y_train), np.asarray(cls_of_G)
    idx, dist = np.empty(len(fg), int), np.empty(len(fg))
    for c in np.unique(cls_of_G):
        m, ref_i = cls_of_G == c, np.flatnonzero(y_train == c)
        d = torch.cdist(torch.as_tensor(fg[m]), torch.as_tensor(ft[ref_i]))
        v, a = d.min(dim=1)
        idx[m], dist[m] = ref_i[a.numpy()], v.numpy()
        assert np.allclose(dist[m], min_dist(fg[m], ft[ref_i]))
    return idx, dist


def nn_pairs(model, data: dict, n_per_class: int = DEFAULTS["audit"]["n_per_class"], n_show: int = N_NN,
             seed: int = FIG_SEED) -> dict:
    """Pour chaque mode : échantillons de l'audit (mêmes graines que audit_run), plus proche voisin
    d'entraînement ; groupe « au hasard » (graine fixe, non trié) et groupe « les plus proches »."""
    from generator_v3.api import generate
    from generator_v3.audit import gen_seed
    run_seed = model.run_config["seed"]
    out = {}
    for mi, m in enumerate(MODES):
        G = np.concatenate([generate(model, c, n_per_class, m, gen_seed(run_seed, m, c)) for c in (0, 1)])
        cls = np.repeat([0, 1], n_per_class)
        nn_i, d = nearest_train(G, data["X_train"], data["y_train"], cls)
        rnd = np.random.default_rng(seed + 1 + mi).choice(len(G), size=n_show, replace=False)
        close = np.argsort(d, kind="stable")[:n_show]
        out[m] = {"groups": {"au hasard": [int(i) for i in rnd], "les plus proches": [int(i) for i in close]},
                  "G": G, "cls": cls, "nn": nn_i, "d": d}
    return out


def plot_nn_pairs(pairs: dict, X_train, path, run: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ext = _spec_axes()["extent"]
    rows = [(m, g) for m in pairs for g in pairs[m]["groups"]]
    n = max(len(v) for m in pairs for v in pairs[m]["groups"].values())
    fig, axes = plt.subplots(2 * len(rows), n, figsize=(n * 1.4, 2 * len(rows) * 1.35), squeeze=False)
    for ri, (m, g) in enumerate(rows):
        P = pairs[m]
        for j, i in enumerate(P["groups"][g]):
            _show(axes[2 * ri, j], P["G"][i], ext, label_y=(j == 0),
                  title=f"{'HC' if P['cls'][i] == 0 else 'PD'} n°{i % (len(P['G']) // 2)} — d = {P['d'][i]:.3f}")
            _show(axes[2 * ri + 1, j], np.asarray(X_train)[P["nn"][i]], ext, label_x=True, label_y=(j == 0),
                  title=f"entraînement n°{P['nn'][i]}")
        axes[2 * ri, 0].annotate(f"{m} — {g.upper()}" + (" (sélectionnés par distance minimale : non représentatifs)"
                                                          if g == "les plus proches" else " (graine fixe, non triés)"),
                                 xy=(0, 1.35), xycoords="axes fraction", fontsize=8, weight="bold")
    fig.suptitle(f"{run} : échantillon (rangée du haut) et fenêtre d'entraînement la plus proche (rangée du bas),\n"
                 f"même classe, espace avg_pool2d(4), distance L2. Aucune donnée de test.", fontsize=8)
    fig.subplots_adjust(hspace=0.9, wspace=0.1, top=0.92)
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------------
# A3.5 — essai à blanc de la règle C (graine 42 répétée 3 fois ; aucun gel)
# ------------------------------------------------------------------------------------------------------------
def dryrun_C(decision_B: dict, out_dir) -> dict:
    """Applique `decide_stage_C` à l'enregistrement de `tpool_l1_s42` répété 3 fois (simulation). N'écrit
    jamais `generator_v3_config.json` (aucun appel à freeze_config)."""
    rec = next(r for r in decision_B["records"] if r["run"] == NN_RUN)
    recs = [{**json.loads(json.dumps(rec)), "run": f"{rec['run']} (simulé {k})"} for k in (1, 2, 3)]
    res = decide_stage_C(recs)
    res.update(dryrun=True, note="ESSAI À BLANC : graine 42 répétée 3 fois ; aucune configuration gelée.")
    out_dir = Path(out_dir)
    write_json(res, out_dir / "decision_C_dryrun.json")
    write_report_C(res, [], out_dir / "report_C_dryrun.md", title="Essai à blanc de la règle C (A3.5)",
                   note="**ESSAI À BLANC** : l'enregistrement de `tpool_l1_s42` (étape B) est répété 3 fois pour "
                        "vérifier le fonctionnement de la règle. Ce n'est pas un résultat de l'étape C ; aucune "
                        "configuration n'est gelée.")
    return res


# ------------------------------------------------------------------------------------------------------------
# Enchaînements
# ------------------------------------------------------------------------------------------------------------
def prepare(out_root=None, n_nn_per_class: int = DEFAULTS["audit"]["n_per_class"], verbose=True) -> dict:
    """A3.0 – A3.6 : amendement A3, rapport complet de B, figures, essai à blanc. Aucun entraînement."""
    from generator_v3.data import load_vae_data
    from generator_v3.api import load
    out_root = Path(out_root or OUT_ROOT)
    before = protected_hashes_A3(out_root)
    ctx = context_A3(out_root, write=True)
    a3 = out_root / A3_DIR
    data = load_vae_data(42, "ablation", expected_pre_hash=ctx["pre_hash"])
    recs = {r["run"]: r for r in ctx["decision_B"]["records"]}
    metrics, checks = [], {}
    for run in B_RUNS:
        m = run_metrics(out_root / CYC_DIR / run, data, ctx["pre_hash"])
        checks[run] = {"decision": check_recomputed(m, recs[run]), "table": check_table(m)}
        metrics.append(m)
        if verbose:
            print(f"[A3] {run} : MSE {m['val_mse']:.5f}, KL {m['val_kl']:.1f}, AU {m['val_au']}, PSNR "
                  f"{m['val_psnr']:.2f}, SSIM {m['val_ssim']:.3f} — valeurs de B retrouvées")
    write_json({"metrics": metrics, "checks": checks}, a3 / "metrics_B_complete.json")
    draws = figure_draws(data)
    panels = {r: sample_panels(load(out_root / CYC_DIR / r / "best.pt", expected_pre_hash=ctx["pre_hash"]), data, draws)
              for r in FIG_RUNS}
    sharp = plot_samples(panels, draws, a3 / "samples_B.png")
    model = load(out_root / CYC_DIR / NN_RUN / "best.pt", expected_pre_hash=ctx["pre_hash"])
    pairs = nn_pairs(model, data, n_nn_per_class)
    plot_nn_pairs(pairs, data["X_train"], a3 / "nn_pairs_B.png", NN_RUN)
    write_json({"draws": {"seed": draws["seed"], "val_idx": draws["val_idx"], "val_speakers": draws["val_speakers"],
                          "z_prior_sha256": hashlib.sha256(np.concatenate([draws["z_prior"][c] for c in (0, 1)])
                                                           .tobytes()).hexdigest(),
                          "interp_seed": draws["interp_seed"]},
                "sharpness": sharp,
                "nn_pairs": {m: {g: [{"i": i, "class": int(p["cls"][i]), "train_idx": int(p["nn"][i]),
                                      "d": float(p["d"][i])} for i in idx] for g, idx in p["groups"].items()}
                             for m, p in pairs.items()}}, a3 / "figures_B.json")
    rep = write_report_B_complete(metrics, checks, ctx, a3 / "ablation_report_B_complete.md",
                                  {"échantillons": a3 / "samples_B.png", "plus proches voisins": a3 / "nn_pairs_B.png"})
    dry = dryrun_C(ctx["decision_B"], out_root / DRYRUN_DIR)
    check_protected_A3(before, out_root)
    if verbose:
        print(f"[A3] rapport : {rep}\n[A3] essai à blanc : {dry['winner']}\n[A3] runs/, runs_cyc/, amendA1/, "
              f"amendA2/ intacts. Étape C NON lancée.")
    return {"report": rep, "dryrun": dry, "metrics": metrics, "amendment": ctx["a3"]}


def run_stage_C_A3(out_root=None, verbose=True) -> list:
    """Étape C (À NE PAS lancer sans accord) : graines 42 (reprise de B, rien n'est recalculé), 43 et 44 ;
    audit d'origine et audit nul automatiques. Refusée si amendment_A3.json manque."""
    from generator_v3.pipeline_a2 import run_stage_cyc
    out_root = Path(out_root or OUT_ROOT)
    context_A3(out_root, write=False)
    before = protected_hashes_A3(out_root, runs_cyc_whole=False)
    done = run_stage_cyc("C", out_root, verbose=verbose)
    check_protected_A3(before, out_root)
    return done


def decide_C_A3(out_root=None, verbose=True) -> dict:
    """Décision C selon [GEN-A3-1], rapport complet, gel si un mode est retenu. Jamais recalculée."""
    from generator_v3.data import load_vae_data
    from generator_v3.pipeline_a2 import record_cyc, stage_configs_cyc
    out_root = Path(out_root or OUT_ROOT)
    ctx = context_A3(out_root, write=False)
    before = protected_hashes_A3(out_root, runs_cyc_whole=False)
    a3 = out_root / A3_DIR
    path = a3 / "decision_C_A3.json"
    if path.exists():
        print(f"[A3] {path.name} existe déjà : décision non recalculée")
        return _read(path)
    cfgs = stage_configs_cyc("C", out_root, ctx)
    runs = [run_name(c) for c in cfgs]
    recs = [record_cyc(out_root / CYC_DIR / r) for r in runs]
    if [r["seed"] for r in recs] != CONFIG_C["seeds"] or {(r["arch"], r["loss"]) for r in recs} != \
            {(CONFIG_C["arch"], CONFIG_C["loss"])}:
        raise A3Error(f"[A3] runs de C inattendus : {runs}")
    data = load_vae_data(42, "ablation", expected_pre_hash=ctx["pre_hash"])
    metrics = [run_metrics(out_root / CYC_DIR / r, data, ctx["pre_hash"]) for r in runs]
    res = decide_stage_C(recs)
    res.update(stage="C", protocol=PROTOCOL, amendments=ctx["amendments_all"], records=recs, runs=runs)
    write_json(res, path)
    if res["winner"]:
        fz = freeze_config(res, out_root, ctx["amendments_all"], ctx["pre_hash"], runs)
        res["steps"].append(f"Gel : {FROZEN_NAME} (frozen_hash {fz['frozen_hash'][:12]}…)")
        write_json(res, path)
    write_report_C(res, metrics, a3 / "ablation_report_C.md")
    check_protected_A3(before, out_root)
    for s in res["steps"]:
        print("-", s)
    if not res["winner"]:
        raise SystemExit(f"[A3] étape C : aucun mode retenu ; arrêt, aucune configuration gelée (voir {path})")
    return res


def train_final_A3(split_seed: int, out_root=None) -> dict:
    """Splits 0 à 3 (À NE PAS lancer sans accord) : configuration gelée (A1, A2, A3), max_epochs = 150, même
    calendrier de β, arrêt à E*."""
    from generator_v3.config import load_frozen
    from generator_v3.pipeline_a2 import train_final_cyc
    out_root = Path(out_root or OUT_ROOT)
    fz = load_frozen(out_root / FROZEN_NAME)
    a3 = load_amendment_A3(out_root)
    if fz.get("amendments", {}).get("A3") != a3["sha256"]:
        raise A3Error("[A3] configuration gelée sans le hash de l'amendement A3")
    return train_final_cyc(split_seed, out_root)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Amendement A3 du générateur v3")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "job-C", "decide-C", "final"):
        s = sub.add_parser(name)
        s.add_argument("--out", default=None)
        if name == "final":
            s.add_argument("--split", type=int, required=True, choices=DEFAULTS["plan"]["final_splits"])
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        prepare(a.out)
    elif a.cmd == "job-C":
        run_stage_C_A3(a.out)
    elif a.cmd == "decide-C":
        decide_C_A3(a.out)
    else:
        train_final_A3(a.split, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
