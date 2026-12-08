"""
[GEN-A2] Étapes B et C avec l'amendement A2 (POSTÉRIEUR à l'étape A et à A1) : protocole `cycle_end_v1`
(sélection d'époque en fin de cycle de β) et critère A1 obligatoire.

[GEN-A2-1] Après chaque entraînement : `audit_<run>.json` (mesure d'origine, rapportée en `nc_orig`) et
`audit_null_<run>.json` (critère A1, paramètres de `amendment_A1.json`), sur le point de contrôle retenu. La
décision refuse de s'exécuter si un audit nul manque ou si son `ckpt_sha256` ne correspond pas à `best.pt`.
`near_copy_rate ≤ 0,15` n'est plus utilisé dans B/C.

Plan (à lancer par l'utilisateur, pas ici) : tête `tpool` (décision A1) ; B : legacy, l1, sigma, sigma_ms,
sigma_ms_fb, graine 42, `legacy` ré-entraîné (le `tpool_legacy_s42` de `runs/` n'est pas réutilisé) ; arrêt si
ce `legacy` n'est pas éligible ; C : configuration gagnante, graines 42 (reprise de B), 43, 44.

    python generator_v3/pipeline_a2.py job --stage B        # 5 entraînements de 150 époques (runs_cyc/)
    python generator_v3/pipeline_a2.py decide --stage B
    python generator_v3/pipeline_a2.py job --stage C        # graines 43 et 44
    python generator_v3/pipeline_a2.py decide --stage C     # mode final, E*, gel generator_v3_config.json
"""
import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from generator_v3.config import DEFAULTS, FROZEN_NAME, MODES, OUT_ROOT, make_frozen, run_name, sha256_json, write_json
from generator_v3.cycle import (A2_DIR, CYC_DIR, PLAN_A2, PROTOCOL, SMOKE_DIR, A2Error, check_protected,
                                load_amendment_A1, protected_hashes, run_config_cyc, write_amendment_A2)

P = DEFAULTS


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def context(out_root) -> dict:
    """A2.0 : relit A1 (hash vérifié), écrit ou vérifie amendment_A2.json."""
    from generator_v3.config import preprocess_full_hash
    out_root = Path(out_root)
    a1 = load_amendment_A1(out_root)
    pre = preprocess_full_hash()
    if a1["preprocess_full_hash"] != pre:
        raise A2Error("[A2] full_hash de preprocess_v3 différent de celui de l'amendement A1")
    a2 = write_amendment_A2(out_root, a1["sha256"], pre)
    return {"a1": a1, "a2": a2, "pre_hash": pre, "amendments": {"A1": a1["sha256"], "A2": a2["sha256"]}}


def dirs(out_root, smoke: bool) -> dict:
    out_root = Path(out_root)
    runs = out_root / (SMOKE_DIR if smoke else CYC_DIR)
    return {"runs": runs, "decisions": runs if smoke else out_root / A2_DIR}


def head_from_A1(out_root) -> str:
    d = _read(Path(out_root) / "amendA1" / "decision_A_amended.json")
    w = (d.get("winner") or {}).get("arch")
    if w != PLAN_A2["head"]:
        raise A2Error(f"[A2] tête de la décision A1 = {w}, attendu {PLAN_A2['head']}")
    return w


def stage_configs_cyc(stage: str, out_root, ctx: dict, smoke: bool = False) -> list:
    head = head_from_A1(out_root)
    am = ctx["amendments"]
    if stage == "B":
        return [run_config_cyc(head, l, PLAN_A2["B"]["seed"], am, pre_hash=ctx["pre_hash"])
                for l in PLAN_A2["B"]["losses"]]
    if stage == "C":
        dB = _read(dirs(out_root, smoke)["decisions"] / "decision_B_cyc.json")
        if not dB.get("winner"):
            raise A2Error("[A2] décision B sans gagnant : étape C impossible")
        return [run_config_cyc(head, dB["winner"]["loss"], s, am, pre_hash=ctx["pre_hash"])
                for s in PLAN_A2["C"]["seeds"]]
    raise ValueError(stage)


# ------------------------------------------------------------------------------------------------------------
# A2.3 — entraînement + audits (mesure d'origine et critère A1) d'un run
# ------------------------------------------------------------------------------------------------------------
def null_audit_after_training(run_dir, data: dict, ctx: dict, verbose=True) -> dict:
    """Écrit `audit_<run>.json` (mesure d'origine) et `audit_null_<run>.json` (critère A1) dans le dossier du
    run, sur le point de contrôle retenu. Reprise : rien n'est recalculé si l'audit nul correspond à best.pt."""
    from generator_v3.amend_a1 import evaluate_run, file_sha256
    from generator_v3.audit import audit_run
    run_dir = Path(run_dir)
    path = run_dir / f"audit_null_{run_dir.name}.json"
    sha = file_sha256(run_dir / "best.pt")
    if path.exists() and _read(path).get("ckpt_sha256") == sha:
        if verbose:
            print(f"[REPRISE] audit nul de {run_dir.name} déjà fait")
        return _read(path)
    audit_run(run_dir, data=data, verbose=verbose)
    if _read(run_dir / "summary.json")["status"] != "done":
        out = {"run": run_dir.name, "status": "nan", "ckpt_sha256": sha, "modes": {},
               "config_hash": _read(run_dir / "summary.json")["config_hash"]}
        write_json(out, path)
        return out
    return evaluate_run(run_dir, data, run_dir, ctx["pre_hash"], p=ctx["a1"]["params"], expected={},
                        verbose=verbose)


def run_job_cyc(cfg: dict, out_root, ctx: dict, smoke: bool = False, max_epochs=None, verbose=True) -> dict:
    from generator_v3.data import load_vae_data
    from generator_v3.train import train_run_cycle_end
    d = dirs(out_root, smoke)
    data = load_vae_data(cfg["split_seed"], cfg["purpose"], expected_pre_hash=cfg["preprocess_full_hash"])
    s = train_run_cycle_end(cfg, data=data, runs_dir=d["runs"], max_epochs=max_epochs, verbose=verbose)
    a = null_audit_after_training(d["runs"] / run_name(cfg), data, ctx, verbose=verbose)
    return {"summary": s, "audit_null": a}


def run_stage_cyc(stage: str, out_root=None, smoke: bool = False, max_epochs=None, verbose=True) -> list:
    """Entraîne et audite les runs d'une étape. `max_epochs` n'est accepté qu'en essai de fumée."""
    if max_epochs is not None and not smoke:
        raise A2Error("[A2] max_epochs réservé à l'essai de fumée (runs_cyc/_smoke/)")
    out_root = Path(out_root or OUT_ROOT)
    before = protected_hashes(out_root)
    ctx = context(out_root)
    done = []
    for c in stage_configs_cyc(stage, out_root, ctx, smoke):
        print(f"[A2] étape {stage} : {run_name(c)} ({'fumée' if smoke else 'runs_cyc'})")
        done.append(run_job_cyc(c, out_root, ctx, smoke, max_epochs, verbose))
    check_protected(before, out_root)
    return done


# ------------------------------------------------------------------------------------------------------------
# A2.3 — décision B / C (critère A1 obligatoire)
# ------------------------------------------------------------------------------------------------------------
def record_cyc(run_dir, smoke: bool = False) -> dict:
    """Enregistrement d'un run `runs_cyc/` : contrôles inchangés (AU, NaN, plancher) + statut A1 par mode.
    Erreur si l'audit nul manque ou ne correspond pas au point de contrôle."""
    from generator_v3.amend_a1 import file_sha256
    run_dir = Path(run_dir)
    run = run_dir.name
    s_path, n_path = run_dir / "summary.json", run_dir / f"audit_null_{run}.json"
    if not s_path.exists() or not (run_dir / "best.pt").exists():
        raise A2Error(f"[A2] {run} : entraînement absent ou non terminé")
    if not n_path.exists():
        raise A2Error(f"[A2] {run} : audit_null_{run}.json absent : décision refusée")
    s, na = _read(s_path), _read(n_path)
    if na.get("ckpt_sha256") != file_sha256(run_dir / "best.pt"):
        raise A2Error(f"[A2] {run} : ckpt_sha256 de l'audit nul ≠ best.pt : décision refusée")
    if na.get("config_hash") != s["config_hash"] or s.get("protocol") != PROTOCOL:
        raise A2Error(f"[A2] {run} : audit ou protocole incohérent")
    if s.get("truncated") and not smoke:
        raise A2Error(f"[A2] {run} : run tronqué (essai de fumée) : décision refusée")
    e = P["eligibility"]
    best = s.get("best", {})
    checks = {"no_nan": s["status"] == "done", "au": best.get("val_au", 0) >= e["min_au"],
              "floor": s["floor_frac"] <= e["max_floor_frac"]}
    sel = next((c for c in s["candidates"] if c["cycle"] == s["selected_cycle"]), None)
    modes = {}
    for m in MODES:
        x = na["modes"].get(m)
        ok = bool(x) and x["finite"] and x["status"] == "ok"
        modes[m] = {"eligible": bool(all(checks.values()) and ok), "near_copy_ok": ok,
                    "status_A1": x["status"] if x else "absent", "fragile_A1": bool(x and x["fragile"]),
                    "nc_star": x["nc_star"] if x else None, "nc_star_ci95": x["nc_star_ci95"] if x else None,
                    "nc_orig": x["nc_orig"] if x else None}
    return {"run": run, "arch": s["arch"], "loss": s["loss"], "seed": s["seed"], "status": s["status"],
            "params_total": s["params_total"], "params_mu_only": s["params_mu_only"],
            "val_nelbo": sel["score"] if sel else best.get("val_nelbo"),
            "val_nelbo_at_checkpoint": best.get("val_nelbo"), "best_epoch": s["selected_epoch"],
            "selected_cycle": s["selected_cycle"], "stop_epoch": s["stop_epoch"], "floor_frac": s["floor_frac"],
            "train_time_s": s["train_time_s"], "gpu": s.get("gpu"), "val_mse": best.get("val_mse"),
            "val_kl": best.get("val_kl"), "val_au": best.get("val_au"), "checks": checks, "modes": modes,
            "eligible": any(v["eligible"] for v in modes.values())}


def decide_cyc(stage: str, out_root=None, smoke: bool = False) -> dict:
    """Règle de l'étape A inchangée (pipeline.choose) avec le critère A1. B : arrêt si `legacy` n'est pas
    éligible. C : mode final, E*, gel. Une décision existante n'est jamais recalculée."""
    from generator_v3.pipeline import choose
    if stage == "C" and not smoke:  # [GEN-A3-1] la règle de C est celle de l'amendement A3
        raise A2Error("[A2] décision C remplacée par l'amendement A3 : python generator_v3/amend_a3.py decide-C")
    out_root = Path(out_root or OUT_ROOT)
    before = protected_hashes(out_root)
    ctx = context(out_root)
    d = dirs(out_root, smoke)
    path = d["decisions"] / f"decision_{stage}_cyc.json"
    if path.exists():
        print(f"[A2] {path.name} existe déjà : décision non recalculée")
        return _read(path)
    recs = [record_cyc(d["runs"] / run_name(c), smoke) for c in stage_configs_cyc(stage, out_root, ctx, smoke)]
    if stage == "B":
        leg = next(r for r in recs if r["loss"] == "legacy")
        if not leg["eligible"]:
            res = {"winner": None, "steps": [f"{leg['run']} (référence legacy) non éligible "
                                             f"(contrôles {leg['checks']}, statuts A1 "
                                             f"{ {m: v['status_A1'] for m, v in leg['modes'].items()} }) : arrêt, "
                                             f"sans relâcher."]}
        else:
            res = choose(recs)
    else:
        res = decide_final_cyc(recs, out_root, ctx, d["decisions"] if smoke else out_root)
    res.update(stage=stage, protocol=PROTOCOL, amendments=ctx["amendments"], records=recs,
               note="Critère A1 (nc*) ; mesure d'origine (nc_orig) rapportée, non utilisée.")
    write_json(res, path)
    check_protected(before, out_root)
    for s in res["steps"]:
        print("-", s)
    if res.get("winner") is None:
        raise SystemExit(f"[A2] étape {stage} : aucun gagnant ; arrêt (voir {path})")
    return res


def decide_final_cyc(recs: list, out_root, ctx: dict, frozen_dir) -> dict:
    """Étape C : `prior` s'il est éligible sur les 3 graines et si son nc* moyen ne dépasse pas la borne haute
    moyenne de l'IC95 de nc*(interp) ; sinon `interp`. E* = médiane des fins de plateau retenues. Gel avec le
    protocole et les hashs de A1 et A2."""
    steps = [f"{r['run']} : éligible = {r['eligible']}, score = {r['val_nelbo']}, fin de cycle retenue = "
             f"{r['best_epoch']} (cycle {r['selected_cycle']})" for r in recs]
    if not all(r["eligible"] for r in recs):
        steps.append("Au moins une graine non éligible : arrêt, pas de gel.")
        return {"winner": None, "steps": steps}
    prior_ok = all(r["modes"]["prior"]["eligible"] for r in recs)
    nc_p = float(np.mean([r["modes"]["prior"]["nc_star"] for r in recs])) if prior_ok else None
    hi_i = float(np.mean([r["modes"]["interp"]["nc_star_ci95"][1] for r in recs])) \
        if all(r["modes"]["interp"]["nc_star_ci95"] for r in recs) else None
    mode = "prior" if (prior_ok and hi_i is not None and nc_p <= hi_i) else "interp"
    if mode == "interp" and not all(r["modes"]["interp"]["eligible"] for r in recs):
        steps.append("interp non éligible sur les 3 graines et prior non retenu : arrêt, pas de gel.")
        return {"winner": None, "steps": steps}
    steps.append(f"prior éligible sur les 3 graines : {prior_ok} ; nc* moyen prior {nc_p} ; borne haute moyenne "
                 f"IC95 nc* interp {hi_i} ⇒ mode {mode}")
    e_star = int(np.median([r["best_epoch"] for r in recs]))
    steps.append(f"E* = médiane des fins de plateau {[r['best_epoch'] for r in recs]} = {e_star}")
    w = recs[0]
    fz = make_frozen(w["arch"], w["loss"], mode, e_star, pre_hash=ctx["pre_hash"],
                     provenance={"stage_C_runs": [r["run"] for r in recs], "mode_rule": steps[-2]})
    fz.pop("frozen_hash")
    fz.update(protocol=PROTOCOL, amendments=ctx["amendments"], selection="fin de cycle de β (cycle_end_v1)")
    fz["frozen_hash"] = sha256_json(fz)
    write_json(fz, Path(frozen_dir) / FROZEN_NAME)
    steps.append(f"Gel : {FROZEN_NAME} (frozen_hash {fz['frozen_hash'][:12]}…)")
    return {"winner": {"arch": w["arch"], "loss": w["loss"], "mode": mode, "E_star": e_star}, "steps": steps}


def train_final_cyc(split_seed: int, out_root=None) -> dict:
    """Splits 0 à 3 (NE PAS lancer sans accord) : configuration gelée, même calendrier de β, arrêt à E*."""
    from generator_v3.config import load_frozen
    from generator_v3.train import train_run_cycle_end
    out_root = Path(out_root or OUT_ROOT)
    fz = load_frozen(out_root / FROZEN_NAME)
    if fz.get("protocol") != PROTOCOL:
        raise A2Error("[A2] configuration gelée sans protocole cycle_end_v1")
    assert split_seed in P["plan"]["final_splits"]
    cfg = run_config_cyc(fz["arch"], fz["loss"], 42, fz["amendments"], split_seed=split_seed, purpose="final",
                         fixed_epochs=fz["E_star"], pre_hash=fz["preprocess_full_hash"])
    return train_run_cycle_end(cfg, runs_dir=out_root / CYC_DIR)


def main(argv=None) -> int:
    from generator_v3.report_a2 import write_report_cyc
    ap = argparse.ArgumentParser(description="Étapes B et C, amendement A2 (cycle_end_v1 + critère A1)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("job", "decide", "report"):
        s = sub.add_parser(name)
        s.add_argument("--stage", choices=["B", "C"], required=True)
        s.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "job":
        run_stage_cyc(a.stage, a.out)
    elif a.cmd == "decide":
        try:
            decide_cyc(a.stage, a.out)
        finally:
            print(write_report_cyc(a.stage, a.out))
    else:
        print(write_report_cyc(a.stage, a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
