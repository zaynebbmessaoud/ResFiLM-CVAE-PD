"""
G6-G7. Plan d'ablation (§2.7), règle de décision, gel de la configuration, rapport, entraînement des splits
de confirmation. Les travaux d'une étape peuvent être répartis sur plusieurs sessions Colab (`--session k
--n-sessions n`) qui écrivent dans le même dossier Drive partagé : chaque session ne touche qu'à ses propres
dossiers `runs/<run>/`. Les décisions (`decide`) sont déterministes et peuvent être lancées par n'importe quelle
session une fois tous les runs de l'étape terminés.

Règle de décision, déclarée AVANT toute exécution et appliquée telle quelle (aucun seuil ajusté) :
  - un couple (run, mode) est éligible si : AU ≥ 10 (au meilleur point) ; near_copy_rate ≤ 0,15 ; aucun NaN
    (entraînement et échantillons) ; plancher σ_min actif sur ≤ 5 % des pas ;
  - un run est éligible si au moins un de ses deux modes l'est (`val_nelbo` ne dépend pas du mode) ;
  - choix : parmi les runs éligibles, plus faible `val_nelbo` ; si plusieurs sont à moins de 1 % (relatif) du
    meilleur, le plus petit en nombre total de paramètres ; aucun éligible ⇒ arrêt et rapport ;
  - A : arch ∈ {legacy, gap, tpool}, loss = legacy ; B : la tête gagnante de A avec loss ∈ {l1, sigma, sigma_ms,
    sigma_ms_fb}, `legacy` repris de A ; C : la configuration gagnante, seeds 42 (repris de B), 43, 44 ;
  - mode final : `prior` s'il est éligible (moyenne des 3 seeds) et que son near_copy_rate moyen ne dépasse pas
    la borne haute moyenne de l'IC95 de `interp` ; sinon `interp` ;
  - E* = médiane des meilleures époques des 3 seeds de C.
"""
import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from generator_v3.config import (DEFAULTS, FROZEN_NAME, MODES, OUT_ROOT, load_frozen, make_frozen, run_config,
                                 run_name, write_json)

P = DEFAULTS


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stage_configs(stage: str, out_root) -> list:
    """Configurations d'entraînement d'une étape (dépend des décisions précédentes)."""
    out_root = Path(out_root)
    plan = P["plan"]
    if stage == "A":
        return [run_config(a, plan["A"]["loss"], plan["A"]["seed"]) for a in plan["A"]["archs"]]
    if stage == "B":
        dA = _read(out_root / "decision_A.json")
        return [run_config(dA["winner"]["arch"], l, plan["B"]["seed"]) for l in plan["B"]["losses"]]
    if stage == "C":
        dB = _read(out_root / "decision_B.json")
        return [run_config(dB["winner"]["arch"], dB["winner"]["loss"], s) for s in plan["C"]["seeds"]]
    raise ValueError(stage)


def stage_runs(stage: str, out_root) -> list:
    """Runs dont dépend la décision de l'étape (B reprend `legacy` de A ; C reprend seed 42 de B ou A)."""
    names = [run_name(c) for c in stage_configs(stage, out_root)]
    if stage == "B":
        dA = _read(Path(out_root) / "decision_A.json")
        names = [f"{dA['winner']['arch']}_legacy_s{P['plan']['A']['seed']}"] + names
    return names


def assigned(configs: list, session: int, n_sessions: int) -> list:
    """Répartition fixe : la session k (1..n) prend les travaux k, k+n, k+2n, … de la liste."""
    assert 1 <= session <= n_sessions
    return configs[session - 1::n_sessions]


def run_job(cfg: dict, out_root, verbose=True, max_epochs=None) -> dict:
    from generator_v3.audit import audit_run
    from generator_v3.data import load_vae_data
    from generator_v3.train import train_run
    data = load_vae_data(cfg["split_seed"], cfg["purpose"], expected_pre_hash=cfg["preprocess_full_hash"])
    s = train_run(cfg, data=data, out_root=out_root, verbose=verbose, max_epochs=max_epochs)
    a = audit_run(Path(out_root) / "runs" / run_name(cfg), data=data, verbose=verbose)
    return {"summary": s, "audit": a}


def run_stage(stage: str, session: int, n_sessions: int, out_root=None, max_epochs=None) -> list:
    out_root = Path(out_root or OUT_ROOT)
    cfgs = assigned(stage_configs(stage, out_root), session, n_sessions)
    if not cfgs:
        print(f"[GEN] étape {stage} : aucun travail pour la session {session}/{n_sessions}")
    done = []
    for c in cfgs:
        print(f"[GEN] étape {stage}, session {session}/{n_sessions} : {run_name(c)}")
        done.append(run_job(c, out_root, max_epochs=max_epochs))
    return done


def stage_status(stage: str, n_sessions: int = 4, out_root=None) -> list:
    """État des runs d'une étape (lecture seule) : session attribuée, entraînement et audit terminés."""
    out_root = Path(out_root or OUT_ROOT)
    cfgs = stage_configs(stage, out_root)
    rows = []
    for i, c in enumerate(cfgs):
        d = out_root / "runs" / run_name(c)
        s = _read(d / "summary.json")["status"] if (d / "summary.json").exists() else "absent"
        rows.append({"run": run_name(c), "session": i % n_sessions + 1, "train": s,
                     "audit": (d / f"audit_{run_name(c)}.json").exists(),
                     "last_epoch_logged": (sum(1 for _ in open(d / "log.csv", encoding="utf-8")) - 1)
                     if (d / "log.csv").exists() else 0})
    for r in rows:
        print(f"  {r['run']:<28} session {r['session']} | entraînement : {r['train']:<7} | audit : {r['audit']} | "
              f"époques journalisées : {r['last_epoch_logged']}")
    return rows


# ------------------------------------------------------------------------------------------------------------
# Règle de décision
# ------------------------------------------------------------------------------------------------------------
def run_record(run: str, out_root) -> dict:
    d = Path(out_root) / "runs" / run
    if not (d / "summary.json").exists() or not (d / f"audit_{run}.json").exists():
        raise FileNotFoundError(f"[GEN] {run} : entraînement ou audit absent (autre session pas terminée, ou "
                                f"Drive pas encore synchronisé)")
    s, a = _read(d / "summary.json"), _read(d / f"audit_{run}.json")
    if a["config_hash"] != s["config_hash"]:
        raise RuntimeError(f"[GEN] {run} : audit d'une autre configuration")
    e = P["eligibility"]
    best = s.get("best", {})
    common = {"no_nan": s["status"] == "done", "au": best.get("val_au", 0) >= e["min_au"],
              "floor": s["floor_frac"] <= e["max_floor_frac"]}
    modes = {}
    for m in MODES:
        am = a["modes"].get(m)
        ok_m = bool(am) and am["finite"] and am["near_copy_rate"] <= e["max_near_copy"]
        modes[m] = {"eligible": bool(all(common.values()) and ok_m), "near_copy_ok": bool(ok_m),
                    **({k: am[k] for k in ("near_copy_rate", "near_copy_ci95", "r", "diversity_ratio",
                                           "median_d_gen", "median_d_val")} if am else {})}
    return {"run": run, "arch": s["arch"], "loss": s["loss"], "seed": s["seed"], "status": s["status"],
            "params_total": s["params_total"], "params_mu_only": s["params_mu_only"],
            "val_nelbo": best.get("val_nelbo"), "best_epoch": s["best_epoch"], "stop_epoch": s["stop_epoch"],
            "floor_frac": s["floor_frac"], "train_time_s": s["train_time_s"], "gpu": s.get("gpu"),
            "val_mse": best.get("val_mse"), "val_psnr": best.get("val_psnr"), "val_ssim": best.get("val_ssim"),
            "val_kl": best.get("val_kl"), "val_au": best.get("val_au"),
            "checks": common, "modes": modes, "eligible": any(v["eligible"] for v in modes.values())}


def choose(records: list) -> dict:
    """Plus faible val_nelbo parmi les éligibles ; à moins de 1 % du meilleur, le plus petit en paramètres."""
    steps = []
    elig = [r for r in records if r["eligible"]]
    for r in records:
        steps.append(f"{r['run']} : éligible = {r['eligible']} (contrôles {r['checks']}, "
                     f"quasi-copies ok : { {m: v['near_copy_ok'] for m, v in r['modes'].items()} }), "
                     f"val_nelbo = {r['val_nelbo']}")
    if not elig:
        steps.append("Aucune configuration éligible : arrêt (les seuils ne sont pas relâchés).")
        return {"winner": None, "steps": steps}
    best = min(elig, key=lambda r: r["val_nelbo"])
    tol = P["eligibility"]["tie_rel"] * abs(best["val_nelbo"])
    close = [r for r in elig if r["val_nelbo"] - best["val_nelbo"] <= tol]
    winner = min(close, key=lambda r: (r["params_total"], r["val_nelbo"]))
    steps.append(f"Plus faible val_nelbo : {best['run']} ({best['val_nelbo']:.6f}) ; à moins de 1 % : "
                 f"{[r['run'] for r in close]} ; retenu (plus petit en paramètres) : {winner['run']}")
    return {"winner": {"run": winner["run"], "arch": winner["arch"], "loss": winner["loss"]}, "steps": steps}


def decide(stage: str, out_root=None) -> dict:
    out_root = Path(out_root or OUT_ROOT)
    path = out_root / f"decision_{stage}.json"
    if path.exists():
        print(f"[GEN] {path.name} existe déjà : décision non recalculée")
        return _read(path)
    recs = [run_record(r, out_root) for r in stage_runs(stage, out_root)]
    if stage in ("A", "B"):
        res = choose(recs)
    else:
        res = decide_final(recs, out_root)
    res.update(stage=stage, records=recs)
    write_json(res, path)
    for s in res["steps"]:
        print("  -", s)
    if res.get("winner") is None:
        raise SystemExit(f"[GEN] étape {stage} : aucune configuration éligible ; arrêt (voir {path})")
    return res


def decide_final(recs: list, out_root) -> dict:
    """Étape C : mode final, E*, gel."""
    e = P["eligibility"]
    steps = [f"{r['run']} : éligible = {r['eligible']}, val_nelbo = {r['val_nelbo']}, meilleure époque = "
             f"{r['best_epoch']}" for r in recs]
    nc = {m: float(np.mean([r["modes"][m]["near_copy_rate"] for r in recs])) for m in MODES}
    hi_interp = float(np.mean([r["modes"]["interp"]["near_copy_ci95"][1] for r in recs]))
    common_ok = all(all(r["checks"].values()) for r in recs)
    prior_ok = common_ok and all(r["modes"]["prior"].get("near_copy_rate", 1) <= e["max_near_copy"] for r in recs) \
        and nc["prior"] <= e["max_near_copy"]
    mode = "prior" if (prior_ok and nc["prior"] <= hi_interp) else "interp"
    steps.append(f"near_copy moyen : prior {nc['prior']:.4f}, interp {nc['interp']:.4f} (borne haute IC95 moyenne "
                 f"{hi_interp:.4f}) ; prior éligible sur les 3 seeds : {prior_ok} ⇒ mode {mode}")
    e_star = int(np.median([r["best_epoch"] for r in recs]))
    steps.append(f"E* = médiane des meilleures époques {[r['best_epoch'] for r in recs]} = {e_star}")
    if not any(r["eligible"] for r in recs):
        steps.append("Aucun seed éligible : arrêt, pas de gel.")
        return {"winner": None, "steps": steps}
    w = recs[0]
    fz = make_frozen(w["arch"], w["loss"], mode, e_star,
                     provenance={"stage_C_runs": [r["run"] for r in recs], "mode_rule": steps[-2]})
    write_json(fz, Path(out_root) / FROZEN_NAME)
    steps.append(f"Gel : {FROZEN_NAME} (frozen_hash {fz['frozen_hash'][:12]}…)")
    return {"winner": {"arch": w["arch"], "loss": w["loss"], "mode": mode, "E_star": e_star}, "steps": steps}


# ------------------------------------------------------------------------------------------------------------
# Rapport
# ------------------------------------------------------------------------------------------------------------
def _f(v, nd=4):
    return "—" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def write_report(out_root=None) -> Path:
    out_root = Path(out_root or OUT_ROOT)
    lines = ["# Générateur v3 — rapport d'ablation (split 42, validation)", "",
             "Toutes les valeurs viennent des fichiers `runs/*/summary.json` et `audit_*.json`. Aucune mesure sur "
             "le test.", ""]
    hdr = ("| Run | Param. total (μ seul) | val_nelbo | MSE | PSNR | SSIM | KL (nats) | AU | mode | near_copy [IC95] "
           "| r | diversité | époque (arrêt) | plancher σ | temps (min) | éligible |")
    lines += [hdr, "|" + "---|" * 16]
    runs = sorted(p.name for p in (out_root / "runs").glob("*") if (p / f"audit_{p.name}.json").exists())
    for run in runs:
        r = run_record(run, out_root)
        for m in MODES:
            mm = r["modes"][m]
            ci = mm.get("near_copy_ci95")
            lines.append(
                f"| {run} | {r['params_total'] / 1e6:.2f} M ({r['params_mu_only'] / 1e6:.2f} M) | {_f(r['val_nelbo'])} "
                f"| {_f(r['val_mse'], 5)} | {_f(r['val_psnr'], 2)} | {_f(r['val_ssim'], 3)} | {_f(r['val_kl'], 1)} "
                f"| {r['val_au']} | {m} | {_f(mm.get('near_copy_rate'), 3)}"
                f"{f' [{ci[0]:.3f} ; {ci[1]:.3f}]' if ci else ''} | {_f(mm.get('r'), 3)} "
                f"| {_f(mm.get('diversity_ratio'), 3)} | {r['best_epoch']} ({r['stop_epoch']}) "
                f"| {r['floor_frac']:.3f} | {r['train_time_s'] / 60:.1f} | {mm['eligible']} |")
    for st in ("A", "B", "C"):
        p = out_root / f"decision_{st}.json"
        lines += ["", f"## Décision {st}", ""]
        if p.exists():
            d = _read(p)
            lines += [f"- {s}" for s in d["steps"]] + ["", f"Retenu : `{d.get('winner')}`"]
        else:
            lines.append("Pas encore prise.")
    if (out_root / "decision_C.json").exists():
        lines += ["", "## Configuration finale sur 3 seeds (moyenne, min – max)", ""]
        recs = _read(out_root / "decision_C.json")["records"]
        for k in ("val_nelbo", "val_kl", "val_au", "val_ssim"):
            v = np.array([r[k] for r in recs], float)
            lines.append(f"- {k} : {v.mean():.4f} ({v.min():.4f} – {v.max():.4f})")
        for m in MODES:
            for k in ("near_copy_rate", "diversity_ratio", "r"):
                v = np.array([r["modes"][m][k] for r in recs], float)
                lines.append(f"- {m}, {k} : {v.mean():.4f} ({v.min():.4f} – {v.max():.4f})")
            cis = [r["modes"][m]["near_copy_ci95"] for r in recs]
            lines.append(f"- {m}, IC95 near_copy par seed : {[[round(a, 3), round(b, 3)] for a, b in cis]}")
    path = out_root / "ablation_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ------------------------------------------------------------------------------------------------------------
# Splits de confirmation (NE PAS lancer sans accord)
# ------------------------------------------------------------------------------------------------------------
def train_final(split_seed: int, out_root=None, frozen_path=None, max_epochs=None) -> dict:
    """Entraîne la configuration gelée sur TOUS les locuteurs d'entraînement du split pendant E* époques.
    Bloqué (HashMismatch) si la configuration gelée a été modifiée sans recalcul de son hash."""
    from generator_v3.train import train_run
    out_root = Path(out_root or OUT_ROOT)
    fz = load_frozen(frozen_path or out_root / FROZEN_NAME)
    assert split_seed in P["plan"]["final_splits"], "splits de confirmation : 0 à 3"
    cfg = run_config(fz["arch"], fz["loss"], 42, split_seed=split_seed, purpose="final",
                     fixed_epochs=fz["E_star"], pre_hash=fz["preprocess_full_hash"])
    s = train_run(cfg, out_root=out_root, max_epochs=max_epochs)
    s["generation_mode"] = fz["mode"]
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Générateur v3 : étapes d'ablation, décisions, rapport, splits")
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("job", help="entraîner + auditer les runs d'une étape attribués à cette session")
    j.add_argument("--stage", choices=["A", "B", "C"], required=True)
    j.add_argument("--session", type=int, default=1)
    j.add_argument("--n-sessions", type=int, default=1)
    d = sub.add_parser("decide", help="appliquer la règle de décision d'une étape")
    d.add_argument("--stage", choices=["A", "B", "C"], required=True)
    sub.add_parser("report", help="écrire ablation_report.md")
    f = sub.add_parser("final", help="splits 0 à 3 avec la configuration gelée (NE PAS lancer sans accord)")
    f.add_argument("--split-seed", type=int, required=True)
    for s in sub.choices.values():
        s.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "job":
        run_stage(a.stage, a.session, a.n_sessions, a.out)
    elif a.cmd == "decide":
        decide(a.stage, a.out)
    elif a.cmd == "report":
        print(write_report(a.out))
    elif a.cmd == "final":
        train_final(a.split_seed, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
