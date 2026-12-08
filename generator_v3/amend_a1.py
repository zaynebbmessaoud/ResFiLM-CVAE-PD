"""
[GEN-A1] Amendement A1 du générateur v3 : correction de la mesure de quasi-copie, POSTÉRIEURE au résultat de
l'étape A (décision : aucune configuration éligible). Ce n'est pas une règle prévue à l'avance.

Aucun entraînement : les points de contrôle `runs/{legacy,gap,tpool}_legacy_s42/best.pt` sont lus en lecture
seule. Le test n'est jamais chargé (entraînement : 70 locuteurs, validation : 10 locuteurs du split 42).
Les fichiers de l'étape A (`decision_A.json`, `ablation_report.md`, `audit_<run>.json`) ne sont pas écrasés :
toutes les sorties vont dans `<GENERATOR_V3_OUT>/amendA1/`. L'étape B n'est PAS lancée.

    python generator_v3/amend_a1.py            # A1.0 à A1.5 sur les 3 runs, puis arrêt
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from generator_v3.audit import gen_seed, memorization_audit
from generator_v3.config import DEFAULTS, MODES, OUT_ROOT, HashMismatch, check_run_config, write_json

# Contrôle du §2.1 : valeurs de l'étape A (near_copy_rate, r), à retrouver à ±0,005. Elles servent seulement à
# vérifier que les bons points de contrôle sont rechargés.
EXPECTED_A = {
    "legacy_legacy_s42": {"interp": (0.856, 0.703), "prior": (0.733, 0.733)},
    "gap_legacy_s42": {"interp": (0.804, 0.709), "prior": (0.783, 0.717)},
    "tpool_legacy_s42": {"interp": (0.842, 0.690), "prior": (0.751, 0.715)},
}
EXPECTED_MEDIAN_D_VAL = 3.1618
ORIG_TOL = 0.005
RUNS = list(EXPECTED_A)


class A1Stop(RuntimeError):
    """Arrêt de l'amendement : point de contrôle absent, hash différent ou mesure d'origine non retrouvée."""


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------------------
# A1.0 — chargement et contrôle
# ------------------------------------------------------------------------------------------------------------
def check_run(run_dir, pre_hash: str) -> dict:
    """Vérifie les fichiers d'un run de l'étape A (lecture seule) : présence, config_hash identique dans
    run_config.json, summary.json, audit_<run>.json et best.pt, full_hash de preprocess_v3 identique."""
    import torch
    run_dir = Path(run_dir)
    files = {k: run_dir / f for k, f in (("config", "run_config.json"), ("summary", "summary.json"),
                                          ("audit", f"audit_{run_dir.name}.json"), ("ckpt", "best.pt"))}
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise A1Stop(f"[A1] fichiers absents : {missing}")
    cfg, summ, aud = _read(files["config"]), _read(files["summary"]), _read(files["audit"])
    try:
        check_run_config(cfg)
    except HashMismatch as e:
        raise A1Stop(f"[A1] {run_dir.name} : {e}")
    ck = torch.load(files["ckpt"], map_location="cpu", weights_only=False)
    hashes = {"run_config": cfg["config_hash"], "summary": summ["config_hash"], "audit": aud["config_hash"],
              "best.pt": ck["config_hash"], "best.pt/run_config": ck["run_config"]["config_hash"]}
    if len(set(hashes.values())) != 1:
        raise A1Stop(f"[A1] {run_dir.name} : config_hash différents {hashes}")
    pre = {"run_config": cfg["preprocess_full_hash"], "summary": summ["preprocess_full_hash"],
           "best.pt": ck["preprocess_full_hash"], "données": pre_hash}
    if len(set(pre.values())) != 1:
        raise A1Stop(f"[A1] {run_dir.name} : full_hash de preprocess_v3 différents {pre}")
    if summ["status"] != "done":
        raise A1Stop(f"[A1] {run_dir.name} : statut {summ['status']}")
    return {"config_hash": cfg["config_hash"], "preprocess_full_hash": pre_hash, "summary": summ, "audit": aud,
            "ckpt_sha256": file_sha256(files["ckpt"])}


def original_audit(model, data: dict, seed: int, n_per_class: int = DEFAULTS["audit"]["n_per_class"]) -> tuple:
    """[GEN-A1] §2.1 : mesure d'origine recalculée avec la fonction existante et les mêmes graines.
    Renvoie (échantillons générés par mode, résultats par mode)."""
    from generator_v3.api import generate
    gens, res = {}, {}
    for m in MODES:
        gens[m] = {c: generate(model, c, n_per_class, m, gen_seed(seed, m, c)) for c in (0, 1)}
        res[m] = memorization_audit(gens[m], data["X_train"], data["y_train"], data["X_val"], data["y_val"],
                                    data["meta_val"]["speaker_id"].to_numpy())
    return gens, res


def compare_original(run: str, recomputed: dict, stored_audit: dict, expected=EXPECTED_A, tol=ORIG_TOL) -> dict:
    """Écarts entre la mesure recalculée et (a) `audit_<run>.json`, (b) le tableau du §1. Arrêt si > tol."""
    diffs = {}
    for m in MODES:
        rc, st = recomputed[m], stored_audit["modes"][m]
        for k in ("near_copy_rate", "r", "median_d_val"):
            diffs[f"{m}/{k}/audit_json"] = abs(rc[k] - st[k])
        if run in expected:
            nc, r = expected[run][m]
            diffs[f"{m}/near_copy_rate/tableau"] = abs(rc["near_copy_rate"] - nc)
            diffs[f"{m}/r/tableau"] = abs(rc["r"] - r)
            diffs[f"{m}/median_d_val/tableau"] = abs(rc["median_d_val"] - EXPECTED_MEDIAN_D_VAL)
    worst = max(diffs, key=diffs.get)
    if diffs[worst] > tol:
        raise A1Stop(f"[A1] {run} : mesure d'origine non retrouvée ({worst} : écart {diffs[worst]:.4f} > {tol}) ; "
                     f"mauvais point de contrôle ?")
    return {"max_abs_diff": float(diffs[worst]), "worst": worst, "diffs": {k: float(v) for k, v in diffs.items()}}


# ------------------------------------------------------------------------------------------------------------
# A1.1 – A1.2 — références nulles et critère amendé pour un run
# ------------------------------------------------------------------------------------------------------------
def evaluate_run(run_dir, data: dict, out_dir, pre_hash: str, p: dict = None,
                 n_per_class: int = DEFAULTS["audit"]["n_per_class"], expected=EXPECTED_A, verbose=True) -> dict:
    """Ré-évaluation d'un run de l'étape A (aucun entraînement). Écrit `audit_null_<run>.json` dans out_dir."""
    from generator_v3.api import load
    from generator_v3.audit import (A1_PARAMS, near_copy_vs_null, null_cross_check, null_interp_val,
                                    null_rec_val)
    p = A1_PARAMS if p is None else p
    run_dir = Path(run_dir)
    run = run_dir.name
    chk = check_run(run_dir, pre_hash)
    model = load(run_dir / "best.pt", expected_pre_hash=pre_hash)
    seed = model.run_config["seed"]
    gens, orig = original_audit(model, data, seed, n_per_class)
    cmp_ = compare_original(run, orig, chk["audit"], expected)
    if verbose:
        print(f"[A1] {run} : mesure d'origine retrouvée (écart max {cmp_['max_abs_diff']:.2e}, {cmp_['worst']})")
    Xv, yv = data["X_val"], np.asarray(data["y_val"])
    spk = data["meta_val"]["speaker_id"].to_numpy()
    rec = null_rec_val(model, Xv, yv)
    nulls = {"N1": {"X": {c: rec[yv == c] for c in (0, 1)}, "speakers": {c: spk[yv == c] for c in (0, 1)}},
             "N2": {"X": null_interp_val(model, Xv, yv, p["n_interp_null"], p["seed"]), "speakers": None}}
    modes = {}
    for m in MODES:
        r = near_copy_vs_null(gens[m], nulls, data["X_train"], data["y_train"], p)
        r["nc_orig"] = orig[m]["near_copy_rate"]
        r["nc_orig_ci95"] = orig[m]["near_copy_ci95"]
        r["r_orig"] = orig[m]["r"]
        r["finite"] = bool(all(np.isfinite(g).all() for g in gens[m].values()))
        modes[m] = r
        if verbose:
            def f(k):
                v = r["refs"][k]
                return "écartée" if v["dropped"] else f"{v['nc']:.3f} (netteté {v['sharp_ratio']:.2f})"
            print(f"[A1] {run} {m}: nc_orig {r['nc_orig']:.3f} | N1 {f('N1')} | N2 {f('N2')} | {r['status']}"
                  f"{' (fragile)' if r['fragile'] else ''}")
    cross = null_cross_check(nulls, data["X_train"], data["y_train"], p)
    comp = recon_complements(model, data)
    comp["val_nelbo_logged"] = chk["summary"].get("best", {}).get("val_nelbo")  # contrôle du recalcul
    if file_sha256(run_dir / "best.pt") != chk["ckpt_sha256"]:
        raise A1Stop(f"[A1] {run} : best.pt modifié pendant la ré-évaluation")
    out = {"run": run, "config_hash": chk["config_hash"], "preprocess_full_hash": pre_hash,
           "ckpt_sha256": chk["ckpt_sha256"], "original_check": cmp_, "modes": modes, "cross_check": cross,
           "complements": {k: v for k, v in comp.items() if k != "val_mse_per_window"},
           "val_mse_per_window": comp["val_mse_per_window"], "params": p, "n_per_class": n_per_class}
    write_json(out, Path(out_dir) / f"audit_null_{run}.json")
    return out


# ------------------------------------------------------------------------------------------------------------
# A1.3 — compléments informatifs (aucune décision n'en dépend)
# ------------------------------------------------------------------------------------------------------------
def recon_complements(model, data: dict) -> dict:
    """Écart d'apprentissage (MSE par μ, entraînement contre validation) et décomposition de val_nelbo :
    val_nelbo = log σ_c + MSE/(2σ_c²) + KL/D (moyenne sur les fenêtres de validation)."""
    import math
    import torch
    from generator_v3.losses import kl_per_sample
    from generator_v3.train import decode_batches, encode_batches
    dev = next(model.parameters()).device
    sigma_c = model.run_config["params"]["loss"]["sigma_c"]

    def per_window(X, y):
        mu, lv = encode_batches(model, X, np.asarray(y), dev)
        rec = decode_batches(model, mu, np.asarray(y), dev)
        mse = (rec - torch.as_tensor(np.asarray(X), dtype=torch.float32)).pow(2).mean(dim=1).numpy()
        return mse.astype(np.float64), kl_per_sample(mu, lv).numpy().astype(np.float64)

    mse_tr, _ = per_window(data["X_train"], data["y_train"])
    mse_v, kl_v = per_window(data["X_val"], data["y_val"])
    D = data["X_val"].shape[1]
    const, quad, klt = math.log(sigma_c), mse_v / (2.0 * sigma_c ** 2), kl_v / D
    return {"train_mse": float(mse_tr.mean()), "val_mse": float(mse_v.mean()),
            "val_over_train_mse": float(mse_v.mean() / mse_tr.mean()),
            "val_nelbo_recomputed": float(np.mean(const + quad + klt)), "nelbo_const_log_sigma_c": const,
            "nelbo_rec_quadratic": float(quad.mean()), "nelbo_kl_over_D": float(klt.mean()),
            "val_mse_per_window": mse_v.tolist()}


def mse_diff_ci(mse_by_run: dict, speakers, B: int, seed: int) -> dict:
    """Différence de MSE de validation (par fenêtre) entre chaque run et le meilleur (plus faible MSE), IC95
    bootstrap par cluster de locuteurs de validation (fenêtres appariées)."""
    from generator_v3.audit import cluster_resample
    m = {k: np.asarray(v, np.float64) for k, v in mse_by_run.items()}
    best = min(m, key=lambda k: m[k].mean())
    rng = np.random.default_rng(seed)
    idx = [cluster_resample(speakers, rng) for _ in range(B)]
    out = {"best": best, "runs": {}}
    for k, v in m.items():
        d = v - m[best]
        boot = np.array([d[i].mean() for i in idx])
        out["runs"][k] = {"diff": float(d.mean()), "ci95": [float(x) for x in np.percentile(boot, [2.5, 97.5])]}
    return out


def stopping_diag(run_dir) -> dict:
    """β à l'époque retenue et à l'époque d'arrêt, position dans le cycle (formule de `beta_schedule`)."""
    import pandas as pd
    from generator_v3.losses import beta_schedule
    run_dir = Path(run_dir)
    s = _read(run_dir / "summary.json")
    cfg = _read(run_dir / "run_config.json")
    pt, pl = cfg["params"]["train"], cfg["params"]["loss"]
    beta_max = pl["legacy_beta_max"] if cfg["loss"] in ("legacy", "l1") else pl["sigma_beta_max"]
    period = (pt["max_epochs"] - 1) / pt["kl_cycles"]

    def beta(e):
        return beta_schedule(e - 1, beta_max, pt["max_epochs"], pt["kl_cycles"], pt["kl_ramp_ratio"])

    def at(e):
        frac = ((e - 1) / (pt["max_epochs"] - 1) * pt["kl_cycles"]) % 1.0
        return {"epoch": int(e), "beta": beta(e), "cycle": int((e - 1) // period) + 1, "phase": float(frac),
                "in_ramp": bool(frac < pt["kl_ramp_ratio"])}
    log = pd.read_csv(run_dir / "log.csv")
    return {"run": run_dir.name, "period_epochs": period, "beta_max": beta_max, "best": at(s["best_epoch"]),
            "stop": at(s["stop_epoch"]),
            "curve": {"epoch": log["epoch"].tolist(), "val_mse": log["val_mse"].tolist(),
                      "val_nelbo": log["val_nelbo"].tolist(), "beta": [beta(e) for e in log["epoch"]]}}


# ------------------------------------------------------------------------------------------------------------
# A1.4 — décision de l'étape A avec le critère amendé
# ------------------------------------------------------------------------------------------------------------
RULE_TEXT = (
    "Amendement A1, postérieur au résultat de l'étape A (aucune configuration éligible). Remplace uniquement "
    "le critère near_copy_rate <= 0,15. Pour chaque mode m et chaque référence nulle k encore valide (N1 rec_val "
    ": reconstructions par mu des fenêtres de validation ; N2 interp_val : procédure interp avec ancres de "
    "validation), q5_k = 5e percentile de d_null_k et nc*_k(m) = P(d_gen(m) < q5_k), dans l'espace "
    "avg_pool2d(4), distance L2, même classe, mêmes fenêtres d'entraînement de référence. Référence valide si "
    "netteté(gen_m) / netteté(null_k) >= 0,85. Statut ok si au moins une référence valide et nc* = max sur les "
    "références valides <= 0,15 ; rejeté si nc* > 0,15 ; non_apparié si aucune référence valide ; "
    "non_informatif si aucune référence exploitable (N1 écartée si moins de 30 éléments par classe) ; fragile "
    "(s'ajoute à ok) si la borne haute de l'IC95 de nc* dépasse 0,15. Seul ok rend le mode éligible pour ce "
    "critère. Le reste de la règle de l'étape A est inchangé : AU >= 10, aucun NaN, plancher sigma_min <= 5 %, "
    "plus faible val_nelbo, parcimonie à 1 %, arrêt si aucun éligible.")


def amendment_content(pre_hash: str) -> dict:
    from generator_v3.audit import A1_PARAMS
    return {"id": "A1", "date": "2026-11-04", "posterior_to": "résultat de l'étape A (decision_A.json : winner None)",
            "rule": RULE_TEXT, "params": A1_PARAMS, "eligibility_unchanged": DEFAULTS["eligibility"],
            "seeds": {"generation_audit": "gen_seed(seed, mode, classe) de l'audit d'origine",
                      "N2": "4243 + classe", "bootstrap": A1_PARAMS["seed"]},
            "original_check": {"expected": {k: {m: list(v) for m, v in d.items()} for k, d in EXPECTED_A.items()},
                               "median_d_val": EXPECTED_MEDIAN_D_VAL, "tolerance": ORIG_TOL},
            "runs": RUNS, "preprocess_full_hash": pre_hash}


def write_amendment(out_dir, pre_hash: str) -> dict:
    """`amendment_A1.json` avec le hash SHA-256 de son contenu. Écrit avant toute ré-évaluation ; s'il existe
    déjà, il doit être identique (la règle n'est jamais réécrite après coup)."""
    from generator_v3.config import sha256_json
    content = amendment_content(pre_hash)
    doc = {**content, "sha256": sha256_json(content)}
    path = Path(out_dir) / "amendment_A1.json"
    if path.exists():
        old = _read(path)
        if old != json.loads(json.dumps(doc)):
            raise A1Stop(f"[A1] {path} existe avec un autre contenu : la règle n'est pas réécrite")
        return old
    write_json(doc, path)
    return doc


def amended_record(run: str, out_root, null_res: dict) -> dict:
    """Enregistrement de l'étape A (pipeline.run_record) dont seul le critère de quasi-copie est remplacé."""
    from generator_v3.pipeline import run_record
    rec = run_record(run, out_root)
    for m in MODES:
        nm = null_res["modes"][m]
        ok = bool(nm["finite"] and nm["status"] == "ok")
        rec["modes"][m].update({"near_copy_ok_orig": rec["modes"][m]["near_copy_ok"], "near_copy_ok": ok,
                                "status_A1": nm["status"], "fragile_A1": nm["fragile"],
                                "nc_star": nm["nc_star"], "nc_star_ci95": nm["nc_star_ci95"],
                                "eligible": bool(all(rec["checks"].values()) and ok)})
    rec["eligible"] = any(v["eligible"] for v in rec["modes"].values())
    return rec


def decide_amended(records: list, amendment: dict, out_dir) -> dict:
    """Règle de l'étape A (pipeline.choose) avec le critère amendé. Une décision existante n'est jamais
    recalculée. L'étape B n'est pas lancée."""
    from generator_v3.pipeline import choose
    path = Path(out_dir) / "decision_A_amended.json"
    if path.exists():
        print(f"[A1] {path.name} existe déjà : décision non recalculée")
        return _read(path)
    res = choose(records)
    res.update(stage="A", amendment="A1", amendment_sha256=amendment["sha256"], records=records,
               note="Décision écrite ; l'étape B n'a PAS été lancée (accord requis).")
    write_json(res, path)
    return res


# ------------------------------------------------------------------------------------------------------------
# A1.5 — rapports
# ------------------------------------------------------------------------------------------------------------
def _f(x, d=3):
    return "—" if x is None else f"{x:.{d}f}"


def _ci(c, d=3):
    return "" if not c else f" [{c[0]:.{d}f} ; {c[1]:.{d}f}]"


LIMITS = [
    "Un décodeur qui mémorise reconstruirait aussi les fenêtres de validation proches de l'entraînement : les "
    "références seraient gonflées. Le critère détecte l'excès de proximité par rapport à ce que le décodeur fait "
    "de données inconnues ; il ne prouve pas l'absence de mémorisation. L'écart d'apprentissage (compléments) "
    "est le contrôle complémentaire.",
    "Pour `prior`, aucune référence n'est appariée à la procédure (pas d'ancres de données) et les échantillons "
    "peuvent être plus flous que les reconstructions : un statut `non_apparié` ou `rejeté` pour `prior` ne "
    "prouve pas une copie. Le mode final retombe alors sur `interp`, comme dans la règle d'origine.",
    "10 locuteurs de validation : N1, `q5_1` et `nc*_1` sont peu précis, d'où l'IC par cluster de locuteurs. "
    "Pour le généré et N2, l'IC rééchantillonne les échantillons (l'ancre d'un échantillon N2 n'est pas "
    "rattachée à un locuteur) : approximation.",
    "La validité d'une référence (netteté ≥ 0,85) est évaluée sur l'estimation ponctuelle, pas dans le bootstrap.",
]


def write_reports(out_dir, results: dict, decision: dict, mse_diff: dict, stops: dict, amendment: dict) -> None:
    out_dir = Path(out_dir)
    L = ["# Générateur v3 — étape A, amendement A1 (ré-évaluation sans entraînement)", "",
         "**Amendement postérieur au résultat de l'étape A** (aucune configuration éligible selon la règle "
         "d'origine). La mesure d'origine reste rapportée (`nc_orig`). Aucun entraînement, aucune donnée de test. "
         f"Hash de l'amendement : `{amendment['sha256']}`.", "",
         "## Contrôle de la mesure d'origine (§2.1)", "",
         "| Run | écart max | sur |", "|---|---|---|"]
    for run, r in results.items():
        L.append(f"| {run} | {r['original_check']['max_abs_diff']:.2e} | {r['original_check']['worst']} |")
    L += ["", "## Critère amendé (§2.3, §2.4)", "",
          "| Run | mode | nc_orig [IC95] | nc*_1 (N1) [IC95] | netteté 1 | nc*_2 (N2) [IC95] | netteté 2 "
          "| nc* [IC95] | statut |", "|---|---|---|---|---|---|---|---|---|"]
    for run, r in results.items():
        for m in MODES:
            x = r["modes"][m]

            def ref(k):
                v = x["refs"].get(k)
                if v is None or v["dropped"]:
                    return "écartée", "—"
                return (f"{v['nc']:.3f}{_ci(v.get('nc_ci95'))}",
                        f"{v['sharp_ratio']:.3f}{'' if v['valid'] else ' (invalide)'}")
            n1, s1 = ref("N1")
            n2, s2 = ref("N2")
            st = x["status"] + (" (fragile)" if x["fragile"] else "")
            L.append(f"| {run} | {m} | {x['nc_orig']:.3f}{_ci(x['nc_orig_ci95'])} | {n1} | {s1} | {n2} | {s2} "
                     f"| {_f(x['nc_star'])}{_ci(x['nc_star_ci95'])} | {st} |")
    L += ["", "Vérification croisée des deux références (informative ; incohérence si > 0,30) :", ""]
    for run, r in results.items():
        c = r["cross_check"]
        L.append(f"- {run} : " + ("non disponible" if not c["available"] else
                                   f"P(d_N2 < q5_1) = {c['P(d_N2 < q5_1)']:.3f}, P(d_N1 < q5_2) = "
                                   f"{c['P(d_N1 < q5_2)']:.3f}" + ("" if c["coherent"] else " — **références non cohérentes**")))
    L += ["", "## Compléments informatifs (§2.5 ; aucune décision n'en dépend)", "",
          "| Run | MSE entraînement | MSE validation | rapport val/entr. | val_nelbo recalculé (journal) | log σ_c "
          "| MSE/(2σ_c²) | KL/D | ΔMSE val vs meilleur [IC95 locuteurs] |", "|---|---|---|---|---|---|---|---|---|"]
    for run, r in results.items():
        c, d = r["complements"], mse_diff["runs"][run]
        L.append(f"| {run} | {c['train_mse']:.5f} | {c['val_mse']:.5f} | {c['val_over_train_mse']:.3f} "
                 f"| {c['val_nelbo_recomputed']:.4f} ({_f(c.get('val_nelbo_logged'), 4)}) "
                 f"| {c['nelbo_const_log_sigma_c']:.4f} "
                 f"| {c['nelbo_rec_quadratic']:.4f} | {c['nelbo_kl_over_D']:.5f} "
                 f"| {d['diff']:+.5f}{_ci(d['ci95'], 5)} |")
    L += ["", f"Meilleure MSE de validation : `{mse_diff['best']}`. `val_nelbo` (σ_c = 0,05) est dominé par "
          "l'erreur quadratique (terme MSE/(2σ_c²)) ; c'est une propriété de la spécification, la règle ne change pas.",
          "", "Arrêt précoce et β cyclique : voir `diag_stopping.md`.", "",
          "## Décision de l'étape A amendée", ""]
    L += [f"- {s}" for s in decision["steps"]]
    L += ["", f"Retenu : `{decision.get('winner')}`", "", "**L'étape B n'a pas été lancée.**", "",
          "## Limites", ""] + [f"- {x}" for x in LIMITS]
    (out_dir / "ablation_report_amended.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    S = ["# Arrêt précoce et β cyclique (étape A, informatif)", "",
         "Période du cycle de β selon `beta_schedule` : (max_epochs − 1) / cycles = "
         f"{next(iter(stops.values()))['period_epochs']:.2f} époques ; rampe sur les 90 % premiers du cycle.", "",
         "| Run | époque retenue | β | cycle, phase | dans la rampe | époque d'arrêt | β | cycle, phase | dans la rampe |",
         "|---|---|---|---|---|---|---|---|---|"]
    for run, s in stops.items():
        b, t = s["best"], s["stop"]
        S.append(f"| {run} | {b['epoch']} | {b['beta']:.2e} | {b['cycle']}, {b['phase']:.2f} | {b['in_ramp']} "
                 f"| {t['epoch']} | {t['beta']:.2e} | {t['cycle']}, {t['phase']:.2f} | {t['in_ramp']} |")
    flagged = [r for r, s in stops.items() if s["best"]["in_ramp"]]
    S += ["", ("Époque retenue dans la phase de rampe : " + ", ".join(flagged) + " (signalé, sans conclusion)."
               if flagged else "Aucune époque retenue dans la phase de rampe."), "", "![courbes](diag_stopping.png)"]
    (out_dir / "diag_stopping.md").write_text("\n".join(S) + "\n", encoding="utf-8")
    _plot_stopping(stops, out_dir / "diag_stopping.png")


def _plot_stopping(stops: dict, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    for run, s in stops.items():
        c = s["curve"]
        for a, k in zip(ax, ("val_mse", "val_nelbo", "beta")):
            line, = a.plot(c["epoch"], c[k], label=run)
            a.axvline(s["best"]["epoch"], color=line.get_color(), ls=":", lw=1)
    for a, k in zip(ax, ("MSE de validation", "val_nelbo", "β")):
        a.set_ylabel(k)
    ax[-1].set_xlabel("époque (pointillés : époque retenue)")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------------
# Enchaînement (A1.0 à A1.5) — s'arrête après la décision
# ------------------------------------------------------------------------------------------------------------
def run_all(out_root=None, runs=RUNS, verbose=True, expected=EXPECTED_A) -> dict:
    from generator_v3.audit import A1_PARAMS
    from generator_v3.config import preprocess_full_hash
    from generator_v3.data import load_vae_data
    out_root = Path(out_root or OUT_ROOT)
    out_dir = out_root / "amendA1"
    pre_hash = preprocess_full_hash()
    amendment = write_amendment(out_dir, pre_hash)  # règle écrite AVANT toute ré-évaluation
    for run in runs:  # A1.0 : tout contrôler avant de calculer quoi que ce soit
        check_run(out_root / "runs" / run, pre_hash)
    data = load_vae_data(42, expected_pre_hash=pre_hash)  # entraînement + validation ; jamais le test
    results = {run: evaluate_run(out_root / "runs" / run, data, out_dir, pre_hash, expected=expected,
                              verbose=verbose) for run in runs}
    mse_diff = mse_diff_ci({r: v["val_mse_per_window"] for r, v in results.items()},
                           data["meta_val"]["speaker_id"].to_numpy(), A1_PARAMS["bootstrap_B"], A1_PARAMS["seed"])
    stops = {run: stopping_diag(out_root / "runs" / run) for run in runs}
    records = [amended_record(run, out_root, results[run]) for run in runs]
    decision = decide_amended(records, amendment, out_dir)
    write_reports(out_dir, results, decision, mse_diff, stops, amendment)
    if verbose:
        print("\n".join(decision["steps"]))
        print(f"[A1] décision : {decision.get('winner')} — étape B NON lancée. Rapports dans {out_dir}")
    return {"decision": decision, "results": results, "mse_diff": mse_diff, "stops": stops}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Amendement A1 : ré-évaluation de l'étape A sans entraînement")
    ap.add_argument("--out", default=None, help="dossier generator_v3_out (défaut : GENERATOR_V3_OUT)")
    a = ap.parse_args(argv)
    run_all(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
