"""
Phase A3 (calcul) : différences appariées Full − bras, IC95 par bootstrap (locuteurs de validation par cluster et
échantillons générés, mêmes tirages pour tous les bras dans chaque pli), moyenne sur les plis, décisions.
"""
import numpy as np

from ablation_arch.config import ABL_PARAMS, ALL_ARMS, FOLDS, SECONDARY, out, write_json
from ablation_arch.metrics import load_real, load_stats, metrics_from


def draw(real: dict, st_any: dict, rng) -> dict:
    """Un tirage bootstrap pour un pli : locuteurs de validation (cluster, avec remise), échantillons générés
    par classe, paires d'échange, sous-ensemble LPIPS (avec remise)."""
    spk = real["val_spk"]
    uniq = np.unique(spk)
    pick = rng.choice(uniq, size=len(uniq), replace=True)
    wi, grp = [], []
    for j, s in enumerate(pick):
        idx = np.flatnonzero(spk == s)
        wi.append(idx)
        grp.append(np.full(len(idx), j))
    g = {c: rng.integers(0, len(st_any["gen_sharp"][c]), len(st_any["gen_sharp"][c])) for c in (0, 1)}
    sw = rng.integers(0, len(st_any["swap_diff"]), len(st_any["swap_diff"]))
    lp = {c: rng.integers(0, len(st_any["lpips"][c]), len(st_any["lpips"][c])) for c in (0, 1)}
    return {"wi": np.concatenate(wi), "grp": np.concatenate(grp), "g": g, "sw": sw, "lp": lp}


def decide(fold_diffs: dict, ci, direction: str, n_folds_total: int = len(FOLDS)) -> str:
    """Règle pré-déclarée. `fold_diffs` : {pli: différence Full − bras} (plis évaluables)."""
    r = ABL_PARAMS["decision"]
    vals = [v for v in fold_diffs.values() if v is not None and np.isfinite(v)]
    if len(vals) < r["min_folds_evaluable"] or ci is None or not np.all(np.isfinite(ci)):
        return "non évaluable"
    sign_ok = (lambda v: v > 0) if direction == ">0" else (lambda v: v < 0)
    ci_ok = ci[0] > 0 if direction == ">0" else ci[1] < 0
    n_same = sum(sign_ok(v) for v in vals)
    return "soutenu" if (ci_ok and n_same >= r["min_folds_same_sign"]) else "non soutenu"


def collect(folds=FOLDS, arms=ALL_ARMS, out_root=None) -> dict:
    data = {}
    for k in folds:
        real = load_real(k, out_root)
        if real is None:
            continue
        sts = {a: load_stats(k, a, out_root) for a in arms}
        data[k] = {"real": real, "arms": {a: s for a, s in sts.items() if s is not None}}
    return data


def run_stats(folds=FOLDS, arms=ALL_ARMS, out_root=None, B=None, seed=None) -> dict:
    bp = ABL_PARAMS["bootstrap"]
    B = int(B or bp["B"])
    rng = np.random.default_rng(bp["seed"] if seed is None else seed)
    data = collect(folds, arms, out_root)
    present = [a for a in arms if any(a in d["arms"] for d in data.values())]
    point = {a: {str(k): metrics_from(d["arms"][a], d["real"]) for k, d in data.items() if a in d["arms"]}
             for a in present}
    others = [a for a in present if a != "full"]
    usable = {a: [k for k, d in data.items() if "full" in d["arms"] and a in d["arms"]] for a in others}
    boot = {a: {m: np.full(B, np.nan) for m in SECONDARY} for a in others}
    for b in range(B):
        acc = {a: {m: [] for m in SECONDARY} for a in others}
        for k, d in data.items():
            if "full" not in d["arms"]:
                continue
            dr = draw(d["real"], d["arms"]["full"], rng)
            mf = metrics_from(d["arms"]["full"], d["real"], dr["wi"], dr["g"], dr["sw"], dr["lp"], dr["grp"])
            for a in others:
                if a not in d["arms"]:
                    continue
                ma = metrics_from(d["arms"][a], d["real"], dr["wi"], dr["g"], dr["sw"], dr["lp"], dr["grp"])
                for m in SECONDARY:
                    acc[a][m].append(mf[m] - ma[m])
        for a in others:
            for m in SECONDARY:
                v = [x for x in acc[a][m] if np.isfinite(x)]
                if len(v) == len(acc[a][m]) and v:
                    boot[a][m][b] = float(np.mean(v))
    res = {"B": B, "folds": [str(k) for k in data], "point": point, "contrasts": {}, "decisions": {}}
    for a in others:
        res["contrasts"][a] = {}
        for m in SECONDARY:
            fd = {str(k): point["full"][str(k)][m] - point[a][str(k)][m] for k in usable[a]}
            fin = [v for v in fd.values() if np.isfinite(v)]
            bb = boot[a][m][np.isfinite(boot[a][m])]
            ci = [float(np.quantile(bb, 0.025)), float(np.quantile(bb, 0.975))] if len(bb) >= 0.9 * B else None
            res["contrasts"][a][m] = {"diff_mean": float(np.mean(fin)) if fin else None, "per_fold": fd, "ci95": ci,
                                      "n_valid_boot": int(len(bb))}
        pr = ABL_PARAMS["primary"].get(a)
        if pr:
            c = res["contrasts"][a][pr["metric"]]
            res["decisions"][a] = {"metric": pr["metric"], "direction": pr["direction"],
                                   "decision": decide(c["per_fold"], c["ci95"], pr["direction"]),
                                   "diff_mean": c["diff_mean"], "ci95": c["ci95"],
                                   "n_folds": len(usable[a])}
    write_json(res, out(out_root) / "results" / "stats_ablation.json")
    return res
