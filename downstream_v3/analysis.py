"""
D5 — agrégation et métriques [AVAL-7] ; D6 — statistiques [AVAL-8] ; D7 — diagnostics et figures [AVAL-9].
Ne s'exécutent qu'après D8 (scores de test écrits). Aucune décision ne dépend des diagnostics.
"""
from pathlib import Path

import numpy as np

from downstream_v3.config import CLASSIFIERS, OUT_ROOT, PARAMS, REFERENCES, SCENARIOS, write_json
from downstream_v3.metrics import across_splits, binary_metrics, bootstrap_auc, contrast, seed_average
from downstream_v3.units import SENSITIVITY, load_scores

NEAR_FLOOR = PARAMS["gate_G1"]["min_margin_auc"]   # « voisin » du plancher niveau seul : écart < 0,05 (fixé)


def speaker_scores(splits, out_root=None, seeds=None) -> dict:
    """{(analysis, scenario, clf): {split: DataFrame locuteur moyenné sur les graines}}."""
    seeds = seeds or PARAMS["cnn"]["seeds"]
    keys = [("primary", sc, clf) for sc in SCENARIOS for clf in CLASSIFIERS]
    keys += [("no_looped", sc, clf) for sc in SENSITIVITY["scenarios"] for clf in SENSITIVITY["classifiers"]]
    keys += [("reference", r, r) for r in REFERENCES]
    out = {}
    for k in keys:
        try:
            out[k] = {s: seed_average(load_scores(s, *k, seeds if k[0] != "reference" else [0], out_root)) for s in splits}
        except FileNotFoundError:
            continue
    return out


def run_D5(splits, out_root=None, seeds=None) -> dict:
    sc = speaker_scores(splits, out_root, seeds)
    res = {}
    for k, per in sc.items():
        m = {s: binary_metrics(f.label, f.prob) for s, f in per.items()}
        res["/".join(k)] = {"per_split": m, "across": across_splits(m)}
    write_json(res, Path(out_root or OUT_ROOT) / "results" / "metrics.json")
    return res


def run_D6(splits, all_speakers, out_root=None, seeds=None, B=None) -> dict:
    sc = speaker_scores(splits, out_root, seeds)
    out = {"bootstrap": {}, "contrasts": {}}
    for clf in CLASSIFIERS:
        names = {s: sc[("primary", s, clf)] for s in SCENARIOS if ("primary", s, clf) in sc}
        if len(names) < 2:
            continue
        boot = bootstrap_auc(names, all_speakers, **({"B": B} if B else {}))
        point = {n: float(np.mean([binary_metrics(f.label, f.prob)["auc"] for f in per.values()])) for n, per in names.items()}
        cl = [PARAMS["metrics"]["primary_contrast"]] + PARAMS["contrasts_secondary"]
        out["contrasts"][clf] = {}
        for a, b in cl:
            if a in names and b in names:
                c = contrast(boot, a, b, point)
                c["role"] = ("PRIMAIRE" if (clf == PARAMS["metrics"]["primary_classifier"] and [a, b] == PARAMS["metrics"]["primary_contrast"])
                             else "secondaire (exploratoire, sans correction)")
                out["contrasts"][clf][f"{a}-{b}"] = c
        out["bootstrap"][clf] = {"n_valid": boot["n_valid"], "n_degenerate": boot["n_degenerate"], "B": boot["B"],
                                 "seed": boot["seed"], "n_speakers": boot["n_speakers"],
                                 "auc_ci95": {n: [float(x) for x in np.percentile(v, [2.5, 97.5])] for n, v in boot["samples"].items()},
                                 "auc_point": point}
    # sensibilité (sans les bouclés)
    sens = {s: sc[("no_looped", s, "light_cnn")] for s in SENSITIVITY["scenarios"] if ("no_looped", s, "light_cnn") in sc}
    if len(sens) == 2:
        boot = bootstrap_auc(sens, all_speakers, **({"B": B} if B else {}))
        point = {n: float(np.mean([binary_metrics(f.label, f.prob)["auc"] for f in per.values()])) for n, per in sens.items()}
        out["sensitivity_no_looped"] = contrast(boot, "S4", "S1", point)
    # contexte : planchers et référence acoustique
    out["context"] = {r: float(np.mean([binary_metrics(f.label, f.prob)["auc"] for f in sc[("reference", r, r)].values()]))
                      for r in REFERENCES if ("reference", r, r) in sc}
    lvl = out["context"].get("floor_level")
    out["shortcut_flags"] = {}
    if lvl is not None:
        for clf, b in out["bootstrap"].items():
            s4 = b["auc_point"].get("S4")
            if s4 is not None and s4 < lvl + NEAR_FLOOR:
                out["shortcut_flags"][clf] = (f"AUC(S4) = {s4:.3f} inférieure ou voisine (< +{NEAR_FLOOR}) du plancher "
                                              f"« niveau seul » ({lvl:.3f}) : possible raccourci")
    write_json(out, Path(out_root or OUT_ROOT) / "results" / "stats.json")
    return out


# ------------------------------------------------------------------------------------------------ D7
def class_signal(X, y) -> np.ndarray:
    x = np.asarray(X, np.float64).reshape(-1, 128, 128).mean(axis=2)
    y = np.asarray(y)
    return x[y == 1].mean(axis=0) - x[y == 0].mean(axis=0)


def run_D7_signal(src, out_root=None) -> dict:
    """Δ_réel (fenêtres réelles d'entraînement) contre Δ_syn (pool entier et sélection S4 = util)."""
    from downstream_v3.d2_pools import load_variant, pool_dir
    import cbvae_core as cc
    d = src.classifier_data()
    dr = class_signal(d["X_train"], d["y_train"])
    pools = cc.load_pool(pool_dir(src.split, out_root))
    Xp = np.concatenate([pools[0]["x"], pools[1]["x"]]); yp = np.concatenate([pools[0]["cls"], pools[1]["cls"]])
    res = {}
    for name, (X, y) in {"pool": (Xp, yp), "S4_util": load_variant(src.split, "util", out_root)}.items():
        ds = class_signal(X, y)
        res[name] = {"pearson": float(np.corrcoef(dr, ds)[0, 1]), "norm_ratio": float(np.linalg.norm(ds) / np.linalg.norm(dr))}
    res["delta_real_norm"] = float(np.linalg.norm(dr))
    return res


def figures(stats: dict, metrics: dict, splits, out_root=None) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    o = Path(out_root or OUT_ROOT) / "results"
    o.mkdir(parents=True, exist_ok=True)
    rows = [(clf, k, c) for clf, cs in stats["contrasts"].items() for k, c in cs.items()]
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(rows) + 1))
    for i, (clf, k, c) in enumerate(rows):
        ax.errorbar(c["delta_auc"], i, xerr=[[c["delta_auc"] - c["ci95"][0]], [c["ci95"][1] - c["delta_auc"]]], fmt="o",
                    color="C3" if c["role"] == "PRIMAIRE" else "C0", capsize=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{clf} {k}" for clf, k, _ in rows], fontsize=7)
    ax.set_xlabel("ΔAUC locuteur [IC95 bootstrap apparié] (rouge : contraste primaire)")
    fig.tight_layout(); fig.savefig(o / "forest_delta_auc.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.8 / len(SCENARIOS)
    for j, sc in enumerate(SCENARIOS):
        k = f"primary/{sc}/light_cnn"
        if k in metrics:
            ax.bar(np.arange(len(splits)) + j * w, [metrics[k]["per_split"][s]["auc"] for s in splits], w, label=sc)
    ax.set_xticks(np.arange(len(splits)) + 0.4); ax.set_xticklabels([f"split {s}" for s in splits])
    ax.set_ylabel("AUC locuteur (Light CNN)"); ax.legend(fontsize=7, ncol=4); ax.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(o / "auc_by_split.png", dpi=130); plt.close(fig)
    return {"forest": str(o / "forest_delta_auc.png"), "auc_by_split": str(o / "auc_by_split.png")}


def figure_s4_grid(split: int, out_root=None, n: int = 8) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from downstream_v3.d2_pools import load_variant
    X, y = load_variant(split, "util", out_root)
    fig, axes = plt.subplots(2, n, figsize=(n * 1.3, 3))
    for c in (0, 1):
        idx = np.flatnonzero(y == c)[:n]
        for j, i in enumerate(idx):
            axes[c, j].imshow(X[i].reshape(128, 128), origin="lower", cmap="magma", vmin=0, vmax=1, aspect="auto")
            axes[c, j].axis("off")
        axes[c, 0].set_title(f"{'HC' if c == 0 else 'PD'} (S4, 8 premiers retenus)", fontsize=7, loc="left")
    p = Path(out_root or OUT_ROOT) / "results" / f"s4_samples_split{split}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(p, dpi=120); plt.close(fig)
    return str(p)
