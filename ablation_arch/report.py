"""Phase A3 (rapport) : `report_ablation_arch.md` et figures (exemples à z communs, différences par pli)."""
from pathlib import Path

import numpy as np

from ablation_arch.config import ABL_PARAMS, ALL_ARMS, FOLDS, SECONDARY, out, read_json
from ablation_arch.metrics import load_stats

LABELS = {"full": "Full (ResFiLM-CVAE)", "nofilm": "−FiLM (concaténation)", "nores": "−Résiduel",
          "nonn": "−Suréchantillonnage NN (transposée)", "nograd": "−Perte gradient",
          "nofilm_nores": "−FiLM −Résiduel"}


def _f(v, n=3):
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{n}f}"


def figure_examples(fold: int = 0, arms=ALL_ARMS, out_root=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [(a, load_stats(fold, a, out_root)) for a in arms]
    rows = [(a, s) for a, s in rows if s is not None and "examples" in s]
    if not rows:
        return None
    fig, ax = plt.subplots(len(rows), 8, figsize=(16, 2.1 * len(rows)), squeeze=False)
    for i, (a, s) in enumerate(rows):
        for c in (0, 1):
            for j in range(4):
                axx = ax[i, 4 * c + j]
                axx.imshow(s["examples"][c][j].reshape(128, 128), origin="lower", aspect="auto", cmap="magma",
                           vmin=0, vmax=1)
                axx.set_xticks([]), axx.set_yticks([])
                if i == 0:
                    axx.set_title(("contrôle" if c == 0 else "PD") + f" #{j + 1}", fontsize=8)
        ax[i, 0].set_ylabel(LABELS.get(a, a), fontsize=8)
    fig.suptitle(f"Échantillons prior, mêmes z pour tous les bras (pli {fold})")
    fig.tight_layout()
    p = out(out_root) / "results" / f"examples_fold{fold}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return str(p)


def figure_primary(stats: dict, out_root=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dec = stats.get("decisions", {})
    if not dec:
        return None
    fig, ax = plt.subplots(1, len(dec), figsize=(3.4 * len(dec), 3), squeeze=False)
    for i, (a, d) in enumerate(dec.items()):
        c = stats["contrasts"][a][d["metric"]]
        ys = [v for v in c["per_fold"].values()]
        ax[0, i].scatter(range(len(ys)), ys, s=18, label="pli")
        if c["ci95"]:
            ax[0, i].axhspan(*c["ci95"], alpha=0.2, label="IC95")
        if c["diff_mean"] is not None:
            ax[0, i].axhline(c["diff_mean"], lw=1)
        ax[0, i].axhline(0, color="k", lw=0.6)
        ax[0, i].set_title(f"{LABELS.get(a, a)}\n{d['metric']} ({d['decision']})", fontsize=8)
        ax[0, i].set_xticks(range(len(ys)))
        ax[0, i].set_xticklabels(list(c["per_fold"]), fontsize=7)
    ax[0, 0].set_ylabel("Full − bras")
    fig.tight_layout()
    p = out(out_root) / "results" / "primary_contrasts.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return str(p)


def write_report(out_root=None, smoke: bool = False) -> str:
    o = out(out_root)
    stats = read_json(o / "results" / "stats_ablation.json")
    fz = read_json(o / "freeze_ABL.json")
    checks = {}
    for a in ALL_ARMS:
        for k in FOLDS:
            from ablation_arch.train import load_checks
            c = load_checks(a, k, out_root)
            if c is not None:
                checks.setdefault(a, {})[str(k)] = c
    L = ["# Ablation d'architecture du générateur (ResFiLM-CVAE)", ""]
    if smoke:
        L += ["> **ESSAI DE FUMÉE (données factices, époques tronquées) : aucun chiffre n'est interprétable.**", ""]
    L += ["**Statut : exploratoire, déclarée avant exécution.** Mesures sur les seuls locuteurs de validation des 5 plis "
          "de la CV ; aucun locuteur de test n'a été lu. La couche bayésienne de la tête de l'encodeur est présente "
          "et inchangée dans tous les bras ; elle n'est pas ablatée.", "",
          f"Gel : `abl_params_hash` {fz['abl_params_hash'][:12]}…, code {fz['code_sha256'][:12]}…, plis "
          f"{fz['folds_hash'][:12]}…, preprocess {str(fz.get('preprocess_full_hash'))[:12]}…, générateur gelé "
          f"{str(fz.get('frozen_hash'))[:12]}….", "", "## 1. Décisions (critère principal de chaque bras)", "",
          "| Bras | Critère | Sens prévu (Full − bras) | Moyenne Full − bras | IC95 | Plis | Décision |",
          "|---|---|---|---|---|---|---|"]
    for a, d in stats.get("decisions", {}).items():
        ci = d["ci95"]
        L.append(f"| {LABELS.get(a, a)} | `{d['metric']}` | {d['direction']} | {_f(d['diff_mean'], 4)} | "
                 f"{'—' if not ci else f'[{ci[0]:.4f} ; {ci[1]:.4f}]'} | {d['n_folds']} | **{d['decision']}** |")
    L += ["", f"Règle : {ABL_PARAMS['decision']['rule']}.", "", "## 2. Entraînement et audit A1 par bras et par pli", "",
          "| Bras | Pli | Statut | Époque retenue | AU | Plancher | nc* prior [IC95] | statut A1 prior | interp | Paramètres |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for a, per in checks.items():
        for k, c in sorted(per.items()):
            pr, it = c.get("modes", {}).get("prior", {}), c.get("modes", {}).get("interp", {})
            ci = pr.get("nc_star_ci95") or [None, None]
            L.append(f"| {LABELS.get(a, a)} | {k} | {c['status']} | {c.get('selected_epoch')} | "
                     f"{c.get('val', {}).get('val_au', '—')} | {_f(c.get('floor_frac'))} | {_f(pr.get('nc_star'))} "
                     f"[{_f(ci[0])} ; {_f(ci[1])}] | {pr.get('status', '—')} | {it.get('status', '—')} | "
                     f"{c.get('params_total')} |")
    L += ["", "## 3. Toutes les mesures (moyenne sur les plis ; descriptif)", "",
          "| Bras | " + " | ".join(f"`{m}`" for m in SECONDARY) + " |", "|---|" + "---|" * len(SECONDARY)]
    for a, per in stats["point"].items():
        vals = [np.nanmean([per[k][m] for k in per]) if per else np.nan for m in SECONDARY]
        L.append(f"| {LABELS.get(a, a)} | " + " | ".join(_f(v, 4) for v in vals) + " |")
    L += ["", "## 4. Contrastes Full − bras sur toutes les mesures (IC95, descriptif, sans correction)", ""]
    for a, cs in stats["contrasts"].items():
        L += [f"**{LABELS.get(a, a)}**", "", "| Mesure | Moyenne | IC95 | Par pli |", "|---|---|---|---|"]
        for m, c in cs.items():
            ci = c["ci95"]
            L.append(f"| `{m}` | {_f(c['diff_mean'], 4)} | {'—' if not ci else f'[{ci[0]:.4f} ; {ci[1]:.4f}]'} | "
                     + ", ".join(f"{k}: {_f(v, 4)}" for k, v in c["per_fold"].items()) + " |")
        L.append("")
    L += ["## 5. Lecture", "",
          "- Une mesure plus basse est meilleure pour : " + ", ".join(f"`{m}`" for m in sorted(
              {"val_nelbo", "val_mse", "cb_ratio", "lpips_cross"})) + " ; plus haute pour les autres "
          "(`sharp_ratio` vise 1, `contrast_rho` et `swap_rho` sont des rapports de normes, sans sens « meilleur »).",
          "- `nograd` a le même réseau que `full` : seule la perte change.",
          "- Les décisions ne portent que sur le critère principal de chaque bras ; tout le reste est descriptif.",
          "- Aucune conclusion sur l'AUC en aval n'est tirée de cette ablation.", ""]
    figs = [figure_examples(0, out_root=out_root), figure_primary(stats, out_root)]
    for f in figs:
        if f:
            L.append(f"![]({Path(f).relative_to(o).as_posix()})")
    p = o / "report_ablation_arch.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    return str(p)
