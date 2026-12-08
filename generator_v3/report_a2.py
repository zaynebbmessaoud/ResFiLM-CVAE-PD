"""
[GEN-A2] Rapports des étapes B et C (amendement A2) : `amendA2/ablation_report_<stage>.md` (même format que
l'amendement A1, plus les candidats par cycle) et la figure de sélection `selection_<stage>.png`.
Toutes les valeurs viennent des fichiers des runs (`summary.json`, `log.csv`, `audit_null_<run>.json`).
"""
import json
from pathlib import Path

from generator_v3.config import MODES, OUT_ROOT, run_name
from generator_v3.cycle import PROTOCOL


def _read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _f(x, d=3):
    return "—" if x is None else f"{x:.{d}f}"


def _ci(c, d=3):
    return "" if not c else f" [{c[0]:.{d}f} ; {c[1]:.{d}f}]"


def write_report_cyc(stage: str, out_root=None, smoke: bool = False) -> Path:
    from generator_v3.pipeline_a2 import context, dirs, stage_configs_cyc
    out_root = Path(out_root or OUT_ROOT)
    ctx = context(out_root)
    d = dirs(out_root, smoke)
    runs = [run_name(c) for c in stage_configs_cyc(stage, out_root, ctx, smoke)]
    L = [f"# Générateur v3 — étape {stage}, amendement A2 (`{PROTOCOL}` + critère A1)", "",
         "**Amendements postérieurs à l'étape A** : sélection de l'époque parmi les fins de cycle de β, critère de "
         "quasi-copie A1 (`nc*`) obligatoire ; la mesure d'origine reste rapportée (`nc_orig`) et n'est pas utilisée. "
         f"Hash A1 `{ctx['amendments']['A1'][:12]}…`, A2 `{ctx['amendments']['A2'][:12]}…`. Aucune donnée de test.",
         "", "## Critère A1 par run et par mode", "",
         "| Run | mode | nc_orig [IC95] | nc*_1 (N1) [IC95] | netteté 1 | nc*_2 (N2) [IC95] | netteté 2 | nc* [IC95] "
         "| statut | vérif. croisée |", "|---|---|---|---|---|---|---|---|---|---|"]
    cand_lines, stops = [], {}
    for run in runs:
        rd = d["runs"] / run
        if not (rd / "summary.json").exists():
            L.append(f"| {run} | — | entraînement absent | | | | | | | |")
            continue
        s = _read(rd / "summary.json")
        na_p = rd / f"audit_null_{run}.json"
        na = _read(na_p) if na_p.exists() else None
        cc = (na or {}).get("cross_check") or {}
        cross = (f"{cc['P(d_N2 < q5_1)']:.3f} / {cc['P(d_N1 < q5_2)']:.3f}"
                 f"{'' if cc['coherent'] else ' (incohérent)'}") if cc.get("available") else "—"
        for m in MODES:
            x = (na or {}).get("modes", {}).get(m)
            if not x:
                L.append(f"| {run} | {m} | audit nul absent ou run {s['status']} | | | | | | | |")
                continue

            def ref(k):
                v = x["refs"].get(k)
                if v is None or v["dropped"]:
                    return "écartée", "—"
                return f"{v['nc']:.3f}{_ci(v.get('nc_ci95'))}", f"{v['sharp_ratio']:.3f}{'' if v['valid'] else ' (invalide)'}"
            n1, s1 = ref("N1")
            n2, s2 = ref("N2")
            L.append(f"| {run} | {m} | {x['nc_orig']:.3f}{_ci(x['nc_orig_ci95'])} | {n1} | {s1} | {n2} | {s2} "
                     f"| {_f(x['nc_star'])}{_ci(x['nc_star_ci95'])} | {x['status']}{' (fragile)' if x['fragile'] else ''} "
                     f"| {cross} |")
        b = s.get("best", {})
        for c in s.get("candidates", []):
            mark = " **retenu**" if c["cycle"] == s.get("selected_cycle") else ""
            cand_lines.append(f"| {run} | {c['cycle']} | {c['plateau'][0]}–{c['end_epoch']} | {c['score']:.4f} "
                              f"| {c['score_std']:.4f} | {c['val_mse_mean']:.5f} | {c['val_kl_mean']:.1f} "
                              f"| {c['val_au_end']} |{mark} |")
        stops[run] = (f"- {run} : {s['status']}, sélection `{s.get('selection')}`, cycle {s.get('selected_cycle')}, "
                      f"époque {s.get('selected_epoch')} ; AU {b.get('val_au')}, plancher {s['floor_frac']:.3f}, "
                      f"{s['train_time_s'] / 60:.1f} min{' — TRONQUÉ (fumée)' if s.get('truncated') else ''}")
    L += ["", "## Candidats par cycle (score = moyenne de `val_nelbo` sur le plateau β = β_max)", "",
          "| Run | cycle | plateau | score | écart-type | MSE moy. | KL moy. (nats) | AU (fin) | |",
          "|---|---|---|---|---|---|---|---|---|"] + (cand_lines or ["| aucun candidat | | | | | | | | |"])
    L += ["", "## Runs", ""] + list(stops.values())
    dec = d["decisions"] / f"decision_{stage}_cyc.json"
    L += ["", f"## Décision {stage}", ""]
    if dec.exists():
        dd = _read(dec)
        L += [f"- {x}" for x in dd["steps"]] + ["", f"Retenu : `{dd.get('winner')}`"]
    else:
        L.append("Pas encore prise.")
    L += ["", "![sélection](selection_%s.png)" % stage]
    out = d["decisions"]
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"ablation_report_{stage}.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    if stops:
        plot_selection({r: d["runs"] / r for r in stops}, out / f"selection_{stage}.png")
    return path


def plot_selection(run_dirs: dict, path) -> None:
    """val_mse, val_nelbo et β en fonction de l'époque ; les 4 candidats marqués (étoile pleine : retenu)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    for run, rd in run_dirs.items():
        log = pd.read_csv(rd / "log.csv")
        s = _read(rd / "summary.json")
        line = None
        for a, k in zip(ax, ("val_mse", "val_nelbo", "beta")):
            if k in log:
                line, = a.plot(log["epoch"], log[k], lw=1, label=run)
        col = line.get_color() if line is not None else None
        for c in s.get("candidates", []):
            e = c["end_epoch"]
            row = log[log["epoch"] == e]
            if len(row):
                filled = c["cycle"] == s.get("selected_cycle")
                for a, k in zip(ax[:2], ("val_mse", "val_nelbo")):
                    a.plot([e], row[k], marker="*", ms=11 if filled else 8, color=col,
                           mfc=col if filled else "none")
    for a, k in zip(ax, ("MSE de validation", "val_nelbo", "β")):
        a.set_ylabel(k)
    ax[-1].set_xlabel("époque (étoiles : fins de plateau candidates ; pleine : retenue)")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
