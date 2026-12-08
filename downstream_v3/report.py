"""D9 — `report_downstream.md` : présente les chiffres et applique les règles fixées au §2 ; ne conclut pas au-delà."""
from pathlib import Path

from downstream_v3.config import CLASSIFIERS, OUT_ROOT, PARAMS, REFERENCES, SCENARIOS, params_hash, read_json


def _f(x, d=3):
    return "—" if x is None or x != x else f"{x:.{d}f}"


def _ms(a, k):
    v = a.get(k)
    return "—" if v is None else f"{_f(v['mean'])} ± {_f(v['sd'])}"


def write_report(splits, out_root=None, smoke: bool = False) -> Path:
    o = Path(out_root or OUT_ROOT)
    L = [f"# Expérience en aval v3 — augmentation synthétique pour la classification PD{' (ESSAI DE FUMÉE, jeu factice)' if smoke else ''}",
         "", "Protocole fixé avant exécution (`downstream_v3/config.py`, `params_hash` "
         f"`{params_hash()[:12]}…`). Le rapport présente des chiffres et applique les règles du §2 ; il ne conclut pas "
         "au-delà. Unité d'analyse : le locuteur.", ""]
    fz = o / "freeze_D8.json"
    if fz.exists():
        L += [f"Gel avant lecture des tests : `freeze_D8.json` (sha256 `{read_json(fz)['sha256'][:12]}…`).", ""]
    g0p, g1p = o / "D0" / "gate_G0.json", o / "D1" / "gate_G1.json"
    L += ["## Porte G0 (générateurs v70, audit A1 sur la validation de chaque split)", ""]
    if g0p.exists():
        g0 = read_json(g0p)
        L += ["| split | prior : statut | nc* [IC95] | interp : statut |", "|---|---|---|---|"]
        for s, r in g0["per_split"].items():
            p = r["modes"].get("prior", {})
            ci = p.get("nc_star_ci95")
            L.append(f"| {s} | {p.get('status')}{' (fragile)' if p.get('fragile') else ''} | {_f(p.get('nc_star'))}"
                     f"{'' if not ci else f' [{ci[0]:.3f} ; {ci[1]:.3f}]'} | {r['modes'].get('interp', {}).get('status')} |")
        L += ["", f"Règle : `prior` ok pour ≥ 3 splits sur 4 et nc* moyen ≤ 0,15. Résultat : {g0['n_ok']} ok, nc* moyen "
                  f"{_f(g0['mean_nc_star_defined'])} ⇒ **{'franchie' if g0['passed'] else 'NON franchie : arrêt'}**.", ""]
    else:
        L += ["Non exécutée.", ""]
    L += ["## Porte G1 (split 42, validation croisée des 80 locuteurs d'entraînement, sans augmentation)", ""]
    if g1p.exists():
        g1 = read_json(g1p)
        ref = read_json(o / "D1" / "references_42.json")
        L += ["| méthode | AUC | précision équilibrée | sensibilité | spécificité |", "|---|---|---|---|---|"]
        for k, m in ref["metrics"].items():
            L.append(f"| {k} | {_f(m['auc'])} | {_f(m['balanced_accuracy'])} | {_f(m['sensitivity'])} | {_f(m['specificity'])} |")
        L += ["", f"Référence acoustique : {ref['acoustic']}.",
              f"Règle : AUC(Light CNN) − max(AUC durée, AUC niveau) ≥ 0,05. Marge {_f(g1['margin'])} ⇒ "
              f"**{'franchie' if g1['passed'] else 'NON franchie : arrêt'}**.", ""]
    else:
        L += ["Non exécutée.", ""]
    L += ["## Sélection par split (termes actifs, règles SEL-H sans le test)", ""]
    for s in splits:
        p = o / "pools" / f"split{s}" / "selection.json"
        if not p.exists():
            continue
        r = read_json(p)
        at = r["rules"]["active_terms"]
        L.append(f"- split {s} : SELECTOR_VALID = {r['validity']['SELECTOR_VALID']} (BA hors pli "
                 f"{_f(r['validity']['balanced_accuracy_oof'])} [{_f(r['validity']['ci95_low'])} ; {_f(r['validity']['ci95_high'])}]) ; "
                 f"`recon` = {at['recon']} ; `util` = {at['util']} ; ε = {r['rules']['eps']} ; rejets dégénérés "
                 f"{ {c: (v['n_rejected_std'], v['n_rejected_mse']) for c, v in r['counters'].items()} }"
                 + (f" — **{at['note']}**" if at["note"] else ""))
    met, st = o / "results" / "metrics.json", o / "results" / "stats.json"
    if met.exists() and st.exists():
        M, S = read_json(met), read_json(st)
        L += ["", "## AUC locuteur (moyenne ± écart-type sur les splits)", "",
              "| scénario | " + " | ".join(CLASSIFIERS) + " |", "|---|" + "---|" * len(CLASSIFIERS)]
        for sc in SCENARIOS:
            L.append(f"| {sc} | " + " | ".join(_ms(M.get(f"primary/{sc}/{c}", {}).get("across", {}), "auc") for c in CLASSIFIERS) + " |")
        L += ["", "Contexte (réel seul) : " + ", ".join(f"{r} {_f(S['context'].get(r))}" for r in REFERENCES), ""]
        pc = PARAMS["metrics"]["primary_classifier"]
        prim = S["contrasts"].get(pc, {}).get("S4-S1")
        if prim:
            L += ["## Contraste primaire", "",
                  f"ΔAUC(S4 − S1), {pc} : {_f(prim['delta_auc'])} [IC95 {_f(prim['ci95'][0])} ; {_f(prim['ci95'][1])}] "
                  f"(bootstrap apparié de locuteurs uniques, B = {S['bootstrap'][pc]['B']}, {prim['n_degenerate']} rééchantillons "
                  f"dégénérés ignorés) ⇒ **{prim['verdict']}**.", ""]
        L += ["## Contrastes secondaires (exploratoires, sans correction)", "", "| classifieur | contraste | ΔAUC | IC95 | lecture |",
              "|---|---|---|---|---|"]
        for clf, cs in S["contrasts"].items():
            for k, c in cs.items():
                if c["role"] != "PRIMAIRE":
                    L.append(f"| {clf} | {c['contrast']} | {_f(c['delta_auc'])} | [{_f(c['ci95'][0])} ; {_f(c['ci95'][1])}] | {c['verdict']} |")
        L += ["", "## Métriques secondaires (Light CNN, seuil 0,5 fixé)", "",
              "| scénario | précision équilibrée | sensibilité | spécificité | F1 PD | Brier |", "|---|---|---|---|---|---|"]
        for sc in SCENARIOS:
            a = M.get(f"primary/{sc}/light_cnn", {}).get("across", {})
            L.append(f"| {sc} | {_ms(a, 'balanced_accuracy')} | {_ms(a, 'sensitivity')} | {_ms(a, 'specificity')} | "
                     f"{_ms(a, 'f1_pd')} | {_ms(a, 'brier')} |")
        if "sensitivity_no_looped" in S:
            c = S["sensitivity_no_looped"]
            L += ["", f"Sensibilité (sans enregistrements bouclés, Light CNN) : ΔAUC(S4 − S1) = {_f(c['delta_auc'])} "
                      f"[{_f(c['ci95'][0])} ; {_f(c['ci95'][1])}] (informatif)."]
        for clf, msg in S.get("shortcut_flags", {}).items():
            L.append(f"- **Signalement ({clf})** : {msg}")
    diag = o / "results" / "diagnostics.json"
    if diag.exists():
        D = read_json(diag)
        L += ["", "## Diagnostics (informatifs, aucune décision n'en dépend)", ""]
        for s, v in D.get("signal", {}).items():
            L.append(f"- split {s} : Δ_syn/Δ_réel — pool r = {_f(v['pool']['pearson'])}, normes {_f(v['pool']['norm_ratio'])} ; "
                     f"S4 r = {_f(v['S4_util']['pearson'])}, normes {_f(v['S4_util']['norm_ratio'])}")
        if "n_sweep" in D:
            L.append(f"- balayage de N (split 42, informatif, ne modifie pas N = 500) : {D['n_sweep']}")
    L += ["", "## Limites", "", "- 4 splits de confirmation sur 100 locuteurs ; les splits partagent des locuteurs de test.",
          "- Un seul générateur par split (graine 42) ; sélecteur et évaluateur entraînés une fois par split.",
          "- Contrastes secondaires sans correction de multiplicité."]
    p = o / "report_downstream.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    return p
