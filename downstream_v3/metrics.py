"""
[AVAL-7] Agrégation et métriques ; [AVAL-8] bootstrap par locuteurs uniques ; portes G0 et G1 (règles pures).

Agrégation : probabilité PD d'un enregistrement = moyenne des probabilités de ses fenêtres ; d'un locuteur =
moyenne de ses enregistrements (chaque enregistrement compte une fois, quel que soit son nombre de fenêtres).
Par split : moyenne des graines des scores LOCUTEUR, puis métriques ; ensuite moyenne ± écart-type sur les splits.
"""
import numpy as np
import pandas as pd

from downstream_v3.config import PARAMS

FLOAT_TOL = 1e-12   # tolérance d'arrondi flottant des comparaisons aux seuils (pas un assouplissement)


# ------------------------------------------------------------------------------------------------ agrégation
def to_recording(meta: pd.DataFrame, prob) -> pd.DataFrame:
    d = pd.DataFrame({"recording_id": meta.recording_id.to_numpy(), "speaker_id": meta.speaker_id.to_numpy(),
                      "label": meta.label.to_numpy(), "prob": np.asarray(prob, np.float64)})
    return d.groupby(["recording_id", "speaker_id", "label"], as_index=False, sort=True)["prob"].mean()


def to_speaker(meta: pd.DataFrame, prob) -> pd.DataFrame:
    r = to_recording(meta, prob)
    s = r.groupby(["speaker_id", "label"], as_index=False, sort=True)["prob"].mean()
    if s.speaker_id.duplicated().any():
        raise ValueError("[AVAL] un locuteur a deux étiquettes")
    return s


def seed_average(speaker_frames: list) -> pd.DataFrame:
    """Moyenne des scores locuteur sur les graines (mêmes locuteurs)."""
    base = speaker_frames[0][["speaker_id", "label"]].reset_index(drop=True)
    for f in speaker_frames[1:]:
        if not f[["speaker_id", "label"]].reset_index(drop=True).equals(base):
            raise ValueError("[AVAL] graines évaluées sur des locuteurs différents")
    return base.assign(prob=np.mean([f.prob.to_numpy() for f in speaker_frames], axis=0))


# ------------------------------------------------------------------------------------------------ métriques
def binary_metrics(y, p, thr: float = PARAMS["metrics"]["threshold"]) -> dict:
    from sklearn.metrics import balanced_accuracy_score, brier_score_loss, f1_score, roc_auc_score
    y, p = np.asarray(y).astype(int), np.asarray(p, np.float64)
    pred = (p >= thr).astype(int)
    tp, tn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    fp, fn = int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
    two = len(np.unique(y)) == 2
    return {"auc": float(roc_auc_score(y, p)) if two else float("nan"),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if two else float("nan"),
            "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
            "specificity": tn / (tn + fp) if tn + fp else float("nan"),
            "f1_pd": float(f1_score(y, pred, pos_label=1, zero_division=0)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "brier": float(brier_score_loss(y, p)), "n": int(len(y)), "n_pd": int(y.sum()), "threshold": thr}


def across_splits(per_split: dict) -> dict:
    """{split: métriques} → moyenne ± écart-type (ddof = 1) par métrique."""
    keys = [k for k in next(iter(per_split.values())) if k not in ("n", "n_pd", "threshold")]
    out = {}
    for k in keys:
        v = np.array([per_split[s][k] for s in per_split], np.float64)
        out[k] = {"mean": float(np.nanmean(v)), "sd": float(np.nanstd(v, ddof=1)) if len(v) > 1 else float("nan"),
                  "values": {str(s): float(per_split[s][k]) for s in per_split}}
    return out


# ------------------------------------------------------------------------------------------------ bootstrap
def bootstrap_auc(scores: dict, all_speakers, B: int = PARAMS["bootstrap"]["B"],
                  seed: int = PARAMS["bootstrap"]["seed"]) -> dict:
    """[AVAL-8] scores = {scenario: {split: DataFrame(speaker_id, label, prob)}}. Chaque rééchantillon tire avec
    remise len(all_speakers) locuteurs UNIQUES (les 100) ; pour chaque split, AUC sur ses locuteurs de test
    présents (avec multiplicité), puis moyenne des splits. Rééchantillon ignoré (et compté) si un split n'a
    qu'une classe ou aucun locuteur. Mêmes rééchantillons pour tous les scénarios (différences appariées)."""
    from sklearn.metrics import roc_auc_score
    spk = np.asarray(sorted(map(str, all_speakers)))
    pos = {s: i for i, s in enumerate(spk)}
    names = list(scores)
    splits = list(next(iter(scores.values())))
    prep = {}
    for sp in splits:
        f0 = scores[names[0]][sp]
        idx = np.array([pos[str(s)] for s in f0.speaker_id])
        for n in names:
            if not scores[n][sp].speaker_id.astype(str).tolist() == f0.speaker_id.astype(str).tolist():
                raise ValueError("[AVAL] scénarios évalués sur des locuteurs différents")
        prep[sp] = (idx, f0.label.to_numpy(int), {n: scores[n][sp].prob.to_numpy(np.float64) for n in names})
    rng = np.random.default_rng(seed)
    out = {n: [] for n in names}
    n_degenerate = 0
    for _ in range(B):
        counts = np.bincount(rng.integers(0, len(spk), len(spk)), minlength=len(spk))
        vals, ok = {n: [] for n in names}, True
        for sp, (idx, y, probs) in prep.items():
            w = counts[idx]
            m = w > 0
            if m.sum() == 0 or len(np.unique(y[m])) < 2:
                ok = False
                break
            rep = np.repeat(np.arange(len(idx))[m], w[m])
            for n in names:
                vals[n].append(roc_auc_score(y[rep], probs[n][rep]))
        if not ok:
            n_degenerate += 1
            continue
        for n in names:
            out[n].append(float(np.mean(vals[n])))
    return {"samples": {n: np.asarray(v) for n, v in out.items()}, "n_valid": B - n_degenerate,
            "n_degenerate": n_degenerate, "B": B, "seed": seed, "n_speakers": int(len(spk))}


def contrast(boot: dict, a: str, b: str, point: dict) -> dict:
    """ΔAUC(a − b) apparié : estimation ponctuelle (moyenne des AUC par split) et IC95 percentile."""
    d = boot["samples"][a] - boot["samples"][b]
    lo, hi = (float(x) for x in np.percentile(d, [2.5, 97.5]))
    est = float(point[a] - point[b])
    verdict = "gain mesuré dans ce protocole" if lo > 0 else ("dégradation" if hi < 0 else "aucun gain détecté")
    return {"contrast": f"{a} − {b}", "delta_auc": est, "ci95": [lo, hi], "verdict": verdict,
            "n_valid": boot["n_valid"], "n_degenerate": boot["n_degenerate"]}


# ------------------------------------------------------------------------------------------------ portes
def gate_G0(statuses: dict, nc_star: dict, rule: dict = PARAMS["gate_G0"]) -> dict:
    """Porte G0 : `prior` `ok` pour au moins 3 splits sur 4 ET moyenne de nc* (splits où il est défini, statut
    ok ou rejeté) ≤ 0,15."""
    n_ok = sum(statuses[s] == "ok" for s in statuses)
    vals = [nc_star[s] for s in statuses if statuses[s] in ("ok", "rejeté") and nc_star.get(s) is not None]
    mean = float(np.mean(vals)) if vals else None
    passed = (len(statuses) == rule["n_splits"] and n_ok >= rule["min_ok_splits"] and mean is not None
              and mean <= rule["max_mean_nc_star"] + FLOAT_TOL)
    return {"passed": bool(passed), "n_ok": n_ok, "statuses": statuses, "nc_star": nc_star,
            "mean_nc_star_defined": mean, "rule": rule}


def gate_G1(auc: dict, rule: dict = PARAMS["gate_G1"]) -> dict:
    """Porte G1 : AUC(Light CNN réel seul) − max(AUC durée seule, AUC niveau seul) ≥ 0,05."""
    floor = max(auc[f] for f in rule["floors"])
    margin = auc[rule["primary"]] - floor
    return {"passed": bool(margin >= rule["min_margin_auc"] - FLOAT_TOL), "margin": float(margin), "floor_max": float(floor),
            "auc": auc, "rule": rule}
