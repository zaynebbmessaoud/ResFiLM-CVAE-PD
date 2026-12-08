"""
Five-fold speaker partition of the component ablation (identifiers only, no audio or spectrogram).

Plis : `StratifiedKFold(n_splits=5, shuffle=True, random_state=4244)` sur la table des locuteurs (une ligne par
locuteur, triée par `speaker_id`, étiquette = classe). Dans les 80 locuteurs d'entraînement d'un pli :
10 de validation par `generator_v3.data.val_split` (GroupShuffleSplit(0,125, 4242), le même appel que v3, sur
les enregistrements non bouclés dans l'ordre du manifeste), le reste = 70 locuteurs d'entraînement.
"""
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from downstream_v3_cv.config import CV_PARAMS, OUT_ROOT, read_json, sha256_json, write_json


class FoldError(RuntimeError):
    """Plis non conformes (§2.2) : arrêt."""


def speaker_table(rec: pd.DataFrame) -> pd.DataFrame:
    t = rec.groupby("speaker_id", as_index=False).agg(label=("label", "first"), n_labels=("label", "nunique"))
    if (t.n_labels != 1).any():
        raise FoldError("[CV] un locuteur a deux étiquettes")
    return t.drop(columns="n_labels").sort_values("speaker_id").reset_index(drop=True)


def make_folds(rec: pd.DataFrame, n_test_expected=None) -> dict:
    """Plis (fonction pure) à partir du tableau des enregistrements (recording_id, speaker_id, label, looped),
    dans l'ordre du manifeste. Renvoie {k: {"test", "val", "train70", "train80"}} (listes triées de locuteurs)."""
    from sklearn.model_selection import StratifiedKFold
    from generator_v3.config import DEFAULTS as GDEF
    from generator_v3.data import val_split
    f = CV_PARAMS["folds"]
    t = speaker_table(rec)
    skf = StratifiedKFold(n_splits=f["n_splits"], shuffle=True, random_state=f["random_state"])
    folds = {}
    for k, (_, te) in enumerate(skf.split(t.speaker_id, t.label)):
        test = sorted(t.speaker_id.iloc[te])
        r80 = rec[~rec.speaker_id.isin(test)]
        kept = r80[r80.looped == 0].reset_index(drop=True)
        _, rec_va = val_split(kept, GDEF)
        val = sorted(set(kept.set_index("recording_id").loc[rec_va].speaker_id))
        train80 = sorted(set(r80.speaker_id))
        folds[k] = {"test": test, "val": val, "train70": sorted(set(train80) - set(val)), "train80": train80}
    check_folds(folds, rec, n_test_expected)
    return folds


def check_folds(folds: dict, rec: pd.DataFrame, n_test_expected=None) -> None:
    """Assertions du §2.2 ; FoldError au premier écart."""
    lab = speaker_table(rec).set_index("speaker_id").label
    all_spk = set(lab.index)
    seen = Counter(s for f in folds.values() for s in f["test"])
    if set(seen) != all_spk or any(v != 1 for v in seen.values()):
        raise FoldError("[CV] un locuteur n'est pas dans exactement un pli de test")
    n_exp = n_test_expected if n_test_expected is not None else len(all_spk) // len(folds)
    counts = {}
    for k, f in folds.items():
        if len(f["test"]) != n_exp:
            raise FoldError(f"[CV] pli {k} : {len(f['test'])} locuteurs de test ≠ {n_exp}")
        te, va, tr = set(f["test"]), set(f["val"]), set(f["train70"])
        if te & va or te & tr or va & tr or (te | va | tr) != all_spk:
            raise FoldError(f"[CV] pli {k} : rôles non disjoints ou incomplets")
        if len(set(lab.loc[f["val"]])) < 2:
            raise FoldError(f"[CV] pli {k} : validation à une seule classe ; arrêt (la graine n'est pas changée)")
        counts[k] = {c: int((lab.loc[f["test"]] == c).sum()) for c in (0, 1)}
        r_te = set(rec[rec.speaker_id.isin(te)].recording_id)
        r_tr = set(rec[rec.speaker_id.isin(tr | va)].recording_id)
        if r_te & r_tr:
            raise FoldError(f"[CV] pli {k} : enregistrements communs entre entraînement et test")
    for c in (0, 1):
        v = [counts[k][c] for k in folds]
        if max(v) - min(v) > CV_PARAMS["folds"]["max_class_count_diff"]:
            raise FoldError(f"[CV] classe {c} : effectifs de test {v} (écart > 1)")


def v3_test_sets(rec: pd.DataFrame) -> dict:
    """Locuteurs de test des splits de v3 (0 à 3 et 42), par `preprocess_v3.get_split` (identifiants seulement)."""
    from preprocess_v3.preprocess_v3 import get_split
    return {s: sorted(set(rec.iloc[get_split(rec, s, 0.2)[1]].speaker_id)) for s in (0, 1, 2, 3, 42)}


def run_X0(rec: pd.DataFrame, pre_hash: str, out_root=None, n_test_expected=None) -> dict:
    """Écrit `folds.json` (locuteurs par pli et par rôle, hash) avant tout calcul ; s'il existe, il doit être
    identique (sinon arrêt)."""
    o = Path(out_root or OUT_ROOT)
    folds = make_folds(rec, n_test_expected)
    lab = speaker_table(rec).set_index("speaker_id").label
    v3 = v3_test_sets(rec)
    overlap = {s: {"v3_test_0_3": sum(s in v3[i] for i in (0, 1, 2, 3)), "v3_test_42": int(s in v3[42])}
               for s in sorted(lab.index)}
    body = {"params": CV_PARAMS["folds"], "val": CV_PARAMS["val"], "pre_hash": pre_hash,
            "folds": {str(k): v for k, v in folds.items()},
            "class_counts_test": {str(k): {str(c): int((lab.loc[f["test"]] == c).sum()) for c in (0, 1)}
                                  for k, f in folds.items()},
            "class_counts_val": {str(k): {str(c): int((lab.loc[f["val"]] == c).sum()) for c in (0, 1)}
                                 for k, f in folds.items()}}
    doc = {**body, "folds_hash": sha256_json(body), "overlap_with_v3_informative": overlap,
           "overlap_summary": {"n_times_in_v3_tests_0_3": dict(sorted(Counter(v["v3_test_0_3"] for v in overlap.values()).items())),
                               "n_in_v3_test_42": int(sum(v["v3_test_42"] for v in overlap.values()))}}
    p = o / "folds.json"
    if p.exists():
        old = read_json(p)
        if old["folds_hash"] != doc["folds_hash"]:
            raise FoldError("[CV] folds.json existant différent des plis recalculés : arrêt")
        return old
    write_json(doc, p)
    return doc


def load_folds(out_root=None) -> dict:
    d = read_json(Path(out_root or OUT_ROOT) / "folds.json")
    body = {k: d[k] for k in ("params", "val", "pre_hash", "folds", "class_counts_test", "class_counts_val")}
    if sha256_json(body) != d["folds_hash"]:
        raise FoldError("[CV] folds.json modifié (hash recalculé différent)")
    return d
