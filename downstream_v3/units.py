"""
[AVAL-6] D4 — Entraînement des classifieurs par unité (analyse × scénario × classifieur × split × graine), avec
reprise ; et D8 — scoring final (lecture du test UNE fois, après le gel).

Analyses :
  - `primary` : tous les enregistrements (entraînement et test), 8 scénarios × 3 classifieurs × 3 graines ;
  - `no_looped` (sensibilité, informative) : sans les enregistrements bouclés en entraînement et en test,
    Light CNN, scénarios S1 et S4 (le contraste primaire) ;
  - `reference` : acoustique classique, durée seule, niveau seul (réel seul, non augmenté).
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from downstream_v3 import classifiers as C
from downstream_v3 import scenarios as SC
from downstream_v3.config import (CLASSIFIERS, OUT_ROOT, PARAMS, REFERENCES, SCENARIOS, params_hash, read_json,
                                  sha256_json, tree_hash, write_json)
from downstream_v3.metrics import to_speaker

SENSITIVITY = {"classifiers": ["light_cnn"], "scenarios": ["S1", "S4"]}


def unit_list(split: int, seeds=None) -> list:
    seeds = seeds or PARAMS["cnn"]["seeds"]
    u = [("primary", sc, clf, s) for sc in SCENARIOS for clf in CLASSIFIERS for s in seeds]
    u += [("no_looped", sc, clf, s) for sc in SENSITIVITY["scenarios"] for clf in SENSITIVITY["classifiers"] for s in seeds]
    u += [("reference", ref, ref, 0) for ref in REFERENCES]
    return u


def unit_dir(split, analysis, scenario, clf, seed, out_root=None) -> Path:
    return Path(out_root or OUT_ROOT) / "models" / f"split{split}" / analysis / scenario / f"{clf}_s{seed}"


def _arr_hash(*a) -> str:
    h = hashlib.sha256()
    for x in a:
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def _features(clf, X, meta, src, rec_table=None, allow_test=False):
    if clf == "logreg_stats":
        return C.temporal_stats(X)
    if clf == "floor_level":
        return C.window_level(X)
    if clf == "floor_duration":
        return rec_table.set_index("recording_id").dur_s.loc[meta.recording_id].to_numpy()[:, None]
    if clf == "acoustic":
        seg, sr = src.waveform_windows(meta, allow_test=allow_test)
        return C.acoustic_features(seg, sr)[0]
    raise ValueError(clf)


def train_unit(src, unit, data_cache: dict, synth, out_root=None, tiny=False, max_epochs=None, verbose=True) -> dict:
    import joblib
    import torch
    analysis, scenario, clf, seed = unit
    d = unit_dir(src.split, *unit, out_root=out_root)
    key = "no_looped" if analysis == "no_looped" else "all"
    if key not in data_cache:
        data_cache[key] = src.classifier_data(include_looped=(key == "all"))
    data = data_cache[key]
    seeds = PARAMS["cnn"]["seeds"]
    k = seeds.index(seed) if seed in seeds else 0
    if analysis == "reference":
        X, y, is_syn = data["X_train"], data["y_train"], np.zeros(len(data["y_train"]), bool)
    else:
        X, y, is_syn = SC.build(scenario, data["X_train"], data["y_train"], synth, seed, k)
    uh = sha256_json({"params": params_hash(), "unit": list(unit), "split": src.split, "X": _arr_hash(X, y),
                      "val": _arr_hash(data["X_val"], data["y_val"])})
    done = d / "done.json"
    if done.exists() and read_json(done).get("unit_hash") == uh:
        return read_json(done)
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    info = {}
    if clf in ("light_cnn", "cdil_cnn"):
        m, info = C.train_cnn(clf, X, y, data["X_val"], data["y_val"], seed=seed, max_epochs=max_epochs, tiny=tiny)
        torch.save({k_: v.cpu() for k_, v in m.state_dict().items()}, d / "model.pt")
        pv = C.predict_cnn(m, data["X_val"])
    else:
        rec = src.recording_table(sorted(set(data["meta_train"].recording_id) | set(data["meta_val"].recording_id)))
        if analysis == "reference":
            Ftr = _features(clf, X, data["meta_train"], src, rec)
            Fva = _features(clf, data["X_val"], data["meta_val"], src, rec)
        else:
            Ftr, Fva = C.temporal_stats(X), C.temporal_stats(data["X_val"])
        med = None
        if clf == "acoustic":
            Ftr, Fva, n_nan = C.impute_train_median(Ftr, Fva)
            med = np.nanmedian(Ftr, axis=0)
            info["n_imputed"] = n_nan
        m = C.fit_logreg(Ftr, y)
        joblib.dump({"model": m, "median": med}, d / "model.joblib")
        pv = C.predict_logreg(m, Fva)
    sv = to_speaker(data["meta_val"], pv)
    from downstream_v3.metrics import binary_metrics
    res = {"unit": list(unit), "split": src.split, "unit_hash": uh, "n_train": int(len(y)), "n_synthetic": int(is_syn.sum()),
           "n_per_class": {str(c): int((y == c).sum()) for c in (0, 1)}, "val_speaker": binary_metrics(sv.label, sv.prob),
           "train_info": {k_: v for k_, v in info.items() if k_ != "val_loss"}, "time_s": time.time() - t0}
    np.savez_compressed(d / "val_pred.npz", prob=pv)
    write_json(res, done)
    if verbose:
        print(f"[D4] split {src.split} {analysis}/{scenario}/{clf}/s{seed} : n = {len(y)} ({int(is_syn.sum())} synth.), "
              f"AUC val. locuteur {res['val_speaker']['auc']:.3f}, {res['time_s']:.0f} s")
    return res


def run_D4(src, out_root=None, tiny=False, max_epochs=None, seeds=None, verbose=True) -> list:
    from downstream_v3.d2_pools import load_variant
    cache, out = {}, []
    synth = lambda name: load_variant(src.split, name, out_root)  # noqa: E731
    for u in unit_list(src.split, seeds):
        out.append(train_unit(src, u, cache, synth, out_root, tiny, max_epochs, verbose))
    return out


# ============================================================================================================
# D8 — gel puis scoring final
# ============================================================================================================
class _D8Token:
    phase = "D8"


def freeze_inputs(out_root=None, splits=None) -> dict:
    """Hashs de tout ce qui précède D8 (portes, références, générateurs v70, pools, modèles) et de PARAMS."""
    o = Path(out_root or OUT_ROOT)
    return {"params_hash": params_hash(), "splits": list(splits or PARAMS["splits"]["confirmation"]),
            "D0": tree_hash(o / "D0"), "D1": tree_hash(o / "D1"), "generators_v70": tree_hash(o / "generators_v70"),
            "pools": tree_hash(o / "pools"), "models": tree_hash(o / "models")}


def write_freeze(out_root=None, splits=None) -> dict:
    """Écrit `freeze_D8.json` AVANT toute lecture de test ; s'il existe, les entrées doivent être identiques."""
    o = Path(out_root or OUT_ROOT)
    path = o / "freeze_D8.json"
    cur = freeze_inputs(out_root, splits)
    if path.exists():
        old = read_json(path)
        if {k: v for k, v in old.items() if k != "sha256"} != cur:
            raise RuntimeError("[AVAL] entrées modifiées depuis le gel de D8 : scoring refusé")
        return old
    doc = {**cur, "sha256": sha256_json(cur)}
    write_json(doc, path)
    return doc


def score_split(src, out_root=None, seeds=None, tiny=False, verbose=True) -> dict:
    """Lecture du test du split (une fois) et prédiction de toutes les unités ; un score déjà écrit n'est pas
    recalculé (reprise)."""
    import joblib
    import torch
    write_freeze(out_root)
    src.unlock_test(_D8Token())
    o = Path(out_root or OUT_ROOT) / "scores" / f"split{src.split}"
    tests = {}
    n_scored = 0
    for u in unit_list(src.split, seeds):
        analysis, scenario, clf, seed = u
        path = o / analysis / scenario / f"{clf}_s{seed}.csv"
        if path.exists():
            continue
        key = "no_looped" if analysis == "no_looped" else "all"
        if key not in tests:
            Xt, mt = src.test_windows(include_looped=(key == "all"))
            assert set(mt.speaker_id) <= set(src.test_speakers)
            tests[key] = (Xt, mt)
        Xt, mt = tests[key]
        d = unit_dir(src.split, *u, out_root=out_root)
        if not (d / "done.json").exists():
            raise RuntimeError(f"[AVAL] unité non entraînée : {u}")
        if clf in ("light_cnn", "cdil_cnn"):
            m = C.make_cnn(clf, tiny).to(C.DEVICE)
            m.load_state_dict(torch.load(d / "model.pt", map_location=C.DEVICE))
            p = C.predict_cnn(m, Xt)
        else:
            j = joblib.load(d / "model.joblib")
            if analysis == "reference":
                F_ = _features(clf, Xt, mt, src, src.recording_table(sorted(set(mt.recording_id))), allow_test=True)
            else:
                F_ = C.temporal_stats(Xt)
            if j["median"] is not None:
                F_ = np.where(np.isnan(F_), j["median"], F_)
            p = C.predict_logreg(j["model"], F_)
        path.parent.mkdir(parents=True, exist_ok=True)
        to_speaker(mt, p).to_csv(path, index=False)
        np.savez_compressed(path.with_suffix(".npz"), prob=p, recording_id=mt.recording_id.to_numpy().astype(str))
        n_scored += 1
    if verbose:
        print(f"[D8] split {src.split} : {n_scored} unités notées sur le test")
    return {"split": src.split, "n_scored": n_scored, "test_speakers": src.test_speakers}


def load_scores(split, analysis, scenario, clf, seeds, out_root=None) -> list:
    o = Path(out_root or OUT_ROOT) / "scores" / f"split{split}" / analysis / scenario
    return [pd.read_csv(o / f"{clf}_s{s}.csv", dtype={"speaker_id": str}) for s in seeds]
