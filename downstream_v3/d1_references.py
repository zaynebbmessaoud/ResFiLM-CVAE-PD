"""
[AVAL-3] D1 — Références sans augmentation et porte G1, split 42, locuteurs d'ENTRAÎNEMENT seulement.

StratifiedGroupKFold (5 plis, groupes = locuteurs, random_state = 42) sur les 80 locuteurs d'entraînement du
split 42. Dans chaque pli, l'arrêt précoce des CNN utilise des locuteurs de validation internes tirés parmi les
locuteurs d'entraînement du pli (GroupShuffleSplit(test_size = 0,125, random_state = 4242), même règle que pour
les splits) ; les fenêtres d'entraînement (K = 5) servent à l'apprentissage, les fenêtres équidistantes (K = 3)
à l'évaluation. Prédictions hors pli agrégées au niveau locuteur, puis AUC. Le test du split 42 n'est jamais lu.
"""
from pathlib import Path

import numpy as np

from downstream_v3 import classifiers as C
from downstream_v3.config import OUT_ROOT, PARAMS, GateStop, read_json, write_json
from downstream_v3.metrics import binary_metrics, gate_G1, to_speaker

CV_SEED = 42


def inner_val(speakers, labels):
    """Locuteurs de validation internes (même règle GroupShuffleSplit que les splits)."""
    from sklearn.model_selection import GroupShuffleSplit
    v = PARAMS["val"]
    spk = np.asarray(speakers)
    gss = GroupShuffleSplit(n_splits=1, test_size=v["test_size"], random_state=v["random_state"])
    tr, va = next(gss.split(spk, np.asarray(labels), spk))
    return set(spk[va])


def folds(meta_eval):
    from sklearn.model_selection import StratifiedGroupKFold
    sp = meta_eval.drop_duplicates("speaker_id")[["speaker_id", "label"]].reset_index(drop=True)
    sgkf = StratifiedGroupKFold(n_splits=PARAMS["gate_G1"]["cv_folds"], shuffle=True, random_state=CV_SEED)
    return [(set(sp.speaker_id[tr]), set(sp.speaker_id[va])) for tr, va in sgkf.split(sp, sp.label, sp.speaker_id)]


def run_D1(src, out_root=None, tiny: bool = False, max_epochs=None, seeds=None, enforce: bool = True,
           verbose=True) -> dict:
    out = Path(out_root or OUT_ROOT) / "D1"
    path = out / "references_42.json"
    if path.exists():
        print(f"[AVAL] {path.name} existe : D1 non recalculée")
        res = read_json(path)
        return _gate(res, out, enforce)
    assert src.split == PARAMS["splits"]["calibration"] or src.smoke
    seeds = seeds or PARAMS["cnn"]["seeds"]
    d = src.cv_data()
    Xtr, mtr, Xev, mev = d["X_train"], d["meta_train"], d["X_eval"], d["meta_eval"]
    rec = src.recording_table(sorted(set(mtr.recording_id)))
    dur = rec.set_index("recording_id").dur_s
    feats = {"logreg_stats": (C.temporal_stats(Xtr), C.temporal_stats(Xev)),
             "floor_level": (C.window_level(Xtr), C.window_level(Xev)),
             "floor_duration": (dur.loc[mtr.recording_id].to_numpy()[:, None], dur.loc[mev.recording_id].to_numpy()[:, None])}
    acoustic_note = None
    try:
        seg_tr, sr = src.waveform_windows(mtr)
        seg_ev, _ = src.waveform_windows(mev)
        A_tr, engine = C.acoustic_features(seg_tr, sr)
        A_ev, _ = C.acoustic_features(seg_ev, sr)
        feats["acoustic"] = (A_tr, A_ev)
        acoustic_note = f"moteur {engine}"
    except FileNotFoundError as e:
        acoustic_note = f"NON CALCULÉE : {e}"
    oof = {k: np.full(len(mev), np.nan) for k in list(feats) + ["light_cnn", "cdil_cnn"]}
    n_imputed = 0
    for fi, (tr_spk, va_spk) in enumerate(folds(mev)):
        assert not tr_spk & va_spk
        mt = mtr.speaker_id.isin(tr_spk).to_numpy()
        mv = mev.speaker_id.isin(va_spk).to_numpy()
        sp_tr = mtr[mt].drop_duplicates("speaker_id")
        ival = inner_val(sp_tr.speaker_id, sp_tr.label)
        fit_m = mt & ~mtr.speaker_id.isin(ival).to_numpy()
        es_m = mev.speaker_id.isin(ival).to_numpy()
        for k, (Ftr, Fev) in feats.items():
            Ftr_, Fev_ = Ftr[fit_m], Fev[mv]
            if k == "acoustic":
                Ftr_, Fev_, nn = C.impute_train_median(Ftr_, Fev_)
                n_imputed += nn
            oof[k][mv] = C.predict_logreg(C.fit_logreg(Ftr_, mtr.label.to_numpy()[fit_m]), Fev_)
        for name in ("light_cnn", "cdil_cnn"):
            ps = []
            for s in seeds:
                m, _ = C.train_cnn(name, Xtr[fit_m], mtr.label.to_numpy()[fit_m], Xev[es_m], mev.label.to_numpy()[es_m],
                                   seed=s, max_epochs=max_epochs, tiny=tiny)
                ps.append(C.predict_cnn(m, Xev[mv]))
            oof[name][mv] = np.mean(ps, axis=0)   # moyenne des graines (même agrégation que D5)
        if verbose:
            print(f"[D1] pli {fi + 1} : {len(tr_spk)} locuteurs d'entraînement ({len(ival)} de validation interne), "
                  f"{len(va_spk)} hors pli")
    res = {"split": src.split, "n_speakers": int(mev.speaker_id.nunique()), "acoustic": acoustic_note,
           "n_acoustic_imputed": n_imputed, "cv": {"method": "StratifiedGroupKFold", "folds": PARAMS["gate_G1"]["cv_folds"],
                                                  "random_state": CV_SEED}, "metrics": {}}
    for k, p in oof.items():
        if np.isnan(p).any():
            continue
        res["metrics"][k] = binary_metrics(*_spk(mev, p))
    write_json(res, path)
    return _gate(res, out, enforce)


def _spk(meta, p):
    s = to_speaker(meta, p)
    return s.label.to_numpy(), s.prob.to_numpy()


def _gate(res, out, enforce):
    auc = {k: v["auc"] for k, v in res["metrics"].items()}
    g = gate_G1(auc)
    write_json(g, out / "gate_G1.json")
    if enforce and not g["passed"]:
        raise GateStop(f"[AVAL] porte G1 non franchie : marge {g['margin']:.3f} < {g['rule']['min_margin_auc']} ; arrêt")
    return {**res, "gate_G1": g}
