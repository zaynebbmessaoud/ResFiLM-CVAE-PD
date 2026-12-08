"""Post hoc contrasts of the logistic regression (S2-S0, S3-S0, S0 vs. floors), with the speaker bootstrap of the
main analysis. Needs the PC-GITA spectrograms and the synthetic pools (phase d2 of downstream_v3).

    PREPROCESS_V3_OUT_DIR=... DOWNSTREAM_V3_OUT=... python posthoc/logreg_contrasts.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from downstream_v3 import classifiers as C
from downstream_v3 import scenarios as SC
from downstream_v3.config import PARAMS
from downstream_v3.d2_pools import load_variant
from downstream_v3.data import RealSource
from downstream_v3.metrics import binary_metrics, bootstrap_auc, contrast, seed_average, to_speaker
from downstream_v3.units import _D8Token

SCEN = ("S0", "S1", "S2", "S3", "S4")
PAIRS = [("S4", "S0"), ("S4", "S1"), ("S4", "S2"), ("S4", "S3"),          # reproduce the pre-declared contrasts
         ("S2", "S0"), ("S3", "S0"), ("S0", "floor_duration"), ("S0", "floor_level")]   # post hoc

scores = {n: {} for n in SCEN + ("floor_duration", "floor_level")}
speakers = None
for s in PARAMS["splits"]["confirmation"]:
    src = RealSource(s)
    speakers = sorted(set(src.rec_all.speaker_id))
    d = src.classifier_data()
    src.unlock_test(_D8Token())
    Xt, mt = src.test_windows()
    for n in SCEN:
        frames = []
        for k, seed in enumerate(PARAMS["cnn"]["seeds"]):
            X, y, _ = SC.build(n, d["X_train"], d["y_train"], lambda v: load_variant(s, v), seed, k)
            frames.append(to_speaker(mt, C.predict_logreg(C.fit_logreg(C.temporal_stats(X), y), C.temporal_stats(Xt))))
        scores[n][s] = seed_average(frames)
    dur = src.rec_all.set_index("recording_id").dur_s
    feats = {"floor_duration": lambda X, m: dur.loc[m.recording_id].to_numpy()[:, None],
             "floor_level": lambda X, m: C.window_level(X)}
    for n, f in feats.items():
        m = C.fit_logreg(f(d["X_train"], d["meta_train"]), d["y_train"])
        scores[n][s] = to_speaker(mt, C.predict_logreg(m, f(Xt, mt)))

point = {n: float(np.mean([binary_metrics(f.label, f.prob)["auc"] for f in p.values()])) for n, p in scores.items()}
boot = bootstrap_auc(scores, speakers)
for n, v in point.items():
    print(f"AUC {n:15s} {v:.3f}")
for a, b in PAIRS:
    c = contrast(boot, a, b, point)
    print(f"{a} - {b}: {c['delta_auc']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]")
