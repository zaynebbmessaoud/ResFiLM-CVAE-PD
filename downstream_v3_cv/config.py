"""Parameters of the five-fold speaker partition of the component ablation (`ablation_arch`)."""
import os
from pathlib import Path

from downstream_v3 import config as V3
from downstream_v3.config import EXPECTED_AMENDMENTS, read_json, sha256_json, write_json  # noqa: F401

REPO_DIR = Path(__file__).resolve().parent.parent
OUT_ROOT = Path(os.environ.get("ABL_ARCH_OUT", REPO_DIR / "ablation_arch_out"))

N_FOLDS = 5
CV_PARAMS = {
    "folds": {"method": "StratifiedKFold(n_splits=5, shuffle=True, random_state=4244)", "n_splits": N_FOLDS,
              "random_state": 4244, "speaker_table_order": "speaker_id trié (ordre lexicographique)",
              "n_test_per_fold": 20, "max_class_count_diff": 1},
    "val": dict(V3.PARAMS["val"]),
    "window_seed": 4244,
}
