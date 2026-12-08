"""Manifest used to build the five-fold speaker partition of the component ablation."""


def _manifest():
    from preprocess_v3 import preprocess_v3 as pv
    cfg = pv.load_config(pv.CONFIG_PATH, require_frozen=True)
    df = pv.load_manifest(pv.DEFAULT_OUT_DIR)
    pv.check_manifest_hash(df, cfg, require_full=True)
    return df, cfg["full_hash"]
