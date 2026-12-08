"""
[AVAL-2] D0 — Générateurs v70 et audit de confirmation (porte G0).

Pour chaque split 0 à 3 : générateur gelé (tpool, l1, E* = 112, calendrier de β sur 150 époques arrêté à 112,
graine 42) entraîné sur les 70 locuteurs d'entraînement du split (les 10 de validation exclus) ; audit A1
inchangé (`pipeline_a2.null_audit_after_training` : mesure d'origine puis N1, N2, nc*) sur les 10 locuteurs de
validation du split, modes prior et interp. Points de contrôle : `<OUT>/generators_v70/runs_cyc/`.
Les générateurs finaux à 80 locuteurs (`generator_v3_out/runs_cyc/final_split*`) ne sont PAS utilisés.
"""
from pathlib import Path

from downstream_v3.config import (EXPECTED_AMENDMENTS, OUT_ROOT, PARAMS, GateStop, check_ckpt_amendments,
                                  read_json, write_json)
from downstream_v3.metrics import gate_G0

V70_TAG = "70 locuteurs d'entraînement (10 de validation exclus), aval v3"


def v70_config(split: int, pre_hash: str, amendments: dict = None) -> dict:
    from generator_v3.cycle import run_config_cyc
    g = PARAMS["generator"]
    am = {**(amendments or EXPECTED_AMENDMENTS), "aval_v70": V70_TAG}
    return run_config_cyc(g["arch"], g["loss"], g["seed"], am, split_seed=split, purpose="final",
                          fixed_epochs=g["E_star"], pre_hash=pre_hash)


def gen_dir(out_root=None) -> Path:
    return Path(out_root or OUT_ROOT) / "generators_v70" / "runs_cyc"


def run_dir_of(split: int, pre_hash: str, out_root=None, amendments=None) -> Path:
    from generator_v3.config import run_name
    return gen_dir(out_root) / run_name(v70_config(split, pre_hash, amendments))


def train_and_audit(src, out_root=None, max_epochs=None, amendments=None, verbose=True) -> dict:
    """Entraînement v70 (reprise : run terminé repris tel quel) puis audit A1. `max_epochs` : fumée seulement."""
    from generator_v3.audit import A1_PARAMS
    from generator_v3.pipeline_a2 import null_audit_after_training
    from generator_v3.train import train_run_cycle_end
    if max_epochs is not None and not src.smoke:
        raise GateStop("[AVAL] max_epochs réservé à l'essai de fumée")
    cfg = v70_config(src.split, src.pre_hash, amendments)
    data = src.vae_data()
    assert data["counts"]["train_speakers"] == len(src.train70_speakers)
    s = train_run_cycle_end(cfg, data=data, runs_dir=gen_dir(out_root), max_epochs=max_epochs, verbose=verbose)
    rd = gen_dir(out_root) / s["run"]
    if not src.smoke:
        check_ckpt_amendments(rd / "best.pt")
    na = null_audit_after_training(rd, data, {"pre_hash": src.pre_hash, "a1": {"params": A1_PARAMS}}, verbose=verbose)
    m = na.get("modes", {})
    return {"split": src.split, "run_dir": str(rd), "status": s["status"], "train_speakers": data["counts"]["train_speakers"],
            "val_speakers": sorted(set(data["meta_val"].speaker_id)), "test_speakers": src.test_speakers,
            "modes": {k: {"status": v["status"], "nc_star": v["nc_star"], "nc_star_ci95": v["nc_star_ci95"],
                          "fragile": v["fragile"], "nc_orig": v["nc_orig"]} for k, v in m.items()},
            "ckpt_sha256": na.get("ckpt_sha256"), "truncated": bool(s.get("truncated")),
            "train_time_s": s["train_time_s"]}


def decide_G0(results: dict, out_root=None, enforce: bool = True) -> dict:
    """Porte G0 sur les 4 splits ; écrit `<OUT>/D0/gate_G0.json` ; GateStop si elle n'est pas franchie."""
    st = {s: r["modes"].get("prior", {}).get("status", "absent") for s, r in results.items()}
    nc = {s: r["modes"].get("prior", {}).get("nc_star") for s, r in results.items()}
    g = gate_G0(st, nc)
    g["interp"] = {s: r["modes"].get("interp", {}).get("status") for s, r in results.items()}
    g["per_split"] = results
    write_json(g, Path(out_root or OUT_ROOT) / "D0" / "gate_G0.json")
    if enforce and not g["passed"]:
        raise GateStop(f"[AVAL] porte G0 non franchie : {g['n_ok']} split(s) ok, nc* moyen {g['mean_nc_star_defined']} ; arrêt")
    return g


def load_G0(out_root=None) -> dict:
    return read_json(Path(out_root or OUT_ROOT) / "D0" / "gate_G0.json")
