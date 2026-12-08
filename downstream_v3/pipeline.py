"""
Enchaînement de l'expérience en aval v3 (D0 à D9). Chaque phase réelle : porte de hachage, empreintes des
fichiers antérieurs avant / après, reprise. Les phases s'arrêtent sur leur porte (G0 après D0, G1 après D1).

    python -m downstream_v3.pipeline gate
    python -m downstream_v3.pipeline d0          # générateurs v70 (4 splits) + audit A1 + porte G0
    python -m downstream_v3.pipeline d1          # références split 42 + porte G1
    python -m downstream_v3.pipeline d2          # pools et sélection (exige G0 et G1 franchies)
    python -m downstream_v3.pipeline d4          # classifieurs (exige G0 et G1)
    python -m downstream_v3.pipeline d8          # gel puis lecture des tests (une fois)
    python -m downstream_v3.pipeline analyze     # D5, D6, D7, rapport
    python -m downstream_v3.pipeline smoke       # essai de fumée complet (jeu factice, CPU)
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from downstream_v3.config import (GEN_OUT, OUT_ROOT, PARAMS, GateStop, check_protected, hash_gate, protected_hashes,
                                  read_json, write_json)

SPLITS = PARAMS["splits"]["confirmation"]


class _Phase:
    """Porte de hachage + fichiers antérieurs inchangés autour d'une phase réelle."""

    def __init__(self, name, out_root):
        self.name, self.out = name, Path(out_root or OUT_ROOT)

    def __enter__(self):
        self.gate = hash_gate()
        self.before = protected_hashes()
        write_json({k: v for k, v in self.gate.items() if k != "frozen"}, self.out / "hash_gate.json")
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        check_protected(self.before)
        print(f"[AVAL] phase {self.name} : {(time.time() - self.t0) / 60:.1f} min ; fichiers antérieurs intacts")
        return False


def _gates_passed(out_root):
    o = Path(out_root or OUT_ROOT)
    for g in ("D0/gate_G0.json", "D1/gate_G1.json"):
        if not (o / g).exists() or not read_json(o / g)["passed"]:
            raise GateStop(f"[AVAL] {g} absente ou non franchie : phase refusée")


def phase_d0(out_root=None):
    from downstream_v3.d0_generators import decide_G0, train_and_audit
    from downstream_v3.data import RealSource
    with _Phase("D0", out_root):
        res = {s: train_and_audit(RealSource(s), out_root) for s in SPLITS}
        return decide_G0(res, out_root)


def phase_d1(out_root=None):
    from downstream_v3.d1_references import run_D1
    from downstream_v3.data import RealSource
    with _Phase("D1", out_root):
        return run_D1(RealSource(PARAMS["splits"]["calibration"]), out_root)


def phase_d2(out_root=None):
    from downstream_v3.d0_generators import run_dir_of
    from downstream_v3.d2_pools import run_D2
    from downstream_v3.data import RealSource
    _gates_passed(out_root)
    with _Phase("D2", out_root) as ph:
        return {s: run_D2(RealSource(s), run_dir_of(s, ph.gate["preprocess_full_hash"], out_root) / "best.pt", out_root)
                for s in SPLITS}


def phase_d4(out_root=None):
    from downstream_v3.data import RealSource
    from downstream_v3.units import run_D4
    _gates_passed(out_root)
    with _Phase("D4", out_root):
        return {s: run_D4(RealSource(s), out_root) for s in SPLITS}


def phase_d8(out_root=None):
    from downstream_v3.data import RealSource
    from downstream_v3.units import score_split
    _gates_passed(out_root)
    with _Phase("D8", out_root):
        return {s: score_split(RealSource(s), out_root) for s in SPLITS}


def phase_analyze(out_root=None, splits=SPLITS, smoke=False, sources=None, B=None, seeds=None):
    from downstream_v3 import analysis as A
    from downstream_v3.report import write_report
    o = Path(out_root or OUT_ROOT)
    if sources is None:
        from downstream_v3.data import RealSource
        sources = {s: RealSource(s) for s in splits}
    all_spk = sorted(set(sources[splits[0]].rec_all.speaker_id))
    M = A.run_D5(splits, out_root, seeds)
    S = A.run_D6(splits, all_spk, out_root, seeds, B=B)
    D = {"signal": {str(s): A.run_D7_signal(sources[s], out_root) for s in splits}}
    D["figures"] = A.figures(S, M, splits, out_root)
    D["figures"]["s4_samples"] = A.figure_s4_grid(splits[0], out_root)
    write_json(D, o / "results" / "diagnostics.json")
    return write_report(splits, out_root, smoke=smoke)


# ============================================================================================================
def smoke(out_root, splits=(0, 1), verbose=False) -> dict:
    """Essai de fumée de toute la chaîne (jeu factice ≈ 16 locuteurs × 3 enregistrements, 2 splits, CPU) :
    générateur v3 réel tronqué à 2 époques, CNN tronqués, pool réduit, LPIPS remplacé par une distance L1
    (le réseau LPIPS n'est pas téléchargé). Les portes sont évaluées mais non bloquantes ; rien n'est écrit hors
    de `out_root`."""
    import numpy as np
    import torch
    from downstream_v3 import d2_pools as D2
    from downstream_v3.d0_generators import decide_G0, train_and_audit
    from downstream_v3.d1_references import run_D1
    from downstream_v3.data import FakeSource
    from downstream_v3.units import run_D4, score_split
    out_root = Path(out_root)
    if out_root.exists():
        shutil.rmtree(out_root)
    T = {}
    src = {s: FakeSource(s) for s in splits}
    l1 = lambda a, b: (a - b).abs().flatten(1).mean(1)  # noqa: E731
    saved = dict(PARAMS["pool"])
    PARAMS["pool"].update(n_candidates_per_class=120, n_selected_per_class=20)
    try:
        t = time.time()
        g0 = {s: train_and_audit(src[s], out_root, max_epochs=2, verbose=verbose) for s in splits}
        g0 = decide_G0(g0, out_root, enforce=False); T["D0"] = time.time() - t; print("[SMOKE] D0", round(T["D0"]), "s", flush=True)
        t = time.time()
        g1 = run_D1(FakeSource(42), out_root, tiny=True, max_epochs=2, enforce=False, verbose=verbose); T["D1"] = time.time() - t; print("[SMOKE] D1", round(T["D1"]), "s", flush=True)
        t = time.time()
        from downstream_v3.d0_generators import run_dir_of
        d2 = {s: D2.run_D2(src[s], run_dir_of(s, "synthetic", out_root) / "best.pt", out_root, smoke=True,
                           lpips_distance=l1, verbose=verbose) for s in splits}
        T["D2"] = time.time() - t; print("[SMOKE] D2", round(T["D2"]), "s", flush=True)
        t = time.time()
        d4 = {s: run_D4(src[s], out_root, tiny=True, max_epochs=2, verbose=verbose) for s in splits}; T["D4"] = time.time() - t; print("[SMOKE] D4", round(T["D4"]), "s", flush=True)
        t = time.time()
        d8 = {s: score_split(src[s], out_root, tiny=True, verbose=verbose) for s in splits}; T["D8"] = time.time() - t; print("[SMOKE] D8", round(T["D8"]), "s", flush=True)
        t = time.time()
        rep = phase_analyze(out_root, list(splits), smoke=True, sources=src, B=200); T["D5-D9"] = time.time() - t
    finally:
        PARAMS["pool"].clear(); PARAMS["pool"].update(saved)
    res = {"times_s": T, "gate_G0": {k: g0[k] for k in ("passed", "n_ok", "mean_nc_star_defined")},
           "gate_G1": g1["gate_G1"], "report": str(rep), "n_units": {s: len(v) for s, v in d4.items()},
           "scored": {s: v["n_scored"] for s, v in d8.items()}}
    write_json(res, out_root / "smoke_summary.json")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Expérience en aval v3")
    ap.add_argument("phase", choices=["gate", "d0", "d1", "d2", "d4", "d8", "analyze", "smoke"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.phase == "gate":
        g = hash_gate()
        print({k: v for k, v in g.items() if k != "frozen"})
    elif a.phase == "smoke":
        print(smoke(a.out or (OUT_ROOT.parent / "downstream_v3_smoke")))
    else:
        r = {"d0": phase_d0, "d1": phase_d1, "d2": phase_d2, "d4": phase_d4, "d8": phase_d8, "analyze": phase_analyze}[a.phase](a.out)
        print(r if a.phase == "analyze" else "ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
