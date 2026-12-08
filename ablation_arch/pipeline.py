"""
Enchaînement de l'ablation d'architecture (exploratoire). Chaque phase réelle : gel vérifié (paramètres et code),
empreintes du code gelé (preprocess_v3, generator_v3, downstream_v3, downstream_v3_cv, cbvae_core.py,
frozen_rules.json, generator_v3_config.json) avant / après, reprise.

    python -m ablation_arch.pipeline a0                     # porte de hachage, folds.json recalculé, gel
    python -m ablation_arch.pipeline a1 [--folds 0 1] [--arms full nofilm] [--optional]
    python -m ablation_arch.pipeline a2 [--folds …] [--arms …] [--optional]
    python -m ablation_arch.pipeline a3                     # statistiques, décisions, rapport
    python -m ablation_arch.pipeline smoke                  # essai de fumée (données factices, CPU)
"""
import argparse
import hashlib
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ablation_arch.config import (ALL_ARMS, ARMS, EXPECTED_FOLDS_HASH, FOLDS, AblError, check_freeze, out,
                                  read_json, write_freeze, write_json)


# ------------------------------------------------------------------------------------------------ protections
def protected_paths() -> dict:
    import cbvae_core
    import downstream_v3
    import downstream_v3_cv
    import generator_v3
    import preprocess_v3
    from downstream_v3.config import GEN_OUT
    p = {m.__name__: Path(m.__file__).resolve().parent for m in (preprocess_v3, generator_v3, downstream_v3, downstream_v3_cv)}
    p["cbvae_core.py"] = Path(cbvae_core.__file__).resolve()
    p["frozen_rules.json"] = Path(cbvae_core.__file__).resolve().parent / "frozen_rules.json"
    p["generator_v3_config.json"] = Path(GEN_OUT) / "generator_v3_config.json"
    return p


def _hash(p: Path) -> str:
    if not p.exists():
        return "absent"
    h = hashlib.sha256()
    files = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file() and "__pycache__" not in x.parts
                                           and ".pytest_cache" not in x.parts)
    for f in files:
        h.update(f.relative_to(p.parent if p.is_file() else p).as_posix().encode() + b"\0")
        h.update(f.read_bytes())
    return h.hexdigest()


def protected_hashes() -> dict:
    return {k: _hash(v) for k, v in protected_paths().items()}


class _Phase:
    def __init__(self, name, out_root, need_freeze=True):
        self.name, self.out_root, self.need_freeze = name, out_root, need_freeze

    def __enter__(self):
        if self.need_freeze:
            self.freeze = check_freeze(self.out_root)
        self.before = protected_hashes()
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        after = protected_hashes()
        changed = [k for k in self.before if self.before[k] != after[k]]
        if changed:
            raise AblError(f"[ABL] fichiers gelés modifiés pendant {self.name} : {changed}")
        print(f"[ABL] phase {self.name} : {(time.time() - self.t0) / 60:.1f} min ; code gelé intact")
        return False


# ------------------------------------------------------------------------------------------------ sources
def _folds(out_root):
    from downstream_v3_cv.folds import load_folds
    d = load_folds(out(out_root))
    if d["folds_hash"] != EXPECTED_FOLDS_HASH and not read_json(out(out_root) / "freeze_ABL.json").get("smoke"):
        raise AblError(f"[ABL] folds_hash {d['folds_hash']} ≠ {EXPECTED_FOLDS_HASH}")
    return d["folds"]


def _src(k, out_root, smoke=False):
    if smoke:
        from downstream_v3_cv.data import FakeCVSource
        return FakeCVSource(k, _folds(out_root), n_per_class=15)
    from downstream_v3_cv.data import RealCVSource
    return RealCVSource(k, _folds(out_root))


def _arms(arms, optional):
    a = list(arms or ARMS)
    if optional:
        a += [x for x in ALL_ARMS if x not in a]
    return a


# ------------------------------------------------------------------------------------------------ phases
def phase_a0(out_root=None):
    """Porte de hachage (v3), folds.json recalculé depuis le manifeste et comparé au hash attendu, gel."""
    from downstream_v3.config import hash_gate
    from downstream_v3_cv.folds import run_X0
    from downstream_v3_cv.pipeline import _manifest
    with _Phase("A0", out_root, need_freeze=False):
        gate = hash_gate()
        df, pre = _manifest()
        doc = run_X0(df[["recording_id", "speaker_id", "label", "looped"]], pre, out(out_root))
        if doc["folds_hash"] != EXPECTED_FOLDS_HASH:
            raise AblError(f"[ABL] folds_hash recalculé {doc['folds_hash']} ≠ {EXPECTED_FOLDS_HASH}")
        fz = write_freeze(gate, doc["folds_hash"], out_root)
    print(f"[ABL] gel : params {fz['abl_params_hash'][:12]}, code {fz['code_sha256'][:12]}, plis {fz['folds_hash'][:12]}")
    return fz


def phase_a1(out_root=None, folds=FOLDS, arms=None, optional=False, smoke=False, max_epochs=None, verbose=True):
    from ablation_arch.train import load_checks, train_arm
    res = {}
    with _Phase("A1", out_root):
        for k in folds:
            src = _src(k, out_root, smoke)
            for a in _arms(arms, optional):
                c = load_checks(a, k, out_root)
                if c is not None and c.get("status") in ("done", "nan") and (c["status"] == "nan" or "modes" in c):
                    print(f"[REPRISE] {a}/pli {k} déjà fait ({c['status']})")
                    res[(a, k)] = c
                    continue
                print(f"[ABL] A1 : bras {a}, pli {k}")
                res[(a, k)] = train_arm(src, a, out_root, max_epochs=max_epochs, verbose=verbose)
    return res


def phase_a2(out_root=None, folds=FOLDS, arms=None, optional=False, smoke=False, n_per_class=None, verbose=True):
    from ablation_arch.metrics import arm_stats, load_real, real_stats, save_real, stats_path
    from ablation_arch.train import load_checks
    lp = None
    if smoke:
        lp = lambda a, b: ((a - b) ** 2).mean(dim=(1, 2, 3))  # noqa: E731
    with _Phase("A2", out_root):
        for k in folds:
            src = _src(k, out_root, smoke)
            real = real_stats(src)
            if load_real(k, out_root) is None:
                save_real(real, k, out_root)
            for a in _arms(arms, optional):
                c = load_checks(a, k, out_root)
                if c is None or c.get("status") != "done":
                    print(f"[ABL] A2 : {a}/pli {k} non mesurable (entraînement absent ou {None if c is None else c['status']})")
                    continue
                if stats_path(k, a, out_root).exists():
                    print(f"[REPRISE] mesures {a}/pli {k} déjà faites")
                    continue
                arm_stats(src, a, real, out_root, lpips_distance=lp, n_per_class=n_per_class, verbose=verbose)


def phase_a3(out_root=None, smoke=False, B=None):
    from ablation_arch.report import write_report
    from ablation_arch.stats import run_stats
    with _Phase("A3", out_root):
        st = run_stats(out_root=out_root, B=B)
        rep = write_report(out_root, smoke=smoke)
    for a, d in st["decisions"].items():
        print(f"[ABL] {a} : {d['metric']} Full − bras = {d['diff_mean']} IC95 {d['ci95']} → {d['decision']}")
    return rep


def smoke(out_root, arms=("full", "nofilm", "nonn"), max_epochs=2, n_per_class=40, B=200):
    """Essai de fumée : données factices (30 locuteurs), 5 plis, bras réduits, époques tronquées, CPU."""
    from downstream_v3_cv.data import FakeCVSource
    from downstream_v3_cv.folds import make_folds
    from ablation_arch.config import sha256_json
    o = out(out_root)
    rec = FakeCVSource.recordings(15)
    folds = {str(k): v for k, v in make_folds(rec).items()}
    body = {"params": {}, "val": {}, "pre_hash": "synthetic", "folds": folds, "class_counts_test": {},
            "class_counts_val": {}}
    write_json({**body, "folds_hash": sha256_json(body)}, o / "folds.json")
    gate = {"preprocess_full_hash": "synthetic", "frozen_hash": "smoke", "amendments": {}, "cbvae_core_sha256": "smoke"}
    write_freeze(gate, sha256_json(body), o, smoke=True)
    t0 = time.time()
    phase_a1(o, FOLDS, list(arms), smoke=True, max_epochs=max_epochs, verbose=False)
    t1 = time.time()
    phase_a2(o, FOLDS, list(arms), smoke=True, n_per_class=n_per_class, verbose=False)
    t2 = time.time()
    rep = phase_a3(o, smoke=True, B=B)
    print(f"[ABL] fumée : A1 {t1 - t0:.0f} s, A2 {t2 - t1:.0f} s, A3 {time.time() - t2:.0f} s ; rapport {rep}")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["a0", "a1", "a2", "a3", "smoke"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--folds", type=int, nargs="*", default=FOLDS)
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--optional", action="store_true")
    a = ap.parse_args(argv)
    if a.phase == "a0":
        phase_a0(a.out)
    elif a.phase == "a1":
        phase_a1(a.out, a.folds, a.arms, a.optional)
    elif a.phase == "a2":
        phase_a2(a.out, a.folds, a.arms, a.optional)
    elif a.phase == "a3":
        phase_a3(a.out)
    else:
        smoke(a.out or (out() / "_smoke"))


if __name__ == "__main__":
    main()
