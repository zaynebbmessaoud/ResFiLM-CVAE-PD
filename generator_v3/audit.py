"""
G6. Audit de mémorisation et de diversité (§2.6), sur la VALIDATION uniquement (jamais le test).

[GEN-7] ancien v2 : aucun contrôle de copie des fenêtres d'entraînement. v3 :
  - espace : pixels après avg_pool2d(4) (32 × 32 = 1 024), distance L2, même classe ;
  - d_gen : distance minimale de chaque échantillon généré (N = 500 par classe et par mode) aux fenêtres
    d'entraînement du VAE ; d_val : idem pour les fenêtres de validation (locuteurs inconnus du VAE) ;
  - r = médiane(d_gen) / médiane(d_val) ;
  - near_copy_rate = P(d_gen < q5), q5 = 5ᵉ percentile de d_val (toutes classes, chaque d_val étant calculé dans
    sa classe). Vaut ≈ 0,05 pour des échantillons aussi nouveaux que des réels de locuteurs inconnus.
    IC95 bootstrap (B = 2000, graine 0) : rééchantillonnage des LOCUTEURS de validation (pour q5) et des
    échantillons générés (dans chaque classe) ;
  - diversité : distance moyenne par paires parmi 500 générés ÷ celle de 500 fenêtres d'entraînement de la même
    classe (moyenne des deux classes ; rapportée, non bloquante).
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from generator_v3.config import DEFAULTS, MODES, write_json


def pool_features(X, k: int = 4) -> np.ndarray:
    x = torch.as_tensor(np.asarray(X, np.float32)).view(-1, 1, 128, 128)
    return F.avg_pool2d(x, k).flatten(1).numpy().astype(np.float64)


def min_dist(A: np.ndarray, B: np.ndarray, chunk: int = 512) -> np.ndarray:
    Bt = torch.as_tensor(B)
    out = [torch.cdist(torch.as_tensor(A[i:i + chunk]), Bt).min(dim=1).values for i in range(0, len(A), chunk)]
    return torch.cat(out).numpy()


def mean_pairwise(A: np.ndarray) -> float:
    d = torch.cdist(torch.as_tensor(A), torch.as_tensor(A)).numpy()
    n = len(A)
    return float(d.sum() / (n * (n - 1)))


def near_copy_stats(d_gen_by_cls: dict, d_val: np.ndarray, val_speakers: np.ndarray, q: float, B: int,
                    seed: int) -> dict:
    """Taux de quasi-copies et IC95 bootstrap (locuteurs de validation × échantillons générés par classe)."""
    q5 = float(np.percentile(d_val, q))
    d_gen = np.concatenate(list(d_gen_by_cls.values()))
    rate = float(np.mean(d_gen < q5))
    rng = np.random.default_rng(seed)
    spk = np.unique(val_speakers)
    by_spk = {s: d_val[val_speakers == s] for s in spk}
    boot = np.empty(B)
    for b in range(B):
        dv = np.concatenate([by_spk[s] for s in rng.choice(spk, size=len(spk), replace=True)])
        q5b = np.percentile(dv, q)
        dg = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in d_gen_by_cls.values()])
        boot[b] = np.mean(dg < q5b)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"q5": q5, "near_copy_rate": rate, "near_copy_ci95": [float(lo), float(hi)],
            "median_d_gen": float(np.median(d_gen)), "median_d_val": float(np.median(d_val)),
            "r": float(np.median(d_gen) / np.median(d_val))}


def memorization_audit(gen_by_cls: dict, X_train, y_train, X_val, y_val, val_speakers,
                       p: dict = DEFAULTS["audit"], seed_div: int = 0) -> dict:
    """gen_by_cls : {classe: (N, 16384)} pour UN mode de génération."""
    k = p["pool"]
    ft, fv = pool_features(X_train, k), pool_features(X_val, k)
    y_train, y_val, val_speakers = np.asarray(y_train), np.asarray(y_val), np.asarray(val_speakers)
    d_val = np.empty(len(fv))
    d_gen, div = {}, {}
    rng = np.random.default_rng(seed_div)
    for c, G in gen_by_cls.items():
        ref = ft[y_train == c]
        m = y_val == c
        d_val[m] = min_dist(fv[m], ref)
        fg = pool_features(G, k)
        d_gen[c] = min_dist(fg, ref)
        nd = p["n_diversity"]
        sub_g = fg[:nd]
        sub_t = ref[rng.choice(len(ref), size=min(nd, len(ref)), replace=False)]
        div[int(c)] = mean_pairwise(sub_g) / mean_pairwise(sub_t)
    out = near_copy_stats(d_gen, d_val, val_speakers, p["near_copy_quantile"], p["bootstrap_B"],
                          p["bootstrap_seed"])
    out["diversity_ratio"] = float(np.mean(list(div.values())))
    out["diversity_ratio_by_class"] = div
    out["n_gen_per_class"] = {int(c): int(len(G)) for c, G in gen_by_cls.items()}
    out["n_val"] = int(len(fv))
    out["n_train"] = int(len(ft))
    return out


def gen_seed(run_seed: int, mode: str, cls: int) -> int:
    """Graine de génération de l'audit (fixée d'avance, indépendante des résultats)."""
    return 10_000 * int(run_seed) + 100 * MODES.index(mode) + int(cls)


def audit_run(run_dir, data: dict = None, modes=MODES, device=None, verbose: bool = True) -> dict:
    """Audit d'un entraînement d'ablation : écrit `audit_<run>.json` dans le dossier du run."""
    import json
    from generator_v3.api import generate, load
    from generator_v3.data import load_vae_data
    from generator_v3.train import DEVICE
    run_dir = Path(run_dir)
    summ = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    out_path = run_dir / f"audit_{run_dir.name}.json"
    if out_path.exists():
        a = json.loads(out_path.read_text(encoding="utf-8"))
        if a.get("config_hash") == summ["config_hash"]:
            if verbose:
                print(f"[REPRISE] audit de {run_dir.name} déjà fait")
            return a
    res = {"run": run_dir.name, "config_hash": summ["config_hash"], "status": summ["status"], "modes": {}}
    if summ["status"] == "done":
        model = load(run_dir / "best.pt", device or DEVICE, expected_pre_hash=summ["preprocess_full_hash"])
        cfg = model.run_config
        data = data or load_vae_data(cfg["split_seed"], cfg["purpose"], expected_pre_hash=cfg["preprocess_full_hash"])
        N = DEFAULTS["audit"]["n_per_class"]
        for mode in modes:
            gens = {c: generate(model, c, N, mode, gen_seed(cfg["seed"], mode, c)) for c in (0, 1)}
            finite = all(np.isfinite(g).all() for g in gens.values())
            r = memorization_audit(gens, data["X_train"], data["y_train"], data["X_val"], data["y_val"],
                                   data["meta_val"]["speaker_id"].to_numpy())
            r["finite"] = bool(finite)
            res["modes"][mode] = r
            if verbose:
                print(f"[audit {run_dir.name}] {mode}: near_copy {r['near_copy_rate']:.3f} "
                      f"[{r['near_copy_ci95'][0]:.3f} ; {r['near_copy_ci95'][1]:.3f}], r {r['r']:.3f}, "
                      f"diversité {r['diversity_ratio']:.3f}")
    write_json(res, out_path)
    return res


# ============================================================================================================
# [GEN-A1] Amendement A1 (POSTÉRIEUR au résultat de l'étape A) : références nulles floues. Les fonctions
# ci-dessus (mesure d'origine) restent inchangées ; celles-ci les réutilisent (même espace avg_pool2d(4),
# même distance L2, mêmes fenêtres d'entraînement de référence, même organisation par classe).
# ============================================================================================================
A1_PARAMS = {
    "max_near_copy": 0.15,       # seuil conservé de la règle d'origine
    "min_sharp_ratio": 0.85,     # parité de netteté (vient de la simulation jouet, pas des données)
    "min_null_per_class": 30,    # N1 écartée en dessous
    "quantile": 5.0,
    "bootstrap_B": 2000,
    "seed": 4243,                # bootstrap et génération de N2 (classe c : graine 4243 + c)
    "n_interp_null": 500,
    "cross_check_max": 0.30,
}


def sharpness(X) -> float:
    """[GEN-A1] Netteté : moyenne, sur les images 128 × 128, de la valeur absolue des différences premières
    selon les deux axes (moyenne des deux axes)."""
    x = np.asarray(X, np.float64).reshape(-1, 128, 128)
    return float(0.5 * (np.abs(np.diff(x, axis=1)).mean() + np.abs(np.diff(x, axis=2)).mean()))


def null_rec_val(model, X_val, y_val) -> np.ndarray:
    """[GEN-A1] N1 `rec_val` : x̂ = decode(μ(x), y) pour chaque fenêtre de validation (mode évaluation, poids
    bayésiens = μ). Même ordre que X_val."""
    from generator_v3.api import decode, encode
    y_val = np.asarray(y_val)
    return decode(model, encode(model, X_val, y_val), y_val)


def null_interp_val(model, X_val, y_val, N: int = A1_PARAMS["n_interp_null"],
                    seed: int = A1_PARAMS["seed"]) -> dict:
    """[GEN-A1] N2 `interp_val` : procédure `interp` à l'identique (λ ~ U(0,25 ; 0,75), bruit 0,15, N par
    classe), ancres μ_a et μ_b tirées parmi les fenêtres de VALIDATION de la même classe."""
    from generator_v3.api import encode, generate
    y_val = np.asarray(y_val)
    mu_val = encode(model, X_val, y_val)
    return {c: generate(model, c, N, "interp", seed + int(c), ref_mu=mu_val, ref_y=y_val) for c in (0, 1)}


def cluster_resample(groups, rng) -> np.ndarray:
    """[GEN-A1] Bootstrap par cluster : tire les groupes (locuteurs) avec remise ; toutes les fenêtres d'un
    locuteur entrent ou sortent ensemble. Renvoie les indices des fenêtres."""
    groups = np.asarray(groups)
    u = np.unique(groups)
    return np.concatenate([np.flatnonzero(groups == g) for g in rng.choice(u, size=len(u), replace=True)])


def _cat(by_cls: dict) -> np.ndarray:
    return np.concatenate([np.asarray(by_cls[c]) for c in sorted(by_cls)])


def _null_distances(nulls: dict, refs: dict, k: int, p: dict) -> dict:
    """d_null (distance minimale aux fenêtres d'entraînement de la même classe) pour chaque référence ; une
    référence avec moins de `min_null_per_class` éléments dans une classe est écartée."""
    out = {}
    for name, null in nulls.items():
        if null is None:
            continue
        sizes = {int(c): int(len(null["X"][c])) for c in refs}
        if min(sizes.values()) < p["min_null_per_class"]:
            out[name] = {"dropped": True, "sizes": sizes,
                         "reason": f"moins de {p['min_null_per_class']} éléments dans une classe"}
            continue
        d = {c: min_dist(pool_features(null["X"][c], k), refs[c]) for c in refs}
        spk = null.get("speakers")
        out[name] = {"dropped": False, "sizes": sizes, "d": _cat(d), "d_by_cls": d,
                     "speakers": None if spk is None else _cat(spk),
                     "sharpness": sharpness(_cat(null["X"]))}
    return out


def near_copy_vs_null(gen_by_cls: dict, nulls: dict, X_train, y_train, p: dict = A1_PARAMS,
                      pool: int = DEFAULTS["audit"]["pool"]) -> dict:
    """[GEN-A1] Critère amendé pour UN mode. `nulls` : {"N1": {"X": {c: (n, 16384)}, "speakers": {c: (n,)}},
    "N2": {"X": {c: ...}, "speakers": None}} (None ou absent : référence absente).
      q5_k = 5ᵉ percentile de d_null_k (toutes classes, chaque distance dans sa classe) ;
      nc*_k = P(d_gen < q5_k) ; sharp_ratio_k = netteté(gen) / netteté(null_k), référence valide si ≥ 0,85 ;
      nc* = max sur les références valides ; statuts ok / rejeté / non_apparié / non_informatif (+ fragile).
    IC95 : B rééchantillonnages ; N1 par cluster de locuteurs de validation ; générés et N2 par échantillon
    (dans chaque classe). La validité (netteté) est celle de l'estimation ponctuelle."""
    ft, y_train = pool_features(X_train, pool), np.asarray(y_train)
    refs = {c: ft[y_train == c] for c in sorted(gen_by_cls)}
    d_gen = {c: min_dist(pool_features(gen_by_cls[c], pool), refs[c]) for c in refs}
    dg_all = _cat(d_gen)
    sharp_gen = sharpness(_cat(gen_by_cls))
    nd = _null_distances(nulls, refs, pool, p)
    res = {"n_gen_per_class": {int(c): int(len(v)) for c, v in d_gen.items()}, "sharpness_gen": sharp_gen,
           "median_d_gen": float(np.median(dg_all)), "refs": {}}
    usable = [n for n, v in nd.items() if not v["dropped"]]
    for n, v in nd.items():
        if v["dropped"]:
            res["refs"][n] = {k: v[k] for k in ("dropped", "sizes", "reason")}
            continue
        q5 = float(np.percentile(v["d"], p["quantile"]))
        ratio = sharp_gen / v["sharpness"]
        res["refs"][n] = {"dropped": False, "sizes": v["sizes"], "q5": q5,
                          "nc": float(np.mean(dg_all < q5)), "median_d_null": float(np.median(v["d"])),
                          "sharpness_null": v["sharpness"], "sharp_ratio": float(ratio),
                          "valid": bool(ratio >= p["min_sharp_ratio"])}
    valid = [n for n in usable if res["refs"][n]["valid"]]
    rng = np.random.default_rng(p["seed"])
    boot = {n: np.empty(p["bootstrap_B"]) for n in usable}
    for b in range(p["bootstrap_B"]):
        dg = np.concatenate([d_gen[c][rng.integers(0, len(d_gen[c]), len(d_gen[c]))] for c in refs])
        for n in usable:
            v = nd[n]
            if v["speakers"] is not None:
                dn = v["d"][cluster_resample(v["speakers"], rng)]
            else:
                dn = np.concatenate([v["d_by_cls"][c][rng.integers(0, len(v["d_by_cls"][c]), len(v["d_by_cls"][c]))]
                                     for c in refs])
            boot[n][b] = np.mean(dg < np.percentile(dn, p["quantile"]))
    for n in usable:
        res["refs"][n]["nc_ci95"] = [float(x) for x in np.percentile(boot[n], [2.5, 97.5])]
        res["refs"][n]["bootstrap"] = ("cluster de locuteurs de validation" if nd[n]["speakers"] is not None
                                       else "échantillons (ancres non rattachées à un locuteur)")
    if not usable:
        res.update(status="non_informatif", nc_star=None, nc_star_ci95=None, fragile=False, valid_refs=[])
        return res
    if not valid:
        res.update(status="non_apparié", nc_star=None, nc_star_ci95=None, fragile=False, valid_refs=[])
        return res
    nc_star = max(res["refs"][n]["nc"] for n in valid)
    star_boot = np.max(np.stack([boot[n] for n in valid]), axis=0)
    ci = [float(x) for x in np.percentile(star_boot, [2.5, 97.5])]
    ok = nc_star <= p["max_near_copy"]
    res.update(status="ok" if ok else "rejeté", nc_star=float(nc_star), nc_star_ci95=ci,
               fragile=bool(ok and ci[1] > p["max_near_copy"]), valid_refs=valid)
    return res


def null_cross_check(nulls: dict, X_train, y_train, p: dict = A1_PARAMS,
                     pool: int = DEFAULTS["audit"]["pool"]) -> dict:
    """[GEN-A1] Vérification croisée (informative) : P(d_N2 < q5_1) et P(d_N1 < q5_2) ; incohérence signalée
    si l'une dépasse 0,30."""
    ft, y_train = pool_features(X_train, pool), np.asarray(y_train)
    refs = {c: ft[y_train == c] for c in (0, 1)}
    nd = _null_distances(nulls, refs, pool, p)
    if any(n not in nd or nd[n]["dropped"] for n in ("N1", "N2")):
        return {"available": False}
    q = {n: float(np.percentile(nd[n]["d"], p["quantile"])) for n in ("N1", "N2")}
    a = float(np.mean(nd["N2"]["d"] < q["N1"]))
    b = float(np.mean(nd["N1"]["d"] < q["N2"]))
    return {"available": True, "P(d_N2 < q5_1)": a, "P(d_N1 < q5_2)": b,
            "coherent": bool(max(a, b) <= p["cross_check_max"])}
