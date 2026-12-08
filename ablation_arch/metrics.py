"""
Phase A2 : mesures d'un bras sur un pli, sur la validation du pli uniquement (aucun locuteur de test).

On enregistre des statistiques PAR UNITÉ (fenêtre de validation, échantillon généré, paire d'échange de label),
pour que le bootstrap (stats.py) rééchantillonne exactement les mêmes unités pour tous les bras : les z de
génération et d'échange sont communs aux bras (graines fixées par pli et classe).
"""
import numpy as np

from ablation_arch.config import ABL_PARAMS, AblError, out, write_json

H = W = 128


# ------------------------------------------------------------------------------------------------ fonctions pures
def per_image_sharpness(X) -> np.ndarray:
    """Même définition que `generator_v3.audit.sharpness`, par image."""
    x = np.asarray(X, np.float64).reshape(-1, H, W)
    return 0.5 * (np.abs(np.diff(x, axis=1)).mean(axis=(1, 2)) + np.abs(np.diff(x, axis=2)).mean(axis=(1, 2)))


def checkerboard_parts(X, indices=None):
    """(numérateur, dénominateur) par image : énergie spectrale 2D aux lignes et colonnes de fréquence ±k/128
    (k dans `indices`), et énergie totale hors composante continue (image centrée)."""
    idx = ABL_PARAMS["metrics"]["cb_indices"] if indices is None else indices
    x = np.asarray(X, np.float64).reshape(-1, H, W)
    x = x - x.mean(axis=(1, 2), keepdims=True)
    P = np.abs(np.fft.fft2(x)) ** 2
    ks = sorted({k % H for k in idx} | {(-k) % H for k in idx})
    mask = np.zeros((H, W), bool)
    mask[ks, :] = True
    mask[:, ks] = True
    mask[0, 0] = False
    den = P.sum(axis=(1, 2)) - P[:, 0, 0]
    return (P * mask).sum(axis=(1, 2)), den


def band_profiles(X) -> np.ndarray:
    """Profil de bandes moyenné dans le temps, (N, 128) (même axe que `downstream_v3.analysis.class_signal`)."""
    return np.asarray(X, np.float64).reshape(-1, H, W).mean(axis=2)


def band_stats(X) -> np.ndarray:
    x = np.asarray(X, np.float64).reshape(-1, H, W)
    return np.concatenate([x.mean(axis=2), x.std(axis=2)], axis=1)


def auc_mw(scores, labels) -> float:
    """AUC par Mann-Whitney (ex aequo comptés 1/2) ; NaN si une seule classe."""
    s, y = np.asarray(scores, float), np.asarray(labels)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def corr_ratio(ds, dr):
    ds, dr = np.asarray(ds, float), np.asarray(dr, float)
    if np.std(ds) == 0 or np.std(dr) == 0:
        return float("nan"), float(np.linalg.norm(ds) / np.linalg.norm(dr))
    return float(np.corrcoef(ds, dr)[0, 1]), float(np.linalg.norm(ds) / np.linalg.norm(dr))


# ------------------------------------------------------------------------------------------------ métriques d'un ensemble d'unités
def metrics_from(st: dict, real: dict, wi=None, g=None, sw=None, lp=None, grp=None) -> dict:
    """Métriques à partir des statistiques par unité. `wi` : indices de fenêtres de validation (avec
    multiplicité) ; `grp` : numéro de tirage de locuteur de chaque élément de `wi` (bootstrap par cluster) ;
    `g` : {classe: indices d'échantillons générés} ; `sw` : indices des paires d'échange ; `lp` : {classe :
    indices du sous-ensemble LPIPS}. None = toutes les unités (estimation ponctuelle)."""
    nv = len(real["val_y"])
    wi = np.arange(nv) if wi is None else np.asarray(wi)
    g = g or {c: np.arange(len(st["gen_sharp"][c])) for c in (0, 1)}
    sw = np.arange(len(st["swap_diff"])) if sw is None else sw
    lp = lp or {c: np.arange(len(st["lpips"][c])) for c in (0, 1)}
    out = {}
    if st.get("val_nelbo") is not None:
        out["val_nelbo"] = float(np.mean(st["val_nelbo"][wi]))
        out["val_mse"] = float(np.mean(st["val_mse"][wi]))
        out["val_ssim"] = float(np.mean(st["val_ssim"][wi]))
    gs = np.concatenate([st["gen_sharp"][c][g[c]] for c in (0, 1)])
    out["sharp_ratio"] = float(gs.mean() / np.mean(real["val_sharp"][wi]))
    num = sum(st["gen_cb_num"][c][g[c]].sum() for c in (0, 1))
    den = sum(st["gen_cb_den"][c][g[c]].sum() for c in (0, 1))
    out["cb_ratio"] = float((num / den) / (real["val_cb_num"][wi].sum() / real["val_cb_den"][wi].sum()))
    ds = st["gen_prof"][1][g[1]].mean(axis=0) - st["gen_prof"][0][g[0]].mean(axis=0)
    out["contrast_r"], out["contrast_rho"] = corr_ratio(ds, real["delta_real"])
    out["swap_r"], out["swap_rho"] = corr_ratio(st["swap_diff"][sw].mean(axis=0), real["delta_real"])
    prob, yv = st["tstr_prob"][wi], real["val_y"][wi]
    # niveau locuteur : moyenne des fenêtres de chaque tirage de locuteur (un locuteur tiré k fois compte k fois)
    if grp is None:
        _, grp = np.unique(real["val_spk"][wi], return_inverse=True)
    sp = np.bincount(grp, weights=prob) / np.bincount(grp)
    sy = np.bincount(grp, weights=yv) / np.bincount(grp)
    out["tstr_auc"] = auc_mw(sp, np.round(sy).astype(int))
    lv = np.concatenate([st["lpips"][c][lp[c]] for c in (0, 1)])
    out["lpips_cross"] = float(np.mean(lv)) if len(lv) and np.isfinite(lv).all() else float("nan")
    return out


# ------------------------------------------------------------------------------------------------ calcul pour un run
def real_stats(src) -> dict:
    """Statistiques des fenêtres réelles d'un pli (communes à tous les bras) : validation et Δ_réel
    (fenêtres d'entraînement du pli)."""
    from downstream_v3.analysis import class_signal
    d = src.vae_data()
    Xv, yv = d["X_val"], d["y_val"]
    num, den = checkerboard_parts(Xv)
    spk = d["meta_val"].speaker_id.to_numpy().astype(str)
    return {"val_y": np.asarray(yv, int), "val_spk": spk, "val_sharp": per_image_sharpness(Xv),
            "val_cb_num": num, "val_cb_den": den, "delta_real": class_signal(d["X_train"], d["y_train"]),
            "n_train_windows": int(len(d["X_train"])), "data": d}


def arm_stats(src, arm: str, real: dict, out_root=None, lpips_distance=None, n_per_class=None, verbose=True) -> dict:
    """Statistiques par unité d'un bras sur un pli ; écrit `metrics/fold{k}/{arm}.npz` et `.json`."""
    import math
    import torch
    from ablation_arch.train import load_arm
    from generator_v3.api import decode, encode, generate
    from generator_v3.losses import kl_per_sample
    from generator_v3.train import ssim_np
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    mp = ABL_PARAMS["metrics"]
    N = int(n_per_class or mp["n_per_class"])
    d = real["data"]
    m = load_arm(arm, src.fold, out_root, src.pre_hash)
    c_obs = m.run_config["params"]["loss"]["sigma_c"]
    # reconstruction de la validation (par μ, mode évaluation)
    Xv, yv = d["X_val"], d["y_val"]
    mu = encode(m, Xv, yv)
    with torch.no_grad():
        lv = m.encoder(torch.as_tensor(Xv, dtype=torch.float32, device=next(m.parameters()).device),
                       torch.as_tensor(yv, dtype=torch.long, device=next(m.parameters()).device))[1].cpu()
    rec = decode(m, mu, yv)
    Dd = Xv.shape[1]
    sse = ((rec - Xv) ** 2).sum(axis=1)
    kl = kl_per_sample(torch.as_tensor(mu), lv).numpy()
    st = {"val_nelbo": (Dd * math.log(c_obs) + sse / (2 * c_obs ** 2) + kl) / Dd, "val_mse": sse / Dd,
          "val_ssim": np.array([ssim_np(a.reshape(H, W), b.reshape(H, W)) for a, b in zip(Xv, rec)])}
    # génération prior, z communs aux bras
    gens = {c: generate(m, c, N, "prior", mp["gen_seed_base"] + 10 * src.fold + c) for c in (0, 1)}
    if not all(np.isfinite(gx).all() for gx in gens.values()):
        raise AblError(f"[ABL] {arm}/pli {src.fold} : échantillons non finis")
    st["gen_sharp"] = {c: per_image_sharpness(gens[c]) for c in (0, 1)}
    parts = {c: checkerboard_parts(gens[c]) for c in (0, 1)}
    st["gen_cb_num"] = {c: parts[c][0] for c in (0, 1)}
    st["gen_cb_den"] = {c: parts[c][1] for c in (0, 1)}
    st["gen_prof"] = {c: band_profiles(gens[c]) for c in (0, 1)}
    st["examples"] = {c: gens[c][:4].astype(np.float32) for c in (0, 1)}   # figure : mêmes z pour tous les bras
    # échange de label : même z, c = 1 puis c = 0
    rng = np.random.default_rng(mp["swap_seed_base"] + src.fold)
    z = rng.standard_normal((int(mp["swap_n"] if n_per_class is None else N), mu.shape[1])).astype(np.float32)
    x1, x0 = decode(m, z, np.ones(len(z), int)), decode(m, z, np.zeros(len(z), int))
    st["swap_diff"] = band_profiles(x1) - band_profiles(x0)
    # TSTR sur la validation (entraînement sur les échantillons générés seulement)
    Xg = np.concatenate([gens[0], gens[1]])
    yg = np.concatenate([np.zeros(N, int), np.ones(N, int)])
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    clf.fit(band_stats(Xg), yg)
    st["tstr_prob"] = clf.predict_proba(band_stats(Xv))[:, 1]
    # LPIPS croisé (sous-ensemble) contre les fenêtres de validation de la classe
    nl = min(int(mp["lpips_n_per_class"]), N)
    try:
        import cbvae_core as cc
        lpc = cc.LpipsCross({c: Xv[yv == c] for c in (0, 1)}, distance_fn=lpips_distance)
        st["lpips"] = {c: lpc(torch.as_tensor(gens[c][:nl]).view(-1, 1, H, W), c).astype(np.float64) for c in (0, 1)}
    except ImportError:
        st["lpips"] = {c: np.full(nl, np.nan) for c in (0, 1)}
    save_stats(st, src.fold, arm, out_root)
    point = metrics_from(st, real)
    write_json({"arm": arm, "fold": src.fold, "n_per_class": N, "point": point}, stats_path(src.fold, arm, out_root).with_suffix(".json"))
    if verbose:
        print(f"[ABL] mesures {arm}/pli {src.fold} : " + ", ".join(f"{k} {v:.4f}" for k, v in point.items()))
    return st


def stats_path(fold, arm, out_root=None):
    return out(out_root) / "metrics" / f"fold{fold}" / f"{arm}.npz"


def save_stats(st: dict, fold, arm, out_root=None) -> None:
    flat = {}
    for k, v in st.items():
        if isinstance(v, dict):
            for c, a in v.items():
                flat[f"{k}__{c}"] = np.asarray(a)
        else:
            flat[k] = np.asarray(v)
    p = stats_path(fold, arm, out_root)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **flat)


def load_stats(fold, arm, out_root=None):
    p = stats_path(fold, arm, out_root)
    if not p.exists():
        return None
    z = np.load(p)
    st = {}
    for k in z.files:
        if "__" in k:
            base, c = k.split("__")
            st.setdefault(base, {})[int(c)] = z[k]
        else:
            st[k] = z[k]
    return st


def save_real(real: dict, fold, out_root=None) -> None:
    p = out(out_root) / "metrics" / f"fold{fold}" / "_real.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **{k: np.asarray(v) for k, v in real.items() if k != "data"})


def load_real(fold, out_root=None):
    p = out(out_root) / "metrics" / f"fold{fold}" / "_real.npz"
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files}
