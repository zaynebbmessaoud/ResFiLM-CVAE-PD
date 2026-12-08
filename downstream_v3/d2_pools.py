"""
[AVAL-4] D2 — Pools et sélection par split, avec le module de sélection v2.1 (`cbvae_core.py`) INCHANGÉ.

Seul un adaptateur d'entrée est écrit ici :
  - `generate_pool_prior` : la boucle de `cbvae_core.generate_pool` tire z par interpolation de deux parents et
    applique le seuil de fond 0,05 du v2 ; le générateur gelé est en mode `prior` sans seuil. L'adaptateur
    tire donc z ~ N(0, I) (graine 5000 + split), décode avec le générateur v70 du split (écrêtage [0, 1], pas de
    seuil), et calcule CHAQUE terme du pool avec les fonctions v2.1 inchangées (auto-reconstruction,
    compute_psnr_np, compute_ssim_np, compute_ssim_multiscale_mean_np, sélecteur, évaluateur, LpipsCross,
    LatentReferenceBank.components) et les mêmes rejets de candidats dégénérés. `parent_a`, `parent_b` = −1 et
    `lam` = NaN (champs nuls) ;
  - `selh_rules` : règles SEL-H par split, sans le test : SSIM_ms retiré si max |ρ(SSIM, SSIM_ms)| > 0,9 ;
    Conf retiré des deux critères si SELECTOR_VALID = False ; ε = 5ᵉ percentile de la distance cosinus au plus
    proche voisin dans le pool, par classe. Le dictionnaire produit a la forme de `cbvae_core.selection_rules`
    et est passé à `cbvae_core.build_variants` (non modifiée).
Sélecteur et évaluateur : `train_selector`, `selector_validity`, `train_evaluator` inchangés, sur les fenêtres des
70 locuteurs d'entraînement ; leur précision sur les 10 locuteurs de validation est rapportée.
"""
from pathlib import Path

import numpy as np

from downstream_v3.config import OUT_ROOT, PARAMS, read_json, write_json

SMOKE_CC = {"AUX_EPOCHS": 1, "EVAL_EPOCHS": 1, "SELECTOR_CV_FOLDS": 3, "BOOTSTRAP_N": 50}


def pool_dir(split: int, out_root=None) -> Path:
    return Path(out_root or OUT_ROOT) / "pools" / f"split{split}"


def generate_pool_prior(cc, model, selector, evaluator, bank, lpips_cross, seed: int, n_target: int,
                        guard=None, spk=None, verbose=True) -> dict:
    """Adaptateur d'entrée de `cbvae_core.generate_pool` pour le mode prior (voir l'en-tête)."""
    import torch
    if guard is not None and spk is not None:
        guard.check(spk, "generate_pool_prior")
    cc.set_seed(seed)
    model.eval(); selector.eval(); evaluator.eval()
    rng = np.random.default_rng(seed)
    dev = next(model.parameters()).device
    dim = model.run_config["params"]["model"]["latent_dim"]
    B = cc.CFG.CANDIDATE_BATCH_SIZE
    pools = {}
    for cls in (0, 1):
        acc = {k: [] for k in ("x", "z", "feature_sel") + cc.POOL_TERMS}
        n_rej_std = n_rej_mse = n_generated = rounds = 0
        while len(acc["x"]) < n_target and rounds < cc.CFG.MAX_SAMPLING_ROUNDS:
            rounds += 1
            z_np = rng.standard_normal(size=(B, dim)).astype(np.float32)
            with torch.no_grad():
                z_t = torch.from_numpy(z_np).to(dev)
                y_t = torch.full((B,), int(cls), dtype=torch.long, device=dev)
                xf = model.decoder(z_t, y_t).clamp(0.0, 1.0)                      # pas de seuil (post_threshold = None)
                x_img = xf.view(-1, 1, 128, 128)
                x_rec = model.decoder(model.encoder(xf, y_t)[0], y_t).clamp(0.0, 1.0).view(-1, 128, 128)
            xs, xr = x_img[:, 0].cpu().numpy(), x_rec.cpu().numpy()
            keep = []
            for i in range(len(xs)):
                if len(acc["x"]) + len(keep) >= n_target:
                    break
                n_generated += 1
                if float(np.std(xs[i])) < cc.CFG.DEGENERATE_STD:
                    n_rej_std += 1; continue
                if float(np.mean((xs[i] - xr[i]) ** 2)) < cc.CFG.DEGENERATE_MSE:
                    n_rej_mse += 1; continue
                keep.append(i)
            if not keep:
                continue
            k = np.asarray(keep)
            with torch.no_grad():
                xk = x_img[k].to(cc.CFG.DEVICE)
                conf_sel = torch.softmax(selector(xk), dim=1)[:, cls].cpu().numpy()
                conf_eval = torch.softmax(evaluator(xk), dim=1)[:, cls].cpu().numpy()
                feat = selector.f(xk).flatten(1).cpu().numpy()
            lp = lpips_cross(xk, cls) if lpips_cross is not None else np.full(len(k), np.nan, np.float32)
            maha_s, nn_s, nn_d = bank.components(z_np[k], cls)
            for j, i in enumerate(k):
                acc["x"].append(xs[i]); acc["z"].append(z_np[i])
                acc["psnr"].append(cc.compute_psnr_np(xs[i], xr[i])); acc["ssim"].append(cc.compute_ssim_np(xs[i], xr[i]))
                acc["ssim_ms"].append(cc.compute_ssim_multiscale_mean_np(xs[i], xr[i]))
                acc["conf_sel"].append(float(conf_sel[j])); acc["conf_eval"].append(float(conf_eval[j]))
                acc["lpips_cross"].append(float(lp[j])); acc["maha_score"].append(float(maha_s[j]))
                acc["nn_score"].append(float(nn_s[j])); acc["nn_dist"].append(float(nn_d[j]))
                acc["feature_sel"].append(feat[j])
        n = len(acc["x"])
        pool = {"x": np.asarray(acc["x"], np.float32).reshape(n, -1), "z": np.asarray(acc["z"], np.float32).reshape(n, dim),
                "parent_a": np.full(n, -1, np.int64), "parent_b": np.full(n, -1, np.int64),
                "parent_a_rec": np.full(n, -1, np.int64), "parent_b_rec": np.full(n, -1, np.int64),
                "lam": np.full(n, np.nan, np.float32),
                "feature_sel": np.asarray(acc["feature_sel"], np.float32).reshape(n, -1), "cls": np.full(n, cls, np.int64)}
        for t in cc.POOL_TERMS:
            pool[t] = np.asarray(acc[t], np.float32)
        pool["counters"] = {"n_generated": n_generated, "n_rejected_std": n_rej_std, "n_rejected_mse": n_rej_mse,
                            "n_valid": n, "target": n_target, "rounds": rounds, "shortfall": max(0, n_target - n)}
        if verbose:
            print(f"[POOL prior] classe {cls} : {pool['counters']}")
        pools[cls] = pool
    return pools


def selh_rules(cc, pools: dict, validity: dict) -> dict:
    """Règles SEL-H par split (voir l'en-tête), au format de `cbvae_core.selection_rules`."""
    from scipy.stats import spearmanr
    p = PARAMS["rules_selh"]
    rho = {c: float(spearmanr(pl["ssim"], pl["ssim_ms"], nan_policy="omit")[0]) for c, pl in pools.items()}
    finite = [abs(r) for r in rho.values() if np.isfinite(r)]
    drop_ms = bool(finite and max(finite) > p["ssim_ms_rho_max"])
    conf_off = bool(p["conf_off_if_selector_invalid"] and not validity["SELECTOR_VALID"])
    w_recon = {k: v for k, v in cc.CFG.W_RECON.items() if not (drop_ms and k == "ssim_ms") and not (conf_off and k == "conf")}
    w_util = dict(cc.CFG.W_UTIL)
    eps = {c: float(np.percentile(cc.cosine_nn_distances(pl["z"]), p["eps_percentile"])) for c, pl in pools.items()}
    r = {"source": "SEL-H par split (aval v3)", "role": "confirmation", "drop_ssim_ms": drop_ms, "conf_off": conf_off,
         "conf_scope": ["recon", "util"] if conf_off else [], "w_recon": cc._renorm(w_recon), "w_util": w_util,
         "real_mode": cc.CFG.REAL_MODE, "conf_mode_util": "off" if conf_off else cc.CFG.CONF_MODE, "eps": eps,
         "eps_rule": f"percentile {p['eps_percentile']} du pool, par classe",
         "split_diagnostics": {"selector_valid": bool(validity["SELECTOR_VALID"]), "rho_ssim_ssim_ms": rho}}
    r["active_terms"] = active_terms(r)
    return r


def active_terms(rules: dict) -> dict:
    util = {k: v for k, v in rules["w_util"].items() if not (rules["conf_mode_util"] == "off" and k == "conf")}
    s = sum(util.values())
    util = {k: v / s for k, v in util.items()}
    note = None
    if "conf" not in util:
        note = ("Conf inactif (sélecteur invalide) : `util` ne contient aucun terme de classe ; il n'est pas "
                "« diagnostique » (LPIPS croisé + réalisme latent seulement).")
    return {"recon": rules["w_recon"], "util": util, "note": note}


def run_D2(src, gen_ckpt, out_root=None, smoke: bool = False, lpips_distance=None, verbose=True) -> dict:
    """Pool, sélecteur, évaluateur, règles, variantes d'un split ; reprise : rien n'est refait si `selection.json`
    existe avec le même hash de point de contrôle du générateur."""
    import cbvae_core as cc
    from generator_v3.amend_a1 import file_sha256
    from generator_v3.api import encode, load
    out = pool_dir(src.split, out_root)
    sel_path = out / "selection.json"
    gsha = file_sha256(gen_ckpt)
    if sel_path.exists() and read_json(sel_path).get("generator_ckpt_sha256") == gsha:
        if verbose:
            print(f"[REPRISE] pool du split {src.split} déjà fait")
        return read_json(sel_path)
    out.mkdir(parents=True, exist_ok=True)
    snap = cc.cfg_snapshot()
    if smoke:
        cc.apply_overrides(SMOKE_CC)
    try:
        pp = PARAMS["pool"]
        seed = pp["seed_offset"] + src.split
        d = src.vae_data()
        X, y = d["X_train"], d["y_train"]
        spk = d["meta_train"].speaker_id.to_numpy()
        guard = cc.SplitGuard(src.test_speakers)
        selector = cc.train_selector(X, y, np.zeros(len(y), bool), seed=seed, speaker_ids=spk, guard=guard)
        cc.register_split_model(selector, src.split)
        validity = cc.selector_validity(X, y, spk, seed=seed, guard=guard)
        evaluator = cc.train_evaluator(X, y, np.zeros(len(y), bool), seed=seed, speaker_ids=spk, guard=guard)
        cc.register_split_model(evaluator, src.split)
        val_acc = {"selector": float(np.mean(cc.predict_proba(selector, d["X_val"]).argmax(1) == d["y_val"])),
                   "evaluator": float(np.mean(cc.predict_proba(evaluator, d["X_val"]).argmax(1) == d["y_val"]))}
        model = load(gen_ckpt, expected_pre_hash=src.pre_hash)
        cc.register_split_model(model, src.split)
        mu = encode(model, X, y)
        bank = cc.LatentReferenceBank(mu, y, spk, guard=guard)
        first = d["meta_train"].drop_duplicates("recording_id").index.to_numpy()   # 1 fenêtre / enregistrement
        refs = {c: X[first][y[first] == c] for c in (0, 1)}
        lp = cc.LpipsCross(refs, distance_fn=lpips_distance,
                           speakers_by_class={c: spk[first][y[first] == c] for c in (0, 1)}, guard=guard)
        pools = generate_pool_prior(cc, model, selector, evaluator, bank, lp, seed, pp["n_candidates_per_class"],
                                    guard=guard, spk=spk, verbose=verbose)
        cc.save_pool(pools, out, {"split": src.split, "mode": "prior", "seed": seed})
        rules = selh_rules(cc, pools, validity)
        variants, _ = cc.build_variants(pools, k=pp["n_selected_per_class"], seed=seed, rules=rules)
        exported = {name: cc.export_variant(out, name, pools, variants["main"][name]) for name in pp["variants"]}
        res = {"split": src.split, "generator_ckpt_sha256": gsha, "seed": seed, "validity": validity,
               "val_accuracy": val_acc, "bank": bank.summary(), "lpips_refs": {c: int(len(r)) for c, r in refs.items()},
               "counters": {c: p["counters"] for c, p in pools.items()},
               "pool_hash": {c: cc.pool_hash(p) for c, p in pools.items()}, "rules": rules, "variants": exported,
               "smoke_overrides": SMOKE_CC if smoke else None}
        write_json(res, sel_path)
        return res
    finally:
        cc.cfg_restore(snap)


def load_variant(split: int, name: str, out_root=None):
    with np.load(pool_dir(split, out_root) / f"synthetic_{name}.npz", allow_pickle=False) as f:
        return f["X"].reshape(len(f["X"]), -1), f["y"].astype(np.int64)
