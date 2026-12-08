"""
G4. Entraînement du générateur v3 : journal par époque, unités actives, arrêt précoce réel, points de contrôle
avec reprise (sessions Colab qui expirent).

[GEN-5] ancien v2 : 150 époques fixes, journal limité au total, au smooth-L1 et à la KL ; aucun critère de
validation (le papier annonce un arrêt précoce que le code n'avait pas). v3 : pertes par terme, β, σ_k, KL vraie
(nats) et par dimension, unités actives et MSE / PSNR / SSIM sur la validation ; arrêt précoce sur `val_nelbo`
à partir de l'époque 30, patience 20, maximum 150 époques, meilleur point restauré.

Aucun réseau pré-entraîné n'est importé ici (§0.4).
"""
import copy
import csv
import json
import math
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from generator_v3.config import OUT_ROOT, HashMismatch, check_run_config, run_name, write_json
from generator_v3.losses import beta_schedule, compute_loss, kl_per_dim, kl_per_sample, val_nelbo
from generator_v3.model import CBVAEv3, count_params

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ssim_np(a: np.ndarray, b: np.ndarray) -> float:
    """SSIM avec les réglages du v2 (`compute_ssim_np`) : fenêtre gaussienne 7, data_range 1."""
    from skimage.metrics import structural_similarity
    return float(structural_similarity(a, b, data_range=1.0, gaussian_weights=True, use_sample_covariance=False,
                                       win_size=7))


@torch.no_grad()
def encode_batches(model, X, y, device=DEVICE, batch: int = 64):
    model.eval()
    mus, lvs = [], []
    for i in range(0, len(X), batch):
        xb = torch.as_tensor(X[i:i + batch], dtype=torch.float32, device=device)
        yb = torch.as_tensor(y[i:i + batch], dtype=torch.long, device=device)
        mu, lv = model.encoder(xb, yb)
        mus.append(mu.cpu()), lvs.append(lv.cpu())
    return torch.cat(mus), torch.cat(lvs)


@torch.no_grad()
def decode_batches(model, Z, y, device=DEVICE, batch: int = 64) -> torch.Tensor:
    model.eval()
    out = []
    for i in range(0, len(Z), batch):
        zb = torch.as_tensor(Z[i:i + batch], dtype=torch.float32, device=device)
        yb = torch.as_tensor(y[i:i + batch], dtype=torch.long, device=device)
        out.append(model.decoder(zb, yb).clamp(0.0, 1.0).cpu())
    return torch.cat(out)


@torch.no_grad()
def validate(model, X_val, y_val, p_loss: dict, device=DEVICE) -> dict:
    """Validation par μ (mode évaluation : poids bayésiens = μ, pas de dropout)."""
    mu, lv = encode_batches(model, X_val, y_val, device)
    rec = decode_batches(model, mu, y_val, device)
    x = torch.as_tensor(X_val, dtype=torch.float32)
    kl_s = kl_per_sample(mu, lv)
    mse_i = (rec - x).pow(2).mean(dim=1).numpy()
    psnr_i = np.where(mse_i <= 1e-12, 99.0, 20.0 * np.log10(1.0 / np.sqrt(np.maximum(mse_i, 1e-12))))
    ssim_i = [ssim_np(a.reshape(128, 128).numpy(), b.reshape(128, 128).numpy()) for a, b in zip(x, rec)]
    var_mu = mu.var(dim=0, unbiased=False)
    out = {"val_nelbo": float(val_nelbo(rec, x, kl_s, p_loss["sigma_c"])),
           "val_mse": float(mse_i.mean()), "val_psnr": float(psnr_i.mean()), "val_ssim": float(np.mean(ssim_i)),
           "val_kl": float(kl_s.mean()), "val_au": int((var_mu > p_loss["au_threshold"]).sum())}
    for j, v in enumerate(kl_per_dim(mu, lv).numpy()):
        out[f"val_kl_d{j:02d}"] = float(v)
    return out


class EarlyStopper:
    """[GEN-5] Arrêt précoce : critère suivi à partir de `start` (époques comptées à partir de 1), patience,
    meilleur point conservé. Les époques < start ne peuvent pas être retenues."""

    def __init__(self, start: int, patience: int):
        self.start, self.patience = start, patience
        self.best, self.best_epoch = math.inf, None

    def step(self, epoch: int, value: float) -> tuple:
        """Renvoie (est_le_meilleur, doit_s_arreter)."""
        if epoch < self.start:
            return False, False
        if value < self.best:
            self.best, self.best_epoch = value, epoch
            return True, False
        return False, (epoch - (self.best_epoch or self.start)) >= self.patience

    def state(self):
        return {"best": self.best, "best_epoch": self.best_epoch}

    def load(self, s):
        self.best, self.best_epoch = s["best"], s["best_epoch"]


def _write_log(rows, path: Path) -> None:
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def _rng_state(gen: torch.Generator) -> dict:
    s = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "loader": gen.get_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def _set_rng_state(s: dict, gen: torch.Generator) -> None:
    torch.set_rng_state(s["torch"])
    np.random.set_state(s["numpy"])
    gen.set_state(s["loader"])
    if torch.cuda.is_available() and "cuda" in s:
        torch.cuda.set_rng_state_all(s["cuda"])


def train_run(cfg: dict, data: Optional[dict] = None, out_root=None, device: str = DEVICE, resume: bool = True,
              max_epochs: Optional[int] = None, verbose: bool = True) -> dict:
    """Entraîne une configuration (voir `config.run_config`). Écrit dans `<out_root>/runs/<run>/` :
    run_config.json, log.csv, best.pt (meilleur point ; μ des fenêtres d'entraînement inclus), summary.json.
    Reprend depuis last.pt si une session a expiré. `max_epochs` ne sert qu'aux tests rapides."""
    check_run_config(cfg)
    from generator_v3.data import load_vae_data
    out_root = Path(out_root or OUT_ROOT)
    run_dir = out_root / "runs" / run_name(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = run_dir / "run_config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text(encoding="utf-8"))
        if old.get("config_hash") != cfg["config_hash"]:
            raise HashMismatch(f"[GEN] {run_dir} contient une autre configuration ({old.get('config_hash')})")
    else:
        write_json(cfg, cfg_path)
    if (run_dir / "summary.json").exists():
        s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        if s.get("config_hash") == cfg["config_hash"] and s.get("status") in ("done", "nan"):
            if verbose:
                print(f"[REPRISE] {run_dir.name} déjà terminé ({s['status']}) : rien à refaire")
            return s

    P = cfg["params"]
    pt, pl = P["train"], P["loss"]
    role = "train"
    assert role != "test"  # [GEN-8] le test n'est jamais chargé
    data = data or load_vae_data(cfg["split_seed"], cfg["purpose"], role=role,
                                 expected_pre_hash=cfg["preprocess_full_hash"])
    if data["pre_full_hash"] != cfg["preprocess_full_hash"]:
        raise HashMismatch("[GEN] données produites avec un autre full_hash de preprocess_v3")
    X, y = data["X_train"], data["y_train"]
    has_val = cfg["purpose"] == "ablation"
    n_epochs = pt["max_epochs"] if has_val else int(cfg["fixed_epochs"])
    if max_epochs is not None:
        n_epochs = min(n_epochs, max_epochs)
    beta_max = pl["legacy_beta_max"] if cfg["loss"] in ("legacy", "l1") else pl["sigma_beta_max"]

    set_seed(cfg["seed"])
    model = CBVAEv3(cfg["arch"], P["model"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=pt["lr"], weight_decay=pt["weight_decay"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    stopper = EarlyStopper(pt["early_stop_start"], pt["patience"])
    rows, start_epoch, best_state, n_steps, n_floor, elapsed = [], 0, None, 0, 0, 0.0
    last = run_dir / "last.pt"
    if resume and last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        if ck["config_hash"] != cfg["config_hash"]:
            raise HashMismatch(f"[GEN] {last} : config_hash différent")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        _set_rng_state(ck["rng"], gen)
        stopper.load(ck["stopper"])
        rows, start_epoch, best_state = ck["rows"], ck["epoch"], ck["best_state"]
        n_steps, n_floor, elapsed = ck["n_steps"], ck["n_floor"], ck["elapsed"]
        if verbose:
            print(f"[REPRISE] {run_dir.name} : reprise après l'époque {start_epoch}")

    Xt, yt = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long)
    status, stop = "running", False
    for epoch in range(start_epoch, n_epochs):
        t0 = time.time()
        model.train()
        beta = beta_schedule(epoch, beta_max, pt["max_epochs"], pt["kl_cycles"], pt["kl_ramp_ratio"])
        perm = torch.randperm(len(Xt), generator=gen)
        acc, n_seen = {}, 0
        for i in range(0, len(perm), pt["batch_size"]):
            idx = perm[i:i + pt["batch_size"]]
            xb, yb = Xt[idx].to(device), yt[idx].to(device)
            opt.zero_grad()
            recon, mu, lv, _ = model(xb, yb)
            loss, terms = compute_loss(cfg["loss"], model, recon, xb, mu, lv, beta, pl)
            if not torch.isfinite(loss):
                status = "nan"
                break
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), pt["clip_grad_norm"])
            opt.step()
            bs = len(idx)
            n_seen += bs
            n_steps += 1
            n_floor += int(terms["floor_any"] > 0)
            for k, v in terms.items():
                acc[k] = acc.get(k, 0.0) + v * bs
        if status == "nan":
            if verbose:
                print(f"[GEN] {run_dir.name} : perte non finie à l'époque {epoch + 1}")
            break
        row = {"epoch": epoch + 1, **{f"train_{k}": v / n_seen for k, v in acc.items()}}
        row["floor_frac_cum"] = n_floor / max(n_steps, 1)
        if has_val:
            row.update(validate(model, data["X_val"], data["y_val"], pl, device))
            if not math.isfinite(row["val_nelbo"]):
                status = "nan"
            is_best, stop = stopper.step(epoch + 1, row["val_nelbo"])
            if is_best:
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            best_state, stopper.best_epoch = None, epoch + 1
        elapsed += time.time() - t0
        row["epoch_time_s"] = time.time() - t0
        rows.append(row)
        _write_log(rows, run_dir / "log.csv")
        if verbose and ((epoch + 1) % 10 == 0 or stop or epoch == start_epoch):
            vtxt = (f" | val_nelbo {row['val_nelbo']:.4f} KL {row['val_kl']:.1f} AU {row['val_au']}"
                    f" SSIM {row['val_ssim']:.3f}") if has_val else ""
            print(f"[{run_dir.name}] époque {epoch + 1:03d} | β {beta:.2e} | total {row['train_total']:.4f}{vtxt}"
                  f" | {row['epoch_time_s']:.1f} s")
        if status == "nan" or stop:
            break
        if (epoch + 1) % pt["checkpoint_every"] == 0 and epoch + 1 < n_epochs:
            ck = {"config_hash": cfg["config_hash"], "model": model.state_dict(), "opt": opt.state_dict(),
                  "rng": _rng_state(gen), "stopper": stopper.state(), "rows": rows, "epoch": epoch + 1,
                  "best_state": best_state, "n_steps": n_steps, "n_floor": n_floor, "elapsed": elapsed}
            torch.save(ck, str(last) + ".tmp")
            Path(str(last) + ".tmp").replace(last)

    if status != "nan":
        status = "done"
    if not has_val or best_state is None:
        best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        if has_val and stopper.best_epoch is None:
            stopper.best_epoch = len(rows)
    model.load_state_dict(best_state)
    mu_tr, _ = encode_batches(model, X, y, device)
    counts = count_params(model)
    best_row = next((r for r in rows if r["epoch"] == stopper.best_epoch), rows[-1] if rows else {})
    summary = {"run": run_dir.name, "status": status, "config_hash": cfg["config_hash"],
               "preprocess_full_hash": cfg["preprocess_full_hash"], "arch": cfg["arch"], "loss": cfg["loss"],
               "seed": cfg["seed"], "split_seed": cfg["split_seed"], "purpose": cfg["purpose"],
               "params_total": counts["total"], "params_mu_only": counts["mu_only"],
               "best_epoch": stopper.best_epoch, "stop_epoch": len(rows), "n_epochs_planned": n_epochs,
               "floor_frac": n_floor / max(n_steps, 1), "train_time_s": elapsed, "device": device,
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               "data_counts": data["counts"],
               "best": {k: v for k, v in best_row.items() if not k.startswith("val_kl_d")}}
    torch.save({"state_dict": best_state, "run_config": cfg, "config_hash": cfg["config_hash"],
                "preprocess_full_hash": cfg["preprocess_full_hash"], "arch": cfg["arch"],
                "best_epoch": stopper.best_epoch, "train_mu": mu_tr.numpy(), "train_y": np.asarray(y)},
               run_dir / "best.pt")
    write_json(summary, run_dir / "summary.json")
    if last.exists():
        last.unlink()  # place sur Drive : le meilleur point est dans best.pt
    if verbose:
        print(f"[GEN] {run_dir.name} : {status}, meilleure époque {stopper.best_epoch}, arrêt à {len(rows)}, "
              f"{elapsed / 60:.1f} min")
    return summary


# ============================================================================================================
# [GEN-A2-2] Amendement A2 (POSTÉRIEUR à l'étape A et à A1) : protocole `cycle_end_v1`, ajouté à côté de
# `train_run` (inchangé, utilisé pour `runs/`). Sorties dans `runs_cyc/` uniquement.
# ============================================================================================================
def state_sha256(state: dict) -> str:
    """Empreinte d'un state_dict (clés triées, octets des tenseurs sur CPU)."""
    import hashlib
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode() + b"\0")
        h.update(state[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def train_run_cycle_end(cfg: dict, data: Optional[dict] = None, runs_dir=None, device: str = DEVICE,
                        resume: bool = True, max_epochs: Optional[int] = None, verbose: bool = True) -> dict:
    """[GEN-A2-2] Entraînement sans arrêt par époque : 150 époques (calendrier de β du code), un candidat par
    cycle (plateau β = β_max ; score = moyenne de val_nelbo sur le plateau ; poids de la dernière époque du
    plateau), choix du score minimal strict. En `purpose = 'final'` : même calendrier, arrêt à `fixed_epochs`
    (= E*), poids de la dernière époque. `max_epochs` ne sert qu'à l'essai de fumée (run marqué `truncated`).
    Écrit dans `<runs_dir>/<run>/` : run_config.json, log.csv, best.pt, summary.json."""
    from generator_v3.cycle import PROTOCOL, A2Error, cycle_plateaus, select_cycle_end
    from generator_v3.data import load_vae_data
    check_run_config(cfg)
    if cfg.get("protocol") != PROTOCOL:
        raise A2Error(f"[A2] configuration sans protocole {PROTOCOL}")
    runs_dir = Path(runs_dir)
    if "runs_cyc" not in runs_dir.parts:
        raise A2Error(f"[A2] {runs_dir} : les runs du protocole A2 vont dans runs_cyc/, jamais dans runs/")
    run_dir = runs_dir / run_name(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = run_dir / "run_config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text(encoding="utf-8"))
        if old.get("config_hash") != cfg["config_hash"]:
            raise HashMismatch(f"[GEN] {run_dir} contient une autre configuration ({old.get('config_hash')})")
    else:
        write_json(cfg, cfg_path)
    if (run_dir / "summary.json").exists():
        s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        if s.get("config_hash") == cfg["config_hash"] and s.get("status") in ("done", "nan"):
            if verbose:
                print(f"[REPRISE] {run_dir.name} déjà terminé ({s['status']}) : rien à refaire")
            return s

    P = cfg["params"]
    pt, pl = P["train"], P["loss"]
    role = "train"
    assert role != "test"  # [GEN-8] le test n'est jamais chargé
    data = data or load_vae_data(cfg["split_seed"], cfg["purpose"], role=role,
                                 expected_pre_hash=cfg["preprocess_full_hash"])
    if data["pre_full_hash"] != cfg["preprocess_full_hash"]:
        raise HashMismatch("[GEN] données produites avec un autre full_hash de preprocess_v3")
    X, y = data["X_train"], data["y_train"]
    has_val = cfg["purpose"] == "ablation"
    n_epochs = pt["max_epochs"] if has_val else int(cfg["fixed_epochs"])  # pas d'arrêt par époque
    truncated = max_epochs is not None and max_epochs < n_epochs
    if max_epochs is not None:
        n_epochs = min(n_epochs, max_epochs)
    beta_max = pl["legacy_beta_max"] if cfg["loss"] in ("legacy", "l1") else pl["sigma_beta_max"]
    plateaus = cycle_plateaus(pt["max_epochs"], pt["kl_cycles"], pt["kl_ramp_ratio"])
    plateau_end = {v[-1]: c for c, v in plateaus.items()}

    set_seed(cfg["seed"])
    model = CBVAEv3(cfg["arch"], P["model"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=pt["lr"], weight_decay=pt["weight_decay"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    rows, start_epoch, cands, n_steps, n_floor, elapsed = [], 0, {}, 0, 0, 0.0
    last = run_dir / "last.pt"
    if resume and last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        if ck["config_hash"] != cfg["config_hash"]:
            raise HashMismatch(f"[GEN] {last} : config_hash différent")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        _set_rng_state(ck["rng"], gen)
        rows, start_epoch, cands = ck["rows"], ck["epoch"], {int(k): v for k, v in ck["cands"].items()}
        n_steps, n_floor, elapsed = ck["n_steps"], ck["n_floor"], ck["elapsed"]
        if verbose:
            print(f"[REPRISE] {run_dir.name} : reprise après l'époque {start_epoch}")

    Xt, yt = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long)
    status = "running"
    for epoch in range(start_epoch, n_epochs):
        t0 = time.time()
        model.train()
        beta = beta_schedule(epoch, beta_max, pt["max_epochs"], pt["kl_cycles"], pt["kl_ramp_ratio"])
        perm = torch.randperm(len(Xt), generator=gen)
        acc, n_seen = {}, 0
        for i in range(0, len(perm), pt["batch_size"]):
            idx = perm[i:i + pt["batch_size"]]
            xb, yb = Xt[idx].to(device), yt[idx].to(device)
            opt.zero_grad()
            recon, mu, lv, _ = model(xb, yb)
            loss, terms = compute_loss(cfg["loss"], model, recon, xb, mu, lv, beta, pl)
            if not torch.isfinite(loss):
                status = "nan"
                break
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), pt["clip_grad_norm"])
            opt.step()
            bs = len(idx)
            n_seen += bs
            n_steps += 1
            n_floor += int(terms["floor_any"] > 0)
            for k, v in terms.items():
                acc[k] = acc.get(k, 0.0) + v * bs
        if status == "nan":
            if verbose:
                print(f"[GEN] {run_dir.name} : perte non finie à l'époque {epoch + 1}")
            break
        row = {"epoch": epoch + 1, "beta": beta, **{f"train_{k}": v / n_seen for k, v in acc.items()}}
        row["floor_frac_cum"] = n_floor / max(n_steps, 1)
        if has_val:
            row.update(validate(model, data["X_val"], data["y_val"], pl, device))
            if not math.isfinite(row["val_nelbo"]):
                status = "nan"
        elapsed += time.time() - t0
        row["epoch_time_s"] = time.time() - t0
        rows.append(row)
        _write_log(rows, run_dir / "log.csv")
        e = epoch + 1
        if has_val and status != "nan" and e in plateau_end:
            c = plateau_end[e]
            pr = [r for r in rows if r["epoch"] in plateaus[c]]
            v = np.array([r["val_nelbo"] for r in pr], float)
            state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
            torch.save(state, run_dir / f"cand_c{c}.pt")
            cands[c] = {"cycle": c, "plateau": plateaus[c], "end_epoch": e, "score": float(v.mean()),
                        "score_std": float(v.std()), "n_plateau_logged": len(pr),
                        "val_mse_mean": float(np.mean([r["val_mse"] for r in pr])),
                        "val_kl_mean": float(np.mean([r["val_kl"] for r in pr])),
                        "val_au_end": int(pr[-1]["val_au"]), "state_sha256": state_sha256(state)}
            if verbose:
                print(f"[{run_dir.name}] candidat cycle {c} (époques {plateaus[c][0]} à {e}) : score "
                      f"{cands[c]['score']:.4f} ± {cands[c]['score_std']:.4f}")
        if verbose and (e % 10 == 0 or epoch == start_epoch):
            vtxt = (f" | val_nelbo {row['val_nelbo']:.4f} KL {row['val_kl']:.1f} AU {row['val_au']}"
                    f" SSIM {row['val_ssim']:.3f}") if has_val else ""
            print(f"[{run_dir.name}] époque {e:03d} | β {beta:.2e} | total {row['train_total']:.4f}{vtxt}"
                  f" | {row['epoch_time_s']:.1f} s")
        if status == "nan":
            break
        if e % pt["checkpoint_every"] == 0 and e < n_epochs:
            ck = {"config_hash": cfg["config_hash"], "model": model.state_dict(), "opt": opt.state_dict(),
                  "rng": _rng_state(gen), "rows": rows, "epoch": e, "cands": cands,
                  "n_steps": n_steps, "n_floor": n_floor, "elapsed": elapsed}
            torch.save(ck, str(last) + ".tmp")
            Path(str(last) + ".tmp").replace(last)

    if status != "nan":
        status = "done"
    if has_val and cands:
        sel_cycle = select_cycle_end({c: v["score"] for c, v in cands.items()})
        best_state = torch.load(run_dir / f"cand_c{sel_cycle}.pt", map_location="cpu", weights_only=False)
        sel_epoch, selection = cands[sel_cycle]["end_epoch"], "cycle_end"
    else:  # final (E*) ou essai de fumée tronqué avant la fin du premier plateau
        sel_cycle = None
        best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        sel_epoch = len(rows)
        selection = "last_epoch_final" if not has_val else "smoke_truncated"
    model.load_state_dict(best_state)
    sha = state_sha256(best_state)
    if sel_cycle is not None and sha != cands[sel_cycle]["state_sha256"]:
        raise A2Error("[A2] poids retenus différents du candidat enregistré")
    mu_tr, _ = encode_batches(model, X, y, device)
    counts = count_params(model)
    best_row = next((r for r in rows if r["epoch"] == sel_epoch), rows[-1] if rows else {})
    extra = {"protocol": PROTOCOL, "amendments": cfg["amendments"], "selection": selection,
             "selected_cycle": sel_cycle, "selected_epoch": sel_epoch, "state_sha256": sha,
             "candidates": [cands[c] for c in sorted(cands)], "truncated": bool(truncated)}
    summary = {"run": run_dir.name, "status": status, "config_hash": cfg["config_hash"],
               "preprocess_full_hash": cfg["preprocess_full_hash"], "arch": cfg["arch"], "loss": cfg["loss"],
               "seed": cfg["seed"], "split_seed": cfg["split_seed"], "purpose": cfg["purpose"],
               "params_total": counts["total"], "params_mu_only": counts["mu_only"],
               "best_epoch": sel_epoch, "stop_epoch": len(rows), "n_epochs_planned": n_epochs,
               "floor_frac": n_floor / max(n_steps, 1), "train_time_s": elapsed, "device": device,
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               "data_counts": data["counts"],
               "best": {k: v for k, v in best_row.items() if not k.startswith("val_kl_d")}, **extra}
    torch.save({"state_dict": best_state, "run_config": cfg, "config_hash": cfg["config_hash"],
                "preprocess_full_hash": cfg["preprocess_full_hash"], "arch": cfg["arch"],
                "best_epoch": sel_epoch, "train_mu": mu_tr.numpy(), "train_y": np.asarray(y), **extra},
               run_dir / "best.pt")
    write_json(summary, run_dir / "summary.json")
    for c in list(cands):  # seul le candidat retenu est gardé (dans best.pt)
        p = run_dir / f"cand_c{c}.pt"
        if p.exists():
            p.unlink()
    if last.exists():
        last.unlink()
    if verbose:
        print(f"[GEN] {run_dir.name} : {status}, {selection}, cycle {sel_cycle}, époque {sel_epoch}, "
              f"{elapsed / 60:.1f} min")
    return summary
