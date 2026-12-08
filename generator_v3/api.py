"""
G5. Génération et API : `load`, `encode`, `decode`, `generate`.

L'objet rendu par `load` a la même interface que `ImprovedCBVAE` du v2 (`model.encoder(x, y)[0]`,
`model.decoder(z, y)`, entrées et sorties à plat (B, 16 384)), pour que la sélection existante l'utilise
sans changement.
"""
from pathlib import Path

import numpy as np
import torch

from generator_v3.config import DEFAULTS, HashMismatch, check_run_config
from generator_v3.model import CBVAEv3
from generator_v3.train import DEVICE, decode_batches, encode_batches


def load(ckpt, device: str = DEVICE, expected_pre_hash=None) -> CBVAEv3:
    """Charge best.pt ; vérifie le hash de configuration (et le full_hash de preprocess_v3 si donné).
    Les μ des fenêtres d'entraînement (pour le mode `interp`) sont attachés au modèle."""
    ck = torch.load(Path(ckpt), map_location=device, weights_only=False)
    check_run_config(ck["run_config"])
    if ck["config_hash"] != ck["run_config"]["config_hash"]:
        raise HashMismatch(f"[GEN] {ckpt} : config_hash incohérent")
    if expected_pre_hash is not None and ck["preprocess_full_hash"] != expected_pre_hash:
        raise HashMismatch(f"[GEN] {ckpt} : full_hash de preprocess_v3 différent")
    model = CBVAEv3(ck["arch"], ck["run_config"]["params"]["model"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    model.train_mu, model.train_y = np.asarray(ck["train_mu"]), np.asarray(ck["train_y"])
    model.run_config, model.best_epoch = ck["run_config"], ck["best_epoch"]
    return model


def _device(model):
    return next(model.parameters()).device


def encode(model, X, y) -> np.ndarray:
    """μ(x) en mode évaluation, (N, 64)."""
    mu, _ = encode_batches(model, np.asarray(X, np.float32).reshape(len(X), -1), np.asarray(y), _device(model))
    return mu.numpy()


def decode(model, z, y) -> np.ndarray:
    """x̂ = décodeur(z, y) dans [0, 1], (N, 16 384)."""
    return decode_batches(model, np.asarray(z, np.float32), np.asarray(y), _device(model)).numpy()


def generate(model, cls: int, N: int, mode: str, seed: int, ref_mu=None, ref_y=None,
             post_threshold=DEFAULTS["generation"]["post_threshold"], p: dict = DEFAULTS["generation"]) -> np.ndarray:
    """[GEN-6] (N, 16 384) dans [0, 1], déterministe à graine fixe.
      - `interp` (v2) : z = λ·μ_a + (1−λ)·μ_b + 0,15·N(0, I), λ ~ U(0,25 ; 0,75), μ_a et μ_b tirés parmi les
        fenêtres d'entraînement de la même classe (par défaut les μ enregistrés dans best.pt) ;
      - `prior` : z ~ N(0, I).
    ancien v2 : valeurs < 0,05 mises à 0 après décodage ; v3 : désactivé (`post_threshold = None`), l'option
    reste disponible pour le contrôle."""
    rng = np.random.default_rng(seed)
    dim = DEFAULTS["model"]["latent_dim"]
    if mode == "interp":
        ref_mu = model.train_mu if ref_mu is None else np.asarray(ref_mu)
        ref_y = model.train_y if ref_y is None else np.asarray(ref_y)
        mu_c = ref_mu[ref_y == cls]
        ia, ib = rng.integers(0, len(mu_c), size=N), rng.integers(0, len(mu_c), size=N)
        lam = rng.uniform(*p["interp_lambda"], size=(N, 1)).astype(np.float32)
        z = lam * mu_c[ia] + (1.0 - lam) * mu_c[ib] + p["interp_noise"] * rng.standard_normal((N, dim))
    elif mode == "prior":
        z = rng.standard_normal((N, dim))
    else:
        raise ValueError(mode)
    x = decode(model, z.astype(np.float32), np.full(N, int(cls)))
    if post_threshold is not None:
        x = np.where(x < post_threshold, 0.0, x).astype(np.float32)
    return x
