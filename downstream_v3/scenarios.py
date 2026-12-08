"""
[AVAL-5] D3 — Scénarios d'entraînement (N = 500 par classe, fixé).

  S0  réel seul                         S1  réel + augmentation classique (4 copies par fenêtre)
  S2  réel + random_s{k} (k = rang de la graine du classifieur)
  S3  réel + sélection recon            S4  réel + sélection util (proposée)
  S5  S1 + S4 (secondaire)              S6a synthétique seul random_s{k}    S6b synthétique seul util
Synthétiques : même poids que les réels, étiquette dure, mélangés dans les lots.
"""
import numpy as np

from downstream_v3.config import PARAMS


def spec_augment(mel_flat: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Augmentation classique du papier (notebook d'ablation, cellule 10, `apply_spec_augment`) : bruit gaussien
    σ = 0,015 avec p = 0,5, échelle U(0,9 ; 1,1), un masque de ≤ 8 bandes et un de ≤ 10 trames."""
    mel = mel_flat.reshape(128, 128).copy()
    if rng.random() < 0.5:
        mel += rng.normal(0.0, 0.015, size=mel.shape).astype(np.float32)
    mel *= np.float32(rng.uniform(0.9, 1.1))
    max_f = min(8, mel.shape[0])
    if max_f > 0:
        f = int(rng.integers(1, max_f + 1))
        f0 = int(rng.integers(0, mel.shape[0] - f + 1))
        mel[f0:f0 + f, :] = 0.0
    max_t = min(10, mel.shape[1])
    if max_t > 0:
        t = int(rng.integers(1, max_t + 1))
        t0 = int(rng.integers(0, mel.shape[1] - t + 1))
        mel[:, t0:t0 + t] = 0.0
    return np.clip(mel.flatten(), 0.0, 1.0).astype(np.float32)


def classic_copies(X, y, seed: int, copies: int = PARAMS["scenarios"]["S1_copies"]):
    rng = np.random.default_rng(seed)
    Xa = np.stack([spec_augment(X[i], rng) for _ in range(copies) for i in range(len(X))])
    return Xa, np.tile(np.asarray(y), copies)


def random_variant(seed_index: int) -> str:
    """[§2.5] la graine k du classifieur (rang dans 42, 43, 44) utilise random_s{k}."""
    return f"random_s{int(seed_index)}"


def build(scenario: str, X_real, y_real, synth, seed: int, seed_index: int):
    """Renvoie (X, y, is_synthetic). `synth(name) -> (X, y)` charge une variante du pool du split."""
    def cat(*parts):
        X = np.concatenate([p[0] for p in parts]).astype(np.float32)
        y = np.concatenate([p[1] for p in parts]).astype(np.int64)
        s = np.concatenate([np.full(len(p[0]), p[2]) for p in parts]).astype(bool)
        return X, y, s
    R = (X_real, y_real, False)
    if scenario == "S0":
        return cat(R)
    if scenario == "S1":
        return cat(R, (*classic_copies(X_real, y_real, seed), False))
    if scenario == "S2":
        return cat(R, (*synth(random_variant(seed_index)), True))
    if scenario == "S3":
        return cat(R, (*synth("recon"), True))
    if scenario == "S4":
        return cat(R, (*synth("util"), True))
    if scenario == "S5":
        return cat(R, (*classic_copies(X_real, y_real, seed), False), (*synth("util"), True))
    if scenario == "S6a":
        return cat((*synth(random_variant(seed_index)), True))
    if scenario == "S6b":
        return cat((*synth("util"), True))
    raise ValueError(scenario)


def expected_sizes(n_real: int, n_syn_per_class: int = PARAMS["scenarios"]["N_per_class"]) -> dict:
    s, c = 2 * n_syn_per_class, PARAMS["scenarios"]["S1_copies"]
    return {"S0": n_real, "S1": (1 + c) * n_real, "S2": n_real + s, "S3": n_real + s, "S4": n_real + s,
            "S5": (1 + c) * n_real + s, "S6a": s, "S6b": s}
