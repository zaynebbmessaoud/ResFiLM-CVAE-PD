"""
cbvae_core.py — Génération et sélection des spectrogrammes synthétiques (v2)
==============================================================================
Module unique (données, modèle, métriques, banque latente, sélecteur, pool,
sélection, rapport) importé par CBVAE_generation_selection_v2.ipynb.

Origine : Improved_CBVAE_Full.ipynb (cellules 1 et 6) et
Improved_CBVAE_Full_score2.ipynb (cellules 5 et 7). Les fichiers d'origine ne
sont PAS modifiés.

╔═ TAGS PRÉSENTS (détail : CHANGELOG_CODE.md ; contrôle : python tools/check_tags.py) ════════╗
║ RECTIFIE  SEL-A1 generate_pool · SEL-A2 train_selector · SEL-A3 LatentReferenceBank, LpipsCross ║
║           SEL-A5 normalize_scores · SEL-B skimage_ssim, compute_ssim_np,                        ║
║           compute_ssim_multiscale_mean_np · SEL-E train_vae_model · SEL-X1 beta_schedule, CFG    ║
║           SEL-X2 set_seed                                                                       ║
║ AJOUTE    SEL-A1 generate_pool (rejet dégénérés) · SEL-A2 selector_validity, ResNet18Evaluator   ║
║           SEL-A4 select_topk_with_diversity · SEL-A6 build_variants                             ║
║           SEL-E CFG, load_raw_recordings/make_split, SplitGuard, register_split_model           ║
║           SEL-G _resume_state (reprise Colab) · SEL-F fd_aux_deltas_fast (bootstrap FD)         ║
║ SUPPRIME  SEL-B poids à 5 termes (CFG) · SEL-C φ_FD hors sélection (fd_aux_*)                    ║
║ DECISION  SEL-D1..D5 (CFG) · SEL-A4 ε (CFG, select_topk_with_diversity) · SEL-E validation VAE    ║
║ DIAGNOSTIC SEL-F compression_ratio, spearman_matrix, overlap_diagnostics, legacy_fd_diagnostics, ║
║           legacy_self_copy_rate, set_quality                                                    ║
║ ECART-PAPIER image_gradient_loss, FiLMResBlock, BayesianLinear, ResNetBayesianEncoder,         ║
║           ImprovedCBVAE (laissés inchangés ; voir DEVIATIONS.md §5)                             ║
╚═════════════════════════════════════════════════════════════════════════════════════════════════╝
"""

import hashlib
import inspect
import json
import math
import os
import random
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.distributions import Normal, kl_divergence
from sklearn.model_selection import GroupShuffleSplit

# [RECTIFIE:SEL-B] Avant : `except Exception: skimage_ssim = None` puis SSIM = 0 en silence.
#   Maintenant : l'absence de skimage est mémorisée et compute_ssim_np lève ImportError.
#   Raison : un SSIM nul silencieux fausse le critère 1 sans aucun message.
try:
    from skimage.metrics import structural_similarity as skimage_ssim
except ImportError:  # pragma: no cover - dépend de l'environnement
    skimage_ssim = None


# ==============================================================================
# 1. CONFIGURATION (CFG)
# ==============================================================================
class CFG:
    # --- DONNÉES (origine : Improved_CBVAE_Full.ipynb, cellule 6, CFG) ---
    IMG_H = 128
    IMG_W = 128
    IN_CHANNELS = 1
    NUM_CLASSES = 2
    TRAIN_AUG_COPIES = 4
    SEED = 42
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    # [AJOUTE:SEL-E] Paramètres de données jusqu'ici passés en dur à get_dataloaders (cellule 2).
    NPY_DIR = "/content/drive/MyDrive/Data_augmentation/spectrogram_npy"
    CLASSES = {"A_control": 0, "A_path": 1}
    TOP_DB = 80.0
    TEST_SIZE = 0.2

    # --- ARCHITECTURE (inchangée) ---
    LATENT_DIM = 64
    COND_DIM = 64
    CONV_CHANNELS = [32, 64, 128, 256]
    HIDDEN_DIM = 512
    DROPOUT = 0.10
    LOG_VAR_INIT = -5.0
    PRIOR_MU = 0.0
    PRIOR_SIGMA = 1.0

    # --- ENTRAÎNEMENT (inchangé sauf calendrier β) ---
    BATCH_SIZE = 32
    EPOCHS = 150
    AUX_EPOCHS = 20
    LR = 5e-4
    AUX_LR = 2e-4
    WEIGHT_DECAY = 1e-4
    BETA_MAX = 0.0005
    KL_CYCLES = 4
    KL_RAMP_RATIO = 0.90
    GRAD_LOSS_WEIGHT = 1.0

    # --- GÉNÉRATION (inchangée) ---
    TARGET_SYNTH_PER_CLASS = 500
    OVERSAMPLE_FACTOR = 6
    CANDIDATE_BATCH_SIZE = 64
    LATENT_NOISE_SCALE = 0.15
    MAX_SAMPLING_ROUNDS = 200
    LAMBDA_LOW = 0.25
    LAMBDA_HIGH = 0.75
    BG_THRESHOLD = 0.05

    # --- BANQUE LATENTE (quantiles de score2, cellule 7) ---
    NN_LOW_Q = 0.05
    NN_HIGH_Q = 0.99
    MAHA_HIGH_Q = 0.99

    # --- ENTRAÎNEMENT DU VAE : validation par locuteurs, calendrier β ---
    # [DECISION:SEL-E] Fraction des locuteurs d'entraînement réservée à la validation du VAE
    #   (0,0 = comportement d'origine : pas de validation, 150 époques). Jamais de locuteur de test.
    VAE_VAL_SPEAKER_FRAC = 0.0
    VAE_EARLY_STOP_PATIENCE = 0          # 0 = pas d'arrêt précoce (origine)
    # [RECTIFIE:SEL-X1] "fixed" = calendrier corrigé ; "legacy" = formule d'origine (β = 0 à la fin).
    BETA_SCHEDULE = "fixed"

    # --- SÉLECTEUR ET ÉVALUATEUR (SEL-A2) ---
    SELECTOR_CV_FOLDS = 5
    BOOTSTRAP_N = 1000
    EVAL_EPOCHS = 20
    EVAL_LR = 1e-3
    EVAL_SEED_OFFSET = 1000
    EVAL_PCA_DIM = 32
    # [DIAGNOSTIC:SEL-F2] IC bootstrap (locuteurs de test) des FD d'évaluation et de la diversité ; taille du
    #   sous-échantillon de la diversité.
    EVAL_BOOTSTRAP_N = 200
    DIVERSITY_SUBSAMPLE = 1000

    # --- BALAYAGE DE N (SEL-N) ---
    # [DECISION:SEL-N] Grille par classe (même N pour les deux classes). 0 = réels seuls ; ≥ taille du pool = pool
    #   entier sans sélection. TARGET_SYNTH_PER_CLASS (500) reste le point de fonctionnement fixé à l'avance.
    N_SWEEP = [0, 126, 250, 500, 1000, 3000]
    FD_EPS = 1e-6

    # --- POOL (SEL-A1) ---
    DEGENERATE_STD = 1e-3
    DEGENERATE_MSE = 1e-12
    LPIPS_NET = "vgg"
    LPIPS_BATCH = 64

    # --- CRITÈRES (SEL-B, SEL-C) ---
    # [SUPPRIME:SEL-B] W_PSNR/W_SSIM/W_MSSSIM/W_CLASS_CONF/W_LATENT_REALISM = 0,10/0,15/0,20/0,30/0,25 retirés (papier éq. 21 : 4 termes).
    # [DECISION:SEL-D1] Critère 1 (S_recon) à 4 termes.
    W_RECON = {"psnr": 0.20, "ssim": 0.25, "ssim_ms": 0.25, "conf": 0.30}
    # [DECISION:SEL-D4] Critère 2 (S_util) : LPIPS 0,30 / Conf 0,40 / Real 0,30 (sans φ_FD).
    W_UTIL = {"lpips": 0.30, "conf": 0.40, "real": 0.30}
    # [DECISION:SEL-D2] Real = bande plus-proche-voisin seule ; "full" = 0,5·maha + 0,5·nn (ablation).
    REAL_MODE = "nn_only"
    # [DECISION:SEL-D5] Conf : "score" (défaut), "gate" (Conf ≥ CONF_GATE, poids renormalisés), "off".
    CONF_MODE = "score"
    CONF_GATE = 0.5
    # [DECISION:SEL-A4b] Seuil de diversité (distance cosinus sur z) figé à 0,10 pour les deux classes et tous les
    #   splits (= frozen_rules.json « eps »). Avant : 0,05 (n'écartait rien), puis percentile du pool par split (SEL-H).
    DIVERSITY_EPS = 0.10
    N_RANDOM_SEEDS = 5
    WEIGHT_PERTURBATION = 0.10
    # [DECISION:SEL-D3] Pénalité φ_FD d'origine : ablation seulement (fd_aux_*).
    LEGACY_W = {"lpips": 0.25, "conf": 0.35, "real": 0.25, "fd": 0.15}
    LEGACY_FD_SLOPE = 5.0
    LEGACY_FD_BOOTSTRAP = 20

    # --- RÈGLES DE SÉLECTION FIGÉES (SEL-H2) ---
    # [DECISION:SEL-H2] Règles lues dans frozen_rules.json (fixées sur le split 42 de calibration, sans le test),
    #   identiques pour tous les splits. Les diagnostics de chaque split (SELECTOR_VALID, ρ(SSIM, SSIM_ms)) restent
    #   calculés mais n'agissent plus sur la sélection. Chemin relatif = relatif au dossier de ce module.
    FROZEN_RULES_PATH = "frozen_rules.json"
    MS_SSIM_RHO_MAX = 0.9                # seuil du diagnostic informatif ρ(SSIM, SSIM_ms)


# Réglages du mode --smoke : VAE minuscule, petit pool, CPU (validation de la plomberie seulement).
SMOKE_OVERRIDES = {
    "CONV_CHANNELS": [8, 16, 32, 64], "HIDDEN_DIM": 32, "LATENT_DIM": 8, "COND_DIM": 8,
    "EPOCHS": 3, "AUX_EPOCHS": 2, "EVAL_EPOCHS": 1, "BATCH_SIZE": 16,
    "TARGET_SYNTH_PER_CLASS": 8, "OVERSAMPLE_FACTOR": 4, "CANDIDATE_BATCH_SIZE": 16,
    "SELECTOR_CV_FOLDS": 3, "BOOTSTRAP_N": 200, "LEGACY_FD_BOOTSTRAP": 3, "EVAL_PCA_DIM": 4, "EVAL_BOOTSTRAP_N": 20,
    "N_SWEEP": [0, 4, 8, 16, 32],
    "N_RANDOM_SEEDS": 5,
}


def cfg_to_dict(cfg=CFG) -> dict:
    """Tous les attributs en MAJUSCULES de CFG, sérialisables en JSON."""
    out = {}
    for k in sorted(dir(cfg)):
        if k.isupper():
            v = getattr(cfg, k)
            out[k] = v if isinstance(v, (int, float, str, bool, list, dict, type(None))) else str(v)
    return out


def cfg_snapshot(cfg=CFG) -> dict:
    import copy
    return {k: copy.deepcopy(getattr(cfg, k)) for k in dir(cfg) if k.isupper()}


def cfg_restore(snap: dict, cfg=CFG) -> None:
    for k, v in snap.items():
        setattr(cfg, k, v)


_DEFAULT_CFG = cfg_snapshot()  # valeurs par défaut figées à l'import (avant tout apply_overrides)


def config_hash(cfg=CFG) -> str:
    d = cfg_to_dict(cfg)
    d.pop("DEVICE", None)  # le matériel ne fait pas partie de la configuration scientifique
    d["FROZEN_RULES_SHA256"] = frozen_rules_sha256(cfg)   # [AJOUTE:SEL-H2] le contenu des règles figées fait partie du gel
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()


def frozen_rules_path(cfg=CFG) -> Path:
    p = Path(cfg.FROZEN_RULES_PATH)
    return p if p.is_absolute() else Path(__file__).resolve().parent / p


def frozen_rules_sha256(cfg=CFG) -> str:
    """Hash du contenu canonique de frozen_rules.json ("absent" si le fichier manque)."""
    p = frozen_rules_path(cfg)
    if not p.exists():
        return "absent"
    return hashlib.sha256(json.dumps(json.loads(p.read_text(encoding="utf-8")), sort_keys=True).encode()).hexdigest()


# [AJOUTE:SEL-H2] Lecture et contrôle de cohérence des règles figées.
def load_frozen_rules(cfg=CFG) -> dict:
    p = frozen_rules_path(cfg)
    if not p.exists():
        raise FileNotFoundError(f"[SEL-H2] Règles figées introuvables : {p}")
    fr = json.loads(p.read_text(encoding="utf-8"))
    for k in ("calibration_split", "ssim_ms", "conf", "conf_scope", "w_recon", "w_util", "eps"):
        assert k in fr, f"[SEL-H2] clé manquante dans {p.name} : {k}"
    assert fr["ssim_ms"] in ("removed", "kept") and fr["conf"] in ("removed", "kept")
    assert set(fr["w_util"]) <= {"lpips", "conf", "real_nn", "real_full"} and not {"real_nn", "real_full"} <= set(fr["w_util"])
    if fr["ssim_ms"] == "removed":
        assert "ssim_ms" not in fr["w_recon"], "[SEL-H2] ssim_ms retiré mais présent dans w_recon"
    if fr["conf"] == "removed":
        assert not ("recon" in fr["conf_scope"] and "conf" in fr["w_recon"]), "[SEL-H2] conf retiré mais présent dans w_recon"
        assert not ("util" in fr["conf_scope"] and "conf" in fr["w_util"]), "[SEL-H2] conf retiré mais présent dans w_util"
    return fr


# [AJOUTE:SEL-H] Clés qui n'agissent qu'APRÈS le pool (scores, sélection, diagnostics). Les changer ne rend
#   obsolètes ni le VAE, ni le sélecteur, ni l'évaluateur, ni le pool d'un split : la reprise les réutilise.
SELECTION_ONLY_KEYS = ("W_RECON", "W_UTIL", "REAL_MODE", "CONF_MODE", "CONF_GATE", "DIVERSITY_EPS", "N_RANDOM_SEEDS",
                       "WEIGHT_PERTURBATION", "LEGACY_W", "LEGACY_FD_SLOPE", "LEGACY_FD_BOOTSTRAP", "EVAL_PCA_DIM",
                       "FD_EPS", "MS_SSIM_RULE", "MS_SSIM_RHO_MAX", "CONF_RULE", "CONF_RULE_SCOPE",
                       "DIVERSITY_EPS_RULE", "DIVERSITY_EPS_Q", "FROZEN_RULES_PATH", "FROZEN_RULES_SHA256",
                       "EVAL_BOOTSTRAP_N", "DIVERSITY_SUBSAMPLE", "N_SWEEP")
# (MS_SSIM_RULE, CONF_RULE*, DIVERSITY_EPS_RULE/Q : clés retirées, gardées ici pour relire les configs gelées antérieures)


def upstream_hash(cfg_dict: Optional[dict] = None) -> str:
    """Hash de la configuration SANS les clés de sélection (modèles + pool). cfg_dict : config gelée relue."""
    d = dict(cfg_to_dict() if cfg_dict is None else cfg_dict)
    for k in ("DEVICE",) + SELECTION_ONLY_KEYS:
        d.pop(k, None)
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()


def apply_overrides(overrides: Optional[dict], cfg=CFG) -> None:
    for k, v in (overrides or {}).items():
        if not hasattr(cfg, k):
            raise KeyError(f"Paramètre de configuration inconnu : {k}")
        setattr(cfg, k, v)


def state_dict_hash(model: nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def array_hash(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


# [RECTIFIE:SEL-X2] Avant : set_seed(numpy, torch) appelé seulement dans __main__ (cellule 6) ou à
#   l'import (score2) ; `random` et cuDNN non fixés ; torch.randperm non seedé pour LPIPS.
#   Maintenant : set_seed fixe random, numpy, torch, CUDA et cuDNN ; appelé au début de chaque entrée.
#   Raison : reproductibilité du pool et de la sélection (test_reproducibility).
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==============================================================================
# 2. PIPELINE DE DONNÉES — copie verbatim de Improved_CBVAE_Full.ipynb, cellule 1
# ==============================================================================
def extract_speaker_id(file_stem: str) -> str:
    return file_stem.lower()[:-2]

def load_single_mel_npy(npy_path: str, top_db: float = 80.0) -> np.ndarray:
    mel = np.load(npy_path)
    if mel.ndim != 2: raise ValueError(f"{npy_path} must be a 2D array.")
    mel = np.asarray(mel, dtype=np.float32)
    mel = np.nan_to_num(mel, nan=-top_db, neginf=-top_db, posinf=0.0)

    if mel.min() >= 0.0 and mel.max() <= 1.0:
        return mel.astype(np.float32)

    mel = np.clip(mel, -top_db, 0.0)
    mel = (mel + top_db) / top_db # Native [0, 1] normalization
    return mel.astype(np.float32)

def resize_mel_height(mel: np.ndarray, target_h: int) -> np.ndarray:
    if mel.shape[0] == target_h: return mel.astype(np.float32)
    mel_t = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0).float()
    mel_t = F.interpolate(mel_t, size=(target_h, mel.shape[1]), mode="bilinear", align_corners=False)
    return mel_t.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)

def crop_or_pad_time(mel: np.ndarray, target_w: int, rng: Optional[np.random.Generator], train: bool) -> np.ndarray:
    width = mel.shape[1]
    if width > target_w:
        if train and rng is not None: left = int(rng.integers(0, width - target_w + 1))
        else: left = (width - target_w) // 2
        mel = mel[:, left:left + target_w]
    elif width < target_w:
        pad_total = target_w - width
        pad_left = pad_total // 2
        mel = np.pad(mel, pad_width=((0, 0), (pad_left, pad_total - pad_left)), mode="constant", constant_values=0.0)
    return mel.astype(np.float32)

def prepare_mel_for_model(mel: np.ndarray, img_h: int, img_w: int, rng: Optional[np.random.Generator], train: bool) -> np.ndarray:
    mel = resize_mel_height(mel, img_h)
    mel = crop_or_pad_time(mel, img_w, rng=rng, train=train)
    return np.clip(mel, 0.0, 1.0).astype(np.float32)

def apply_spec_augment_mel(mel: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    aug = mel.copy()
    if rng.random() < 0.5: aug += rng.normal(0.0, 0.015, size=aug.shape).astype(np.float32)
    aug *= np.float32(rng.uniform(0.9, 1.1))

    max_f = min(8, aug.shape[0])
    if max_f > 0:
        f = int(rng.integers(1, max_f + 1)); f0 = int(rng.integers(0, aug.shape[0] - f + 1))
        aug[f0:f0 + f, :] = 0.0

    max_t = min(10, aug.shape[1])
    if max_t > 0:
        t = int(rng.integers(1, max_t + 1)); t0 = int(rng.integers(0, aug.shape[1] - t + 1))
        aug[:, t0:t0 + t] = 0.0

    return np.clip(aug, 0.0, 1.0).astype(np.float32)

def get_dataloaders(npy_dir: str, classes: Dict[str, int], img_h: int, img_w: int, test_size: float=0.2, seed: int=42, aug_copies: int=4, top_db: float=80.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Main entry point for loading data. Returns train_data and test_data tensors.
    """
    raw_mels, labels, groups = [], [], []
    for label_name, label_id in classes.items():
        folder = os.path.join(npy_dir, label_name)
        if not os.path.isdir(folder): continue
        for fname in sorted(os.listdir(folder)):
            if not fname.lower().endswith(".npy"): continue
            raw_mels.append(load_single_mel_npy(os.path.join(folder, fname), top_db=top_db))
            labels.append(int(label_id))
            groups.append(extract_speaker_id(Path(fname).stem))

    y, groups = np.asarray(labels, dtype=np.int64), np.asarray(groups)
    print(f"[DATA] Total .npy files loaded: {len(raw_mels)}")

    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(np.arange(len(raw_mels)), y, groups))
    leak = set(groups[train_idx]).intersection(set(groups[test_idx]))

    rng = np.random.default_rng(seed)
    X_tr_list, y_tr_list, X_te_list, y_te_list = [], [], [], []

    # Training Data (with Augmentation)
    for i in train_idx:
        base = prepare_mel_for_model(raw_mels[i], img_h, img_w, rng, train=True)
        X_tr_list.append(base.reshape(-1)); y_tr_list.append(int(y[i]))
        for _ in range(aug_copies):
            aug = apply_spec_augment_mel(prepare_mel_for_model(raw_mels[i], img_h, img_w, rng, train=True), rng)
            X_tr_list.append(aug.reshape(-1)); y_tr_list.append(int(y[i]))

    # Testing Data (No Augmentation)
    for i in test_idx:
        mel = prepare_mel_for_model(raw_mels[i], img_h, img_w, None, train=False)
        X_te_list.append(mel.reshape(-1)); y_te_list.append(int(y[i]))

    X_tr, y_tr = np.asarray(X_tr_list, dtype=np.float32), np.asarray(y_tr_list, dtype=np.int64)
    X_te, y_te = np.asarray(X_te_list, dtype=np.float32), np.asarray(y_te_list, dtype=np.int64)

    print(f"[SPLIT] Train: {len(X_tr)} samples | Test: {len(X_te)} samples")
    if leak: print(f"[ALERT] Data leak detected for speakers: {sorted(leak)}")
    else: print("[SPLIT] ✓ Strict speaker-disjoint split validated.")

    train_data = torch.tensor(np.column_stack([X_tr, y_tr]), dtype=torch.float32)
    test_data = torch.tensor(np.column_stack([X_te, y_te]), dtype=torch.float32)

    return train_data, test_data


# ==============================================================================
# 3. MODÈLE — copie verbatim de Improved_CBVAE_Full.ipynb, cellule 6
#    (vérifié par tests/test_cbvae_core.py::test_model_code_unchanged)
# ==============================================================================
# [ECART-PAPIER] Perte : le papier (éq. 15) annonce L1 ; le code utilise F.smooth_l1_loss (β_huber = 1).
#   Les pixels étant dans [0, 1], |écart| < 1 : smooth L1 = 0,5·MSE partout (perte quadratique de fait).
#   S'ajoute image_gradient_loss (poids GRAD_LOSS_WEIGHT = 1,0). Laissé inchangé (voir DEVIATIONS.md §5).
def image_gradient_loss(pred, target):
    """Pénalise le flou en forçant le réseau à dessiner des arêtes nettes."""
    pred_img = pred.view(-1, 1, CFG.IMG_H, CFG.IMG_W)
    target_img = target.view(-1, 1, CFG.IMG_H, CFG.IMG_W)
    dx_pred = torch.abs(pred_img[:, :, :, 1:] - pred_img[:, :, :, :-1])
    dx_target = torch.abs(target_img[:, :, :, 1:] - target_img[:, :, :, :-1])
    dy_pred = torch.abs(pred_img[:, :, 1:, :] - pred_img[:, :, :-1, :])
    dy_target = torch.abs(target_img[:, :, 1:, :] - target_img[:, :, :-1, :])
    return F.l1_loss(dx_pred, dx_target) + F.l1_loss(dy_pred, dy_target)

class AuxSpectrogramCNN(nn.Module):
    """Classifieur auxiliaire pour évaluer la confiance des images générées."""
    def __init__(self, n_cls: int = 2):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1), nn.GroupNorm(8, 32), nn.SiLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, 1, 1), nn.GroupNorm(8, 64), nn.SiLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.GroupNorm(8, 128), nn.SiLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 192, 3, 1, 1), nn.GroupNorm(8, 192), nn.SiLU(), nn.AdaptiveAvgPool2d((1, 1))
        )
        self.head = nn.Linear(192, n_cls)
    def forward(self, x): return self.head(self.f(x).flatten(1))

class FiLM(nn.Module):
    def __init__(self, cond_dim: int, num_features: int):
        super().__init__()
        self.fc = nn.Linear(cond_dim, num_features * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.fc(cond).chunk(2, dim=1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return x * (1 + gamma) + beta

# [ECART-PAPIER] Normalisation : le papier annonce GroupNorm dans les blocs FiLM ; le code utilise
#   nn.BatchNorm2d (bn1, bn2, et final_conv du décodeur). Laissé inchangé.
# [ECART-PAPIER] Sous-échantillonnage : 3 étages avg_pool2d(2) (128→64→32→16) dans l'encodeur,
#   3 interpolate(×2) dans le décodeur. À confronter au texte.
class FiLMResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, downsample: bool = False, upsample: bool = False):
        super().__init__()
        self.downsample = downsample
        self.upsample = upsample

        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.film1 = FiLM(cond_dim, out_ch)

        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.film2 = FiLM(cond_dim, out_ch)

        self.shortcut = nn.Sequential()
        if in_ch != out_ch or downsample or upsample:
            self.shortcut = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shortcut = self.shortcut(x)
        if self.upsample:
            x = F.interpolate(x, scale_factor=2, mode='nearest')
            shortcut = F.interpolate(shortcut, scale_factor=2, mode='nearest')

        out = self.conv1(x)
        if self.downsample:
            out = F.avg_pool2d(out, 2)
            shortcut = F.avg_pool2d(shortcut, 2)

        out = self.film1(self.bn1(out), cond)
        out = F.silu(out)
        out = self.film2(self.bn2(self.conv2(out)), cond)
        return F.silu(out + shortcut)

# [ECART-PAPIER] Couches bayésiennes : 2 BayesianLinear dans l'encodeur seulement (65 536→512, 512→256) ;
#   σ = softplus(ρ), ρ initialisé à −5 ; a priori N(0, 1) ; KL MOYENNÉE par paramètre (.mean()) ;
#   en eval(), poids = μ (pas d'échantillonnage) ; KL pondérée par le même β que la KL du VAE.
class BayesianLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_rho = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_rho = nn.Parameter(torch.empty(out_features))
        nn.init.kaiming_uniform_(self.weight_mu, a=math.sqrt(5))
        nn.init.constant_(self.weight_rho, CFG.LOG_VAR_INIT)
        nn.init.zeros_(self.bias_mu)
        nn.init.constant_(self.bias_rho, CFG.LOG_VAR_INIT)

    @staticmethod
    def _rho_to_sigma(rho):
        return F.softplus(rho.clamp(-20, 10)) + 1e-8 # Évite l'explosion numérique (NaN)

    def forward(self, x):
        if self.training:
            w = self.weight_mu + self._rho_to_sigma(self.weight_rho) * torch.randn_like(self.weight_mu)
            b = self.bias_mu + self._rho_to_sigma(self.bias_rho) * torch.randn_like(self.bias_mu)
        else:
            w, b = self.weight_mu, self.bias_mu
        return F.linear(x, w, b)

    def kl_loss(self):
        prior = Normal(CFG.PRIOR_MU, CFG.PRIOR_SIGMA)
        return kl_divergence(Normal(self.weight_mu, self._rho_to_sigma(self.weight_rho)), prior).mean() + \
               kl_divergence(Normal(self.bias_mu, self._rho_to_sigma(self.bias_rho)), prior).mean()

# [ECART-PAPIER] Agrégation : le papier annonce un GAP ; le code aplatit h.view(B, -1) :
#   256 × 16 × 16 = 65 536 entrées → BayesianLinear(65536, 512) (~67 M des 73,7 M paramètres).
class ResNetBayesianEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.label_embed = nn.Embedding(CFG.NUM_CLASSES, CFG.COND_DIM)
        self.init_conv = nn.Conv2d(CFG.IN_CHANNELS, CFG.CONV_CHANNELS[0], kernel_size=3, padding=1)

        self.blocks = nn.ModuleList()
        in_ch = CFG.CONV_CHANNELS[0]
        for out_ch in CFG.CONV_CHANNELS[1:]:
            self.blocks.append(FiLMResBlock(in_ch, out_ch, CFG.COND_DIM, downsample=True))
            in_ch = out_ch

        spatial = CFG.IMG_H // (2 ** (len(CFG.CONV_CHANNELS) - 1))
        flat_dim = in_ch * spatial * spatial

        self.bayes_fc1 = BayesianLinear(flat_dim, CFG.HIDDEN_DIM)
        self.bayes_fc2 = BayesianLinear(CFG.HIDDEN_DIM, CFG.HIDDEN_DIM // 2)
        self.fc_mu = nn.Linear(CFG.HIDDEN_DIM // 2, CFG.LATENT_DIM)
        self.fc_logvar = nn.Linear(CFG.HIDDEN_DIM // 2, CFG.LATENT_DIM)

    def forward(self, x, label):
        B = x.size(0)
        cond = self.label_embed(label)
        h = self.init_conv(x.view(B, CFG.IN_CHANNELS, CFG.IMG_H, CFG.IMG_W))

        for block in self.blocks:
            h = block(h, cond)

        h = h.view(B, -1)
        h = F.dropout(h, p=CFG.DROPOUT, training=self.training)
        h = F.silu(self.bayes_fc1(h))
        h = F.dropout(h, p=CFG.DROPOUT, training=self.training)
        h = F.silu(self.bayes_fc2(h))

        return self.fc_mu(h), self.fc_logvar(h)

    def kl_loss(self): return self.bayes_fc1.kl_loss() + self.bayes_fc2.kl_loss()

class ResNetConditionalDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.label_embed = nn.Embedding(CFG.NUM_CLASSES, CFG.COND_DIM)
        rev_ch = list(reversed(CFG.CONV_CHANNELS))
        self._spatial = CFG.IMG_H // (2 ** (len(CFG.CONV_CHANNELS) - 1))
        self._start_ch = rev_ch[0]

        self.fc_proj = nn.Linear(CFG.LATENT_DIM, self._start_ch * self._spatial * self._spatial)

        self.blocks = nn.ModuleList()
        in_ch = self._start_ch
        for out_ch in rev_ch[1:]:
            self.blocks.append(FiLMResBlock(in_ch, out_ch, CFG.COND_DIM, upsample=True))
            in_ch = out_ch

        self.final_conv = nn.Sequential(
            nn.BatchNorm2d(in_ch),
            nn.SiLU(),
            nn.Conv2d(in_ch, CFG.IN_CHANNELS, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, z, label):
        B = z.size(0)
        cond = self.label_embed(label)
        h = self.fc_proj(z).view(B, self._start_ch, self._spatial, self._spatial)
        for block in self.blocks:
            h = block(h, cond)
        return self.final_conv(h).view(B, -1)

# [ECART-PAPIER] Génération : le papier annonce z ~ N(0, I) ; le code (generate_pool, comme F.c6:L397-399)
#   interpole λ·μ_a + (1−λ)·μ_b + 0,15·N(0, I), λ ~ U(0,25 ; 0,75), entre latents réels de la classe.
class ImprovedCBVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = ResNetBayesianEncoder()
        self.decoder = ResNetConditionalDecoder()

    def forward(self, x, label):
        mu, logvar = self.encoder(x, label)
        std = torch.exp(0.5 * logvar.clamp(-10, 10))
        z = mu + std * torch.randn_like(std)
        recon = self.decoder(z, label)
        return recon, mu, logvar, z


# ==============================================================================
# 4. INDEXATION ET SPLIT PAR LOCUTEUR (T1, SEL-E)
# ==============================================================================
# [AJOUTE:SEL-E] get_dataloaders (verbatim ci-dessus) ne conserve que X et y après le split.
#   Les fonctions suivantes reproduisent EXACTEMENT le même parcours (mêmes fichiers, même
#   GroupShuffleSplit, mêmes tirages rng dans le même ordre) en gardant les identifiants alignés :
#   speaker_id, recording_id, is_augmented, source_recording_id.

def load_raw_recordings(npy_dir: str, classes: Dict[str, int], top_db: float = 80.0):
    """Charge les .npy dans l'ordre de get_dataloaders. Renvoie (mels, y, speaker_id, recording_id)."""
    raw_mels, labels, groups, recs = [], [], [], []
    for label_name, label_id in classes.items():
        folder = os.path.join(npy_dir, label_name)
        if not os.path.isdir(folder):
            continue
        for fname in sorted(os.listdir(folder)):
            if not fname.lower().endswith(".npy"):
                continue
            raw_mels.append(load_single_mel_npy(os.path.join(folder, fname), top_db=top_db))
            labels.append(int(label_id))
            groups.append(extract_speaker_id(Path(fname).stem))
            recs.append(Path(fname).stem)
    if not raw_mels:
        raise FileNotFoundError(f"Aucun .npy trouvé sous {npy_dir} pour {list(classes)}")
    return raw_mels, np.asarray(labels, dtype=np.int64), np.asarray(groups), np.asarray(recs)


@dataclass
class SplitData:
    split_id: int
    # Train (base + copies SpecAugment), tableaux alignés
    X: np.ndarray
    y: np.ndarray
    speaker_id: np.ndarray
    recording_id: np.ndarray
    is_augmented: np.ndarray
    source_recording_id: np.ndarray
    # Test (jamais augmenté)
    X_test: np.ndarray
    y_test: np.ndarray
    speaker_test: np.ndarray
    recording_test: np.ndarray
    train_speakers: List[str] = field(default_factory=list)
    test_speakers: List[str] = field(default_factory=list)

    def clean_index(self) -> np.ndarray:
        """Index des enregistrements NON augmentés des locuteurs d'entraînement (X_real_clean)."""
        return np.where(~self.is_augmented)[0]

    @property
    def X_real_clean(self):
        return self.X[self.clean_index()]

    @property
    def y_real_clean(self):
        return self.y[self.clean_index()]

    @property
    def speaker_real_clean(self):
        return self.speaker_id[self.clean_index()]

    @property
    def recording_real_clean(self):
        return self.recording_id[self.clean_index()]


EXPECTED_COUNTS = {"train": {0: 126, 1: 114}, "test": {0: 24, 1: 36}}


def make_split(raw_mels, labels, speakers, recordings, split_id: int, cfg=CFG, verbose: bool = True) -> SplitData:
    """Split par locuteur (GroupShuffleSplit, random_state=split_id). split_id=42 reproduit l'actuel."""
    gss = GroupShuffleSplit(n_splits=1, test_size=cfg.TEST_SIZE, random_state=split_id)
    train_idx, test_idx = next(gss.split(np.arange(len(raw_mels)), labels, speakers))
    leak = set(speakers[train_idx]) & set(speakers[test_idx])
    assert not leak, f"[SEL-E] Locuteurs communs train/test : {sorted(leak)}"

    rng = np.random.default_rng(split_id)  # même graine que get_dataloaders(seed=...)
    X, y, spk, rec, aug, src = [], [], [], [], [], []
    for i in train_idx:  # même ordre de tirages que get_dataloaders
        base = prepare_mel_for_model(raw_mels[i], cfg.IMG_H, cfg.IMG_W, rng, train=True)
        X.append(base.reshape(-1)); y.append(int(labels[i])); spk.append(speakers[i])
        rec.append(recordings[i]); aug.append(False); src.append(recordings[i])
        for k in range(cfg.TRAIN_AUG_COPIES):
            a = apply_spec_augment_mel(prepare_mel_for_model(raw_mels[i], cfg.IMG_H, cfg.IMG_W, rng, train=True), rng)
            X.append(a.reshape(-1)); y.append(int(labels[i])); spk.append(speakers[i])
            rec.append(f"{recordings[i]}#aug{k}"); aug.append(True); src.append(recordings[i])
    X_te = [prepare_mel_for_model(raw_mels[i], cfg.IMG_H, cfg.IMG_W, None, train=False).reshape(-1) for i in test_idx]

    sd = SplitData(
        split_id=split_id,
        X=np.asarray(X, dtype=np.float32), y=np.asarray(y, dtype=np.int64),
        speaker_id=np.asarray(spk), recording_id=np.asarray(rec),
        is_augmented=np.asarray(aug, dtype=bool), source_recording_id=np.asarray(src),
        X_test=np.asarray(X_te, dtype=np.float32), y_test=labels[test_idx].astype(np.int64),
        speaker_test=speakers[test_idx], recording_test=recordings[test_idx],
        train_speakers=sorted(set(speakers[train_idx].tolist())),
        test_speakers=sorted(set(speakers[test_idx].tolist())),
    )
    counts = split_counts(sd)
    if verbose:
        print(f"[SPLIT {split_id}] locuteurs train={len(sd.train_speakers)} test={len(sd.test_speakers)} | "
              f"enregistrements train={counts['train']} test={counts['test']} | lignes train (avec augmentation)={len(sd.X)}")
        for part in ("train", "test"):
            if counts[part] != EXPECTED_COUNTS[part]:
                print(f"[SPLIT {split_id}] Écart d'effectifs {part} : attendu {EXPECTED_COUNTS[part]}, obtenu {counts[part]} "
                      "(signalé, pas bloquant)")
    return sd


def split_counts(sd: SplitData) -> dict:
    yc = sd.y_real_clean
    return {"train": {c: int(np.sum(yc == c)) for c in (0, 1)},
            "test": {c: int(np.sum(sd.y_test == c)) for c in (0, 1)}}


def write_split_files(sd: SplitData, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_speakers.json").write_text(json.dumps(sd.train_speakers, indent=1), encoding="utf-8")
    (out_dir / "test_speakers.json").write_text(json.dumps(sd.test_speakers, indent=1), encoding="utf-8")


class SplitGuard:
    """[AJOUTE:SEL-E] Garde : aucune fonction de sélection ne doit recevoir un locuteur de test."""

    def __init__(self, test_speakers):
        self.test_speakers = set(map(str, test_speakers))

    def check(self, speaker_ids, where: str) -> None:
        bad = set(map(str, np.asarray(speaker_ids).tolist())) & self.test_speakers
        assert not bad, f"[SEL-E] {where} a reçu des locuteurs de test : {sorted(bad)[:5]}"


# [AJOUTE:SEL-E] Registre : un VAE / sélecteur / pool appartient à UN split. Réutiliser entre
#   splits est interdit (la génération doit rester dans les plis d'entraînement du même split).
def register_split_model(model: nn.Module, split_id: int) -> None:
    """Marque le modèle avec son split ; lève AssertionError s'il a déjà servi à un autre split."""
    prev = getattr(model, "_cbvae_split_id", None)
    assert prev is None or prev == split_id, (
        f"[SEL-E] Modèle déjà utilisé pour le split {prev} ; réutilisation pour le split {split_id} interdite")
    model._cbvae_split_id = split_id


# ==============================================================================
# 5. SÉLECTEUR ET ÉVALUATEUR INDÉPENDANT (T2, SEL-A2)
# ==============================================================================
def _as_img(X) -> torch.Tensor:
    return torch.as_tensor(np.asarray(X), dtype=torch.float32).view(-1, 1, CFG.IMG_H, CFG.IMG_W)


def _train_classifier(model, X, y, epochs, lr, seed, weight_decay=None):
    set_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(_as_img(X), torch.as_tensor(y).long()), batch_size=32, shuffle=True, generator=gen)
    opt = (torch.optim.AdamW(model.parameters(), lr=lr) if weight_decay is None
           else torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay))
    model.to(CFG.DEVICE)
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(xb.to(CFG.DEVICE)), yb.to(CFG.DEVICE))
            loss.backward(); opt.step()
    model.eval()
    return model


# [RECTIFIE:SEL-A2] Avant : AuxSpectrogramCNN entraîné sur X_tr AUGMENTÉ (F.c6:L506-514, S.c7:L589-600),
#   ou repris « en mémoire » d'une session antérieure.
#   Maintenant : entraîné UNIQUEMENT sur X_real_clean (assert sur is_augmented), architecture et
#   hyperparamètres inchangés (AdamW lr=AUX_LR, 20 époques, lot 32).
#   Raison : le score de confiance doit refléter des spectrogrammes réels, pas des copies SpecAugment.
def train_selector(X, y, is_augmented, seed: int, epochs: Optional[int] = None,
                   speaker_ids=None, guard: Optional["SplitGuard"] = None) -> AuxSpectrogramCNN:
    assert not np.any(np.asarray(is_augmented)), "[SEL-A2] Le sélecteur refuse toute entrée augmentée"
    if guard is not None and speaker_ids is not None:
        guard.check(speaker_ids, "train_selector")
    set_seed(seed)
    return _train_classifier(AuxSpectrogramCNN(), X, y, CFG.AUX_EPOCHS if epochs is None else epochs, CFG.AUX_LR, seed)


@torch.no_grad()
def predict_proba(model: nn.Module, X, batch: int = 64) -> np.ndarray:
    model.eval()
    out = [torch.softmax(model(xb.to(CFG.DEVICE)), dim=1).cpu().numpy() for xb in torch.split(_as_img(X), batch)]
    return np.concatenate(out, axis=0)


@torch.no_grad()
def selector_features(model: AuxSpectrogramCNN, X, batch: int = 64) -> np.ndarray:
    model.eval()
    return np.concatenate([model.f(xb.to(CFG.DEVICE)).flatten(1).cpu().numpy() for xb in torch.split(_as_img(X), batch)])


def speaker_bootstrap_ci(y_true, y_pred, speakers, n_boot: int, seed: int, alpha: float = 0.05):
    """IC bootstrap de la précision équilibrée, rééchantillonnage au niveau LOCUTEUR."""
    from sklearn.metrics import balanced_accuracy_score
    rng = np.random.default_rng(seed)
    uniq = np.unique(speakers)
    by_spk = {s: np.where(speakers == s)[0] for s in uniq}
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([by_spk[s] for s in rng.choice(uniq, size=len(uniq), replace=True)])
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(balanced_accuracy_score(y_true[idx], y_pred[idx]))
    vals = np.asarray(vals)
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2)), int(len(vals))


# [AJOUTE:SEL-A2] Validité du sélecteur : StratifiedGroupKFold par locuteur sur X_real_clean,
#   prédictions hors-pli, précision équilibrée + IC bootstrap locuteur ; SELECTOR_VALID = borne basse > 0,5.
def selector_validity(X, y, speakers, seed: int, out_path: Optional[Path] = None, guard=None) -> dict:
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    if guard is not None:
        guard.check(speakers, "selector_validity")
    X, y, speakers = np.asarray(X), np.asarray(y), np.asarray(speakers)
    oof = np.full(len(y), np.nan)
    sgkf = StratifiedGroupKFold(n_splits=CFG.SELECTOR_CV_FOLDS, shuffle=True, random_state=seed)
    for f, (tr, va) in enumerate(sgkf.split(X, y, speakers)):
        assert not set(speakers[tr]) & set(speakers[va])
        m = train_selector(X[tr], y[tr], np.zeros(len(tr), bool), seed=seed + f)
        oof[va] = predict_proba(m, X[va])[:, 1]
    pred = (oof >= 0.5).astype(int)
    ba = float(balanced_accuracy_score(y, pred))
    lo, hi, n_ok = speaker_bootstrap_ci(y, pred, speakers, CFG.BOOTSTRAP_N, seed)
    res = {"balanced_accuracy_oof": ba, "auc_oof": float(roc_auc_score(y, oof)),
           "ci95_low": lo, "ci95_high": hi, "bootstrap_n_valid": n_ok, "bootstrap_level": "speaker",
           "n_folds": CFG.SELECTOR_CV_FOLDS, "n_recordings": int(len(y)), "n_speakers": int(len(np.unique(speakers))),
           "SELECTOR_VALID": bool(lo > 0.5)}
    if not res["SELECTOR_VALID"]:
        warnings.warn(f"[SEL-A2] SELECTOR_VALID = False (IC95 BA = [{lo:.3f}, {hi:.3f}]) : la confiance du "
                      "sélecteur n'est pas établie ; ne pas la présenter comme diagnostique.")
        print(f"\n!!! AVERTISSEMENT SEL-A2 : sélecteur non valide (borne basse IC95 = {lo:.3f} <= 0,5) !!!\n")
    if out_path is not None:
        Path(out_path).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


class ResNet18Evaluator(nn.Module):
    """[AJOUTE:SEL-A2] Évaluateur indépendant : ResNet-18 à 1 canal, initialisation aléatoire.
    Sert UNIQUEMENT à l'évaluation (conf_eval, features de la FD d'évaluation), jamais à la sélection."""

    def __init__(self, n_cls: int = 2):
        super().__init__()
        import torchvision
        net = torchvision.models.resnet18(weights=None, num_classes=n_cls)
        net.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.backbone = nn.Sequential(*list(net.children())[:-1])
        self.head = net.fc

    def features(self, x):
        return self.backbone(x).flatten(1)

    def forward(self, x):
        return self.head(self.features(x))


def train_evaluator(X, y, is_augmented, seed: int, speaker_ids=None, guard=None) -> ResNet18Evaluator:
    assert not np.any(np.asarray(is_augmented)), "[SEL-A2] L'évaluateur est entraîné sur X_real_clean uniquement"
    if guard is not None and speaker_ids is not None:
        guard.check(speaker_ids, "train_evaluator")
    s = seed + CFG.EVAL_SEED_OFFSET
    set_seed(s)
    return _train_classifier(ResNet18Evaluator(), X, y, CFG.EVAL_EPOCHS, CFG.EVAL_LR, s)


@torch.no_grad()
def evaluator_features(model: ResNet18Evaluator, X, batch: int = 64) -> np.ndarray:
    model.eval()
    return np.concatenate([model.features(xb.to(CFG.DEVICE)).cpu().numpy() for xb in torch.split(_as_img(X), batch)])


# ==============================================================================
# 6. BANQUE LATENTE ET RÉFÉRENCES LPIPS (T3, SEL-A3)
# ==============================================================================
@torch.no_grad()
def encode_mu(model: "ImprovedCBVAE", X, y, batch: Optional[int] = None) -> np.ndarray:
    model.eval()
    loader = DataLoader(TensorDataset(torch.as_tensor(np.asarray(X)).float(), torch.as_tensor(np.asarray(y)).long()),
                        batch_size=batch or CFG.BATCH_SIZE)
    return np.concatenate([model.encoder(xb.to(CFG.DEVICE), yb.to(CFG.DEVICE))[0].cpu().numpy() for xb, yb in loader])


# [RECTIFIE:SEL-A3] Avant : banque calibrée sur le jeu augmenté (F.c6:L352-377) ; kneighbors(zc) pris
#   sur ce jeu → le plus proche voisin d'un latent réel est sa propre copie SpecAugment (distance ~ 0).
#   Maintenant : μ de X_real_clean (non augmentés, locuteurs d'entraînement) ; distance interne au plus
#   proche voisin calculée en EXCLUANT les enregistrements du même locuteur. Pour un candidat, la
#   distance se calcule contre tous les latents réels de la classe (sans exclusion).
#   Raison : sinon nn_low/nn_high sont sous-estimés et le realism récompense les quasi-copies.
class LatentReferenceBank:
    def __init__(self, mu_real, y_real, speaker_ids, cfg=CFG, guard: Optional["SplitGuard"] = None):
        from scipy.spatial.distance import cdist
        from sklearn.neighbors import NearestNeighbors
        if guard is not None:
            guard.check(speaker_ids, "LatentReferenceBank")
        self.mu_real = np.asarray(mu_real, dtype=np.float32)
        self.y_real = np.asarray(y_real, dtype=np.int64)
        self.speaker_ids = np.asarray(speaker_ids)
        self.meta = {}
        for cls in sorted(np.unique(self.y_real)):
            m = self.y_real == cls
            zc, sc = self.mu_real[m], self.speaker_ids[m]
            mean, var = zc.mean(axis=0), zc.var(axis=0) + 1e-6
            D = cdist(zc, zc)
            D[sc[:, None] == sc[None, :]] = np.inf          # exclut soi-même ET le même locuteur
            internal_nn = D.min(axis=1)
            assert np.all(np.isfinite(internal_nn)), "[SEL-A3] Une classe ne contient qu'un seul locuteur"
            maha_real = np.sqrt(np.sum(((zc - mean) ** 2) / var, axis=1) + 1e-8)
            self.meta[int(cls)] = {
                "mean": mean, "var": var, "nn_model": NearestNeighbors(n_neighbors=1).fit(zc),
                "maha_high": max(float(np.quantile(maha_real, cfg.MAHA_HIGH_Q)), 1e-6),
                "nn_low": max(float(np.quantile(internal_nn, cfg.NN_LOW_Q)), 1e-6),
                "nn_high": max(float(np.quantile(internal_nn, cfg.NN_HIGH_Q)), 1e-6),
                "internal_nn": internal_nn,
            }

    def components(self, z, cls):
        """Renvoie (maha_score, nn_score, d_NN) pour des latents candidats de la classe cls."""
        meta = self.meta[int(cls)]
        z = np.asarray(z, dtype=np.float32)
        maha = np.sqrt(np.sum(((z - meta["mean"]) ** 2) / meta["var"], axis=1) + 1e-8).astype(np.float32)
        nn_dist = meta["nn_model"].kneighbors(z, n_neighbors=1)[0][:, 0].astype(np.float32)
        maha_score = np.exp(-maha / (meta["maha_high"] + 1e-8))
        center = 0.5 * (meta["nn_low"] + meta["nn_high"])
        radius = 0.5 * (meta["nn_high"] - meta["nn_low"]) + 1e-8
        nn_score = 1.0 - np.clip(np.abs(nn_dist - center) / radius, 0.0, 1.0)
        return maha_score.astype(np.float32), nn_score.astype(np.float32), nn_dist

    def realism_batch(self, z, cls, mode: str = "full"):
        maha_score, nn_score, _ = self.components(z, cls)
        return nn_score if mode == "nn_only" else (0.5 * maha_score + 0.5 * nn_score).astype(np.float32)

    def summary(self) -> dict:
        return {c: {k: float(v) for k, v in m.items() if k in ("maha_high", "nn_low", "nn_high")}
                for c, m in self.meta.items()}


def legacy_self_copy_rate(mu_aug, y_aug, source_ids) -> dict:
    """[DIAGNOSTIC:SEL-F] Sur le jeu AUGMENTÉ d'origine : part des latents dont le plus proche voisin
    (hors lui-même) est une copie du même enregistrement source. Illustre le défaut SEL-A3."""
    from sklearn.neighbors import NearestNeighbors
    out = {}
    mu_aug, y_aug, source_ids = np.asarray(mu_aug), np.asarray(y_aug), np.asarray(source_ids)
    for cls in sorted(np.unique(y_aug)):
        m = y_aug == cls
        z, src = mu_aug[m], source_ids[m]
        d, i = NearestNeighbors(n_neighbors=2).fit(z).kneighbors(z)
        out[int(cls)] = {"share_nn_same_source": float(np.mean(src[i[:, 1]] == src)),
                         "median_nn_dist_legacy": float(np.median(d[:, 1])), "n": int(m.sum())}
    return out


class LpipsCross:
    """[RECTIFIE:SEL-A3] Avant : LPIPS contre 20 réels tirés par torch.randperm (S.c7:L445-446).
    Maintenant : moyenne contre TOUS les spectrogrammes de X_real_clean de la classe (déterministe),
    calcul par lots, références en cache sur le périphérique. Entrée inchangée : x·2−1 sur 3 canaux.

    `distance_fn(a, b) -> (B,)` permet d'injecter un substitut (tests) ; sinon lpips.LPIPS(net=LPIPS_NET).
    """

    def __init__(self, refs_by_class: Dict[int, np.ndarray], distance_fn: Optional[Callable] = None,
                 speakers_by_class: Optional[Dict[int, np.ndarray]] = None, guard=None):
        if guard is not None and speakers_by_class is not None:
            for s in speakers_by_class.values():
                guard.check(s, "LpipsCross")
        if distance_fn is None:
            import lpips  # ImportError explicite si absent
            net = lpips.LPIPS(net=CFG.LPIPS_NET, verbose=False).to(CFG.DEVICE).eval()
            distance_fn = lambda a, b: net(a, b).flatten()  # noqa: E731
        self.distance_fn = distance_fn
        self.refs = {int(c): (_as_img(r) * 2.0 - 1.0).repeat(1, 3, 1, 1).to(CFG.DEVICE) for c, r in refs_by_class.items()}
        self.n_refs = {c: int(r.shape[0]) for c, r in self.refs.items()}

    @torch.no_grad()
    def __call__(self, x_img: torch.Tensor, cls: int) -> np.ndarray:
        refs = self.refs[int(cls)]
        x_rgb = (x_img.to(CFG.DEVICE) * 2.0 - 1.0).repeat(1, 3, 1, 1)
        out = np.zeros(len(x_rgb), dtype=np.float64)
        for i in range(len(x_rgb)):
            acc = 0.0
            for r in torch.split(refs, CFG.LPIPS_BATCH):
                acc += float(self.distance_fn(x_rgb[i:i + 1].expand(len(r), -1, -1, -1), r).sum())
            out[i] = acc / len(refs)
        return out.astype(np.float32)


# ==============================================================================
# 7. ENTRAÎNEMENT DU VAE RESTREINT AU SPLIT, CALENDRIER β (T4, SEL-X1, SEL-E)
# ==============================================================================
def legacy_beta_schedule(epoch: int, cfg=CFG) -> float:
    """Formule d'origine (F.c6:L320), conservée pour l'ablation et le test SEL-X1."""
    return float(cfg.BETA_MAX * min(1.0, ((epoch / max(cfg.EPOCHS - 1, 1)) * cfg.KL_CYCLES) % 1.0 / max(cfg.KL_RAMP_RATIO, 1e-8)))


# [RECTIFIE:SEL-X1] Avant : β = BETA_MAX·min(1, ((epoch/(EPOCHS−1))·KL_CYCLES % 1)/KL_RAMP_RATIO) ;
#   à la dernière époque (epoch = EPOCHS−1), KL_CYCLES entier ⇒ (KL_CYCLES % 1) = 0 ⇒ β = 0
#   (confirmé : sortie « Epoch 150 … KL_beta: 0.000000 » et test_beta_schedule).
#   Maintenant : cycle_len = EPOCHS/KL_CYCLES ; phase = (epoch % cycle_len)/cycle_len ;
#   β = BETA_MAX·min(1, phase/KL_RAMP_RATIO).
#   Raison : les poids sauvegardés étaient ceux d'une dernière époque sans terme KL.
def beta_schedule(epoch: int, cfg=CFG) -> float:
    if cfg.BETA_SCHEDULE == "legacy":
        return legacy_beta_schedule(epoch, cfg)
    cycle_len = cfg.EPOCHS / max(cfg.KL_CYCLES, 1)
    phase = (epoch % cycle_len) / cycle_len
    return float(cfg.BETA_MAX * min(1.0, phase / max(cfg.KL_RAMP_RATIO, 1e-8)))


def vae_loss_terms(model, xb, yb, beta):
    """Perte d'origine, verbatim (F.c6:L326-335) : smooth L1 + gradient + β·(KL_vae + KL_bayes)."""
    recon, mu, lv, _ = model(xb, yb)
    l1 = F.smooth_l1_loss(recon, xb)
    grad = image_gradient_loss(recon, xb)
    lv_c = lv.clamp(-10, 10)
    kl_vae = -0.5 * torch.sum(1.0 + lv_c - mu.pow(2) - lv_c.exp(), dim=1).mean()
    kl_bayes = model.encoder.kl_loss()
    loss = l1 + (CFG.GRAD_LOSS_WEIGHT * grad) + beta * (kl_vae + kl_bayes)
    return loss, l1, kl_vae


# [RECTIFIE:SEL-E] Avant : train_vae_model(model, X_tr, y_tr) sur un X_tr global (split 42 figé).
#   Maintenant : appelé par run_split avec les seules lignes des locuteurs d'entraînement du split
#   (garde SplitGuard) ; validation optionnelle sur un sous-ensemble de LOCUTEURS d'entraînement ;
#   seed fixé au début ; architecture, optimiseur, perte et écrêtage de gradient inchangés.
def train_vae_model(model, X_tr, y_tr, X_val=None, y_val=None, seed: int = 42, speaker_ids=None, guard=None,
                    verbose: bool = True):
    if guard is not None and speaker_ids is not None:
        guard.check(speaker_ids, "train_vae_model")
    set_seed(seed)
    model.to(CFG.DEVICE)
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(TensorDataset(torch.tensor(X_tr).float(), torch.tensor(y_tr).long()),
                              batch_size=CFG.BATCH_SIZE, shuffle=True, generator=gen)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG.LR, weight_decay=CFG.WEIGHT_DECAY)
    history, best, best_state, bad = [], float("inf"), None, 0
    for epoch in range(CFG.EPOCHS):
        model.train()
        beta = beta_schedule(epoch)
        t_loss, t_l1, t_kl = 0.0, 0.0, 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(CFG.DEVICE), yb.to(CFG.DEVICE)
            opt.zero_grad()
            loss, l1, kl_vae = vae_loss_terms(model, xb, yb, beta)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            bs = xb.size(0)
            t_loss += loss.item() * bs; t_l1 += l1.item() * bs; t_kl += kl_vae.item() * bs
        n_train = len(y_tr)
        rec = {"epoch": epoch + 1, "beta": beta, "train_total": t_loss / n_train,
               "train_recon_l1": t_l1 / n_train, "train_kl": t_kl / n_train}
        if X_val is not None and len(X_val):
            model.eval()
            with torch.no_grad():
                v = [vae_loss_terms(model, xb.to(CFG.DEVICE), yb.to(CFG.DEVICE), beta)[1].item() * len(xb)
                     for xb, yb in DataLoader(TensorDataset(torch.tensor(X_val).float(), torch.tensor(y_val).long()),
                                              batch_size=CFG.BATCH_SIZE)]
            rec["val_recon_l1"] = sum(v) / len(X_val)
            if CFG.VAE_EARLY_STOP_PATIENCE > 0:
                if rec["val_recon_l1"] < best - 1e-6:
                    best, bad = rec["val_recon_l1"], 0
                    best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= CFG.VAE_EARLY_STOP_PATIENCE:
                        history.append(rec)
                        break
        history.append(rec)
        if verbose and ((epoch + 1) % 10 == 0 or epoch + 1 == CFG.EPOCHS):
            print(f"Epoch {epoch+1:03d} | Train Total: {rec['train_total']:.4f} | L1: {rec['train_recon_l1']:.4f} | KL_beta: {beta:.6f}")
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, history


def vae_training_rows(sd: "SplitData", cfg=CFG):
    """Lignes d'entraînement du VAE (base + copies SpecAugment, comme à l'origine) et lignes de validation
    éventuelles, tirées par LOCUTEUR parmi les locuteurs d'entraînement (jamais le test)."""
    all_rows = np.arange(len(sd.X))
    if cfg.VAE_VAL_SPEAKER_FRAC <= 0:
        return all_rows, np.array([], dtype=int), []
    gss = GroupShuffleSplit(n_splits=1, test_size=cfg.VAE_VAL_SPEAKER_FRAC, random_state=sd.split_id + 1)
    clean = sd.clean_index()
    _, va = next(gss.split(clean, sd.y[clean], sd.speaker_id[clean]))
    val_speakers = sorted(set(sd.speaker_id[clean][va].tolist()))
    is_val = np.isin(sd.speaker_id, val_speakers)
    val_rows = np.where(is_val & ~sd.is_augmented)[0]
    return all_rows[~is_val], val_rows, val_speakers


def benchmark_full_vae_step(n_steps: int = 2) -> float:
    """Durée (s) d'un pas d'entraînement du VAE pleine taille sur un lot de BATCH_SIZE (pour RUN_ME.md)."""
    snap = cfg_snapshot()
    try:
        for k in ("CONV_CHANNELS", "HIDDEN_DIM", "LATENT_DIM", "COND_DIM", "BATCH_SIZE"):
            setattr(CFG, k, _DEFAULT_CFG[k])
        m = ImprovedCBVAE().to(CFG.DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=CFG.LR)
        xb = torch.rand(CFG.BATCH_SIZE, CFG.IMG_H * CFG.IMG_W, device=CFG.DEVICE)
        yb = torch.randint(0, 2, (CFG.BATCH_SIZE,), device=CFG.DEVICE)
        m.train()
        t0 = time.perf_counter()
        for _ in range(n_steps):
            opt.zero_grad(); loss = vae_loss_terms(m, xb, yb, 1e-4)[0]; loss.backward(); opt.step()
        return (time.perf_counter() - t0) / n_steps
    finally:
        cfg_restore(snap)


# ==============================================================================
# 8. MÉTRIQUES D'IMAGE (SEL-B)
# ==============================================================================
def compute_psnr_np(x, y):
    """PSNR (plafond 99 dB si MSE ≤ 1e-12, inchangé). Les candidats dégénérés sont rejetés avant (SEL-A1)."""
    mse = float(np.mean((x - y) ** 2))
    return 99.0 if mse <= 1e-12 else float(20.0 * math.log10(1.0 / math.sqrt(mse)))


# [RECTIFIE:SEL-B] Avant : renvoyait 0.0 sans erreur si skimage manquait (F.c6:L114).
#   Maintenant : lève ImportError. Raison : un terme nul silencieux fausse le critère 1.
def compute_ssim_np(x, y):
    if skimage_ssim is None:
        raise ImportError("scikit-image est requis pour SSIM (pip install scikit-image)")
    win_size = min(x.shape[0], x.shape[1], 7)
    win_size = win_size - 1 if win_size % 2 == 0 else win_size
    return float(skimage_ssim(x, y, data_range=1.0, gaussian_weights=True, use_sample_covariance=False, win_size=max(win_size, 3)))


def avg_pool2x_np(x):
    h, w = x.shape; h2, w2 = (h // 2) * 2, (w // 2) * 2
    return x[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2).mean(axis=(1, 3)).astype(np.float32)


# [RECTIFIE:SEL-B] Avant : compute_msssim_np, présenté comme « MS-SSIM ».
#   Maintenant : renommé compute_ssim_multiscale_mean_np (alias conservé), calcul inchangé.
#   Raison : ce n'est pas le MS-SSIM de Wang et al. (pas de pondérations ni de produit de contrastes).
def compute_ssim_multiscale_mean_np(x, y, levels=4):
    """Moyenne NON pondérée de SSIM sur 4 échelles (sous-échantillonnage moyen ×2 entre échelles)."""
    scores = []
    for _ in range(levels):
        scores.append(compute_ssim_np(x, y))
        if min(x.shape[0], x.shape[1]) < 8: break
        x, y = avg_pool2x_np(x), avg_pool2x_np(y)
    return float(np.mean(scores))


compute_msssim_np = compute_ssim_multiscale_mean_np  # alias de compatibilité


# ==============================================================================
# 9. GÉNÉRATION ET SAUVEGARDE DU POOL (T5, SEL-A1)
# ==============================================================================
POOL_TERMS = ("psnr", "ssim", "ssim_ms", "conf_sel", "conf_eval", "lpips_cross", "maha_score", "nn_score", "nn_dist")


# [RECTIFIE:SEL-A1] Avant : generate_and_evaluate générait, notait et sélectionnait en une passe, sans
#   rien sauvegarder du pool (F.c6:L379-431, S.c7:L361-528) ; parents tirés parmi les latents du jeu
#   AUGMENTÉ (F.c6:L393).
#   Maintenant : generate_pool produit le pool (jusqu'à TARGET×OVERSAMPLE candidats valides par classe),
#   parents tirés parmi les latents de X_real_clean, et enregistre x, z, parents, λ et les TERMES BRUTS.
#   Génération inchangée (λ ~ U(0,25;0,75), bruit 0,15, clamp, seuil 0,05, auto-reconstruction).
#   Raison : les deux critères doivent lire le même pool ; tout doit être recalculable.
@torch.no_grad()
def generate_pool(model, selector, evaluator, bank, mu_clean, y_clean, rec_clean, spk_clean,
                  lpips_cross: Optional[LpipsCross], seed: int, guard=None, verbose: bool = True) -> Dict[int, dict]:
    if guard is not None:
        guard.check(spk_clean, "generate_pool")
    set_seed(seed)
    model.eval(); selector.eval(); evaluator.eval()
    rng = np.random.default_rng(seed)
    target = CFG.TARGET_SYNTH_PER_CLASS * CFG.OVERSAMPLE_FACTOR
    pools = {}
    for cls in (0, 1):
        idx_cls = np.where(np.asarray(y_clean) == cls)[0]
        mu_cls = np.asarray(mu_clean)[idx_cls]
        acc = {k: [] for k in ("x", "z", "parent_a", "parent_b", "lam", "feature_sel") + POOL_TERMS}
        n_rej_std = n_rej_mse = n_generated = rounds = 0
        while len(acc["x"]) < target and rounds < CFG.MAX_SAMPLING_ROUNDS:
            rounds += 1
            ia = rng.integers(0, len(mu_cls), size=CFG.CANDIDATE_BATCH_SIZE)
            ib = rng.integers(0, len(mu_cls), size=CFG.CANDIDATE_BATCH_SIZE)
            lam = rng.uniform(CFG.LAMBDA_LOW, CFG.LAMBDA_HIGH, size=(CFG.CANDIDATE_BATCH_SIZE, 1)).astype(np.float32)
            z_np = (lam * mu_cls[ia] + (1.0 - lam) * mu_cls[ib]) + CFG.LATENT_NOISE_SCALE * rng.standard_normal(
                size=(CFG.CANDIDATE_BATCH_SIZE, CFG.LATENT_DIM)).astype(np.float32)
            z_t = torch.from_numpy(z_np).to(CFG.DEVICE)
            y_t = torch.full((len(z_np),), int(cls), dtype=torch.long, device=CFG.DEVICE)
            x_syn_flat = model.decoder(z_t, y_t).clamp(0.0, 1.0)
            x_syn_flat = torch.where(x_syn_flat < CFG.BG_THRESHOLD, torch.zeros_like(x_syn_flat), x_syn_flat)
            x_syn_img = x_syn_flat.view(-1, 1, CFG.IMG_H, CFG.IMG_W)
            x_rec = model.decoder(model.encoder(x_syn_flat, y_t)[0], y_t).clamp(0.0, 1.0).view(-1, CFG.IMG_H, CFG.IMG_W)
            xs, xr = x_syn_img[:, 0].cpu().numpy(), x_rec.cpu().numpy()
            # [AJOUTE:SEL-A1] Rejet des candidats dégénérés (std < 1e-3 ou MSE d'auto-reconstruction < 1e-12) :
            #   sinon un spectrogramme vide obtient PSNR = 99 dB et SSIM = 1 et domine le critère 1.
            keep = []
            for i in range(len(xs)):
                if len(acc["x"]) + len(keep) >= target:
                    break
                n_generated += 1
                if float(np.std(xs[i])) < CFG.DEGENERATE_STD:
                    n_rej_std += 1; continue
                if float(np.mean((xs[i] - xr[i]) ** 2)) < CFG.DEGENERATE_MSE:
                    n_rej_mse += 1; continue
                keep.append(i)
            if not keep:
                continue
            k = np.asarray(keep)
            xk = x_syn_img[k]
            conf_sel = torch.softmax(selector(xk), dim=1)[:, cls].cpu().numpy()
            conf_eval = torch.softmax(evaluator(xk), dim=1)[:, cls].cpu().numpy()
            feat = selector.f(xk).flatten(1).cpu().numpy()
            lp = lpips_cross(xk, cls) if lpips_cross is not None else np.full(len(k), np.nan, dtype=np.float32)
            maha_s, nn_s, nn_d = bank.components(z_np[k], cls)
            for j, i in enumerate(k):
                acc["x"].append(xs[i]); acc["z"].append(z_np[i]); acc["lam"].append(float(lam[i, 0]))
                acc["parent_a"].append(int(idx_cls[ia[i]])); acc["parent_b"].append(int(idx_cls[ib[i]]))
                acc["psnr"].append(compute_psnr_np(xs[i], xr[i])); acc["ssim"].append(compute_ssim_np(xs[i], xr[i]))
                acc["ssim_ms"].append(compute_ssim_multiscale_mean_np(xs[i], xr[i]))
                acc["conf_sel"].append(float(conf_sel[j])); acc["conf_eval"].append(float(conf_eval[j]))
                acc["lpips_cross"].append(float(lp[j])); acc["maha_score"].append(float(maha_s[j]))
                acc["nn_score"].append(float(nn_s[j])); acc["nn_dist"].append(float(nn_d[j]))
                acc["feature_sel"].append(feat[j])
        n = len(acc["x"])
        pool = {"x": np.asarray(acc["x"], dtype=np.float32).reshape(n, -1),
                "z": np.asarray(acc["z"], dtype=np.float32).reshape(n, CFG.LATENT_DIM),
                "parent_a": np.asarray(acc["parent_a"], dtype=np.int64), "parent_b": np.asarray(acc["parent_b"], dtype=np.int64),
                "parent_a_rec": np.asarray(rec_clean)[np.asarray(acc["parent_a"], dtype=int)] if n else np.array([]),
                "parent_b_rec": np.asarray(rec_clean)[np.asarray(acc["parent_b"], dtype=int)] if n else np.array([]),
                "lam": np.asarray(acc["lam"], dtype=np.float32),
                "feature_sel": np.asarray(acc["feature_sel"], dtype=np.float32).reshape(n, -1),
                "cls": np.full(n, cls, dtype=np.int64)}
        for t in POOL_TERMS:
            pool[t] = np.asarray(acc[t], dtype=np.float32)
        pool["counters"] = {"n_generated": n_generated, "n_rejected_std": n_rej_std, "n_rejected_mse": n_rej_mse,
                            "n_valid": n, "target": target, "rounds": rounds, "shortfall": max(0, target - n)}
        if n < target:
            warnings.warn(f"[SEL-A1] Classe {cls} : {n}/{target} candidats valides après {rounds} tours (MAX_SAMPLING_ROUNDS)")
        if verbose:
            print(f"[POOL] classe {cls} : {pool['counters']}")
        pools[cls] = pool
    return pools


def save_pool(pools: Dict[int, dict], out_dir: Path, meta: dict) -> None:
    for cls, p in pools.items():
        np.savez_compressed(out_dir / f"pool_class{cls}.npz", **{k: v for k, v in p.items() if k != "counters"})
    meta = dict(meta, counters={int(c): p["counters"] for c, p in pools.items()},
                pool_hash={int(c): pool_hash(p) for c, p in pools.items()})
    (out_dir / "pool_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


def load_pool(out_dir: Path) -> Dict[int, dict]:
    pools = {}
    for cls in (0, 1):
        with np.load(Path(out_dir) / f"pool_class{cls}.npz", allow_pickle=False) as d:
            pools[cls] = {k: d[k] for k in d.files}
    return pools


def pool_hash(p: dict) -> str:
    return array_hash(p["x"], p["z"], *[np.nan_to_num(p[t], nan=-1.0) for t in POOL_TERMS])


# ==============================================================================
# 10. SCORES DES DEUX CRITÈRES (T6, SEL-B, SEL-C, SEL-A5)
# ==============================================================================
# [RECTIFIE:SEL-A5] Avant : critère 1 normalisait seulement le PSNR (minmax_scale, F.c6:L422), les autres
#   termes entraient bruts ; critère 2 normalisait tout (normalize_scores, S.c7:L243).
#   Maintenant : min-max PAR CLASSE sur le pool pour TOUS les termes ; 0,5 si constant (comme
#   normalize_scores) mais le cas est journalisé ; NaN (terme non calculé) traité comme constant.
def normalize_scores(values, lower_is_better: bool = False, name: str = "", log: Optional[list] = None):
    v = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(v)
    if not finite.any() or np.nanmax(v) - np.nanmin(v) < 1e-12:
        if log is not None:
            log.append(f"terme '{name}' constant ou non calculé sur le pool (n={len(v)}) → 0,5")
        return np.full(len(v), 0.5)
    vmin, vmax = np.nanmin(v), np.nanmax(v)
    out = (v - vmin) / (vmax - vmin)
    out = np.where(finite, out, 0.5)
    return 1.0 - out if lower_is_better else out


# [DIAGNOSTIC:SEL-F2] Terme normalisé (rapport §2) → terme brut dont on mesure la compression.
TERM_TO_RAW = {"conf": "conf_sel", "lpips": "lpips_cross", "real_nn": "nn_score", "real_full": "real_full"}


def compression_ratio(values) -> float:
    """[DIAGNOSTIC:SEL-F] (p99 − p1)/(max − min) : proche de 0 ⇒ min-max écrasé par des valeurs aberrantes."""
    v = np.asarray(values, dtype=np.float64); v = v[np.isfinite(v)]
    if len(v) == 0 or v.max() - v.min() < 1e-12:
        return float("nan")
    return float((np.quantile(v, 0.99) - np.quantile(v, 0.01)) / (v.max() - v.min()))


def _renorm(w: dict) -> dict:
    w = {k: float(v) for k, v in w.items() if v and v > 0}
    s = sum(w.values())
    return {k: v / s for k, v in w.items()}


def compute_scores(pool: dict, w_recon: Optional[dict] = None, w_util: Optional[dict] = None,
                   real_mode: Optional[str] = None, conf_mode: Optional[str] = None) -> dict:
    r"""Fonction pure : recalculable depuis le fichier du pool.

    S_{\mathrm{recon}}(x_i)=0.20\,\mathcal{N}_c(\mathrm{PSNR}(x_i,\hat{x}_i))+0.25\,\mathcal{N}_c(\mathrm{SSIM}(x_i,\hat{x}_i))
     +0.25\,\mathcal{N}_c(\overline{\mathrm{SSIM}}_{\mathrm{ms}}(x_i,\hat{x}_i))+0.30\,\mathcal{N}_c(\mathrm{Conf}_{\mathrm{sel}}(x_i))

    S_{\mathrm{util}}(x_i)=0.30\,\bar{\mathcal{N}}_c(\mathrm{LPIPS}_{\mathrm{cross}}(x_i))+0.40\,\mathcal{N}_c(\mathrm{Conf}_{\mathrm{sel}}(x_i))+0.30\,\mathcal{N}_c(\mathrm{Real}_{\mathrm{NN}}(z_i))

    N_c = min-max par classe sur le pool ; N̄_c = 1 − N_c (LPIPS : plus bas = meilleur).
    Real_NN = nn_score ; Real_full = 0,5·maha_score + 0,5·nn_score (REAL_MODE).
    CONF_MODE : "score" (terme pondéré), "gate" (Conf ≥ CONF_GATE exigé, poids LPIPS/Real renormalisés),
    "off" (terme retiré, poids renormalisés). conf_eval n'intervient JAMAIS ici.
    """
    w_recon = _renorm(w_recon or CFG.W_RECON)
    w_util = dict(w_util or CFG.W_UTIL)
    real_mode = real_mode or CFG.REAL_MODE
    conf_mode = conf_mode or CFG.CONF_MODE
    log: List[str] = []
    real_full = 0.5 * pool["maha_score"].astype(np.float64) + 0.5 * pool["nn_score"].astype(np.float64)
    N = {
        "psnr": normalize_scores(pool["psnr"], name="psnr", log=log),
        "ssim": normalize_scores(pool["ssim"], name="ssim", log=log),
        "ssim_ms": normalize_scores(pool["ssim_ms"], name="ssim_ms", log=log),
        "conf": normalize_scores(pool["conf_sel"], name="conf_sel", log=log),
        "lpips": normalize_scores(pool["lpips_cross"], lower_is_better=True, name="lpips_cross", log=log),
        "real_nn": normalize_scores(pool["nn_score"], name="nn_score", log=log),
        "real_full": normalize_scores(real_full, name="real_full", log=log),
    }
    N["real"] = N["real_nn"] if real_mode == "nn_only" else N["real_full"]
    recon = sum(w * N[k] for k, w in w_recon.items())
    gate_mask = np.ones(len(recon), dtype=bool)
    if conf_mode in ("gate", "off"):
        w_util.pop("conf", None)
        if conf_mode == "gate":
            gate_mask = pool["conf_sel"] >= CFG.CONF_GATE
    w_util = _renorm(w_util)
    util = sum(w * N[k] for k, w in w_util.items())
    util = np.where(gate_mask, util, -np.inf)
    comp = {t: compression_ratio(pool[t]) for t in ("psnr", "ssim", "ssim_ms", "conf_sel", "lpips_cross", "maha_score", "nn_score")}
    comp["real_full"] = compression_ratio(real_full)   # [DIAGNOSTIC:SEL-F2]
    return {"recon": np.asarray(recon, dtype=np.float64), "util": np.asarray(util, dtype=np.float64), "N": N,
            "gate_mask": gate_mask, "log": log, "compression": comp,
            "weights": {"recon": w_recon, "util": w_util}, "real_mode": real_mode, "conf_mode": conf_mode}


# ------------------------------------------------------------------------------
# Pénalité φ_FD d'origine — ABLATION SEULEMENT (D3)
# ------------------------------------------------------------------------------
# [SUPPRIME:SEL-C] φ_FD retirée de la sélection (S.c7:L496-511) ; conservée ci-dessous sous fd_aux_* pour
#   l'ablation (--with_legacy_fd). La FD ne sert plus qu'en évaluation, avec l'évaluateur indépendant.
def fd_aux_frechet(a, b, reg: float = 0.0) -> Tuple[float, dict]:
    """Distance de Fréchet sur features (code de compute_fad, S.c7:L251-260) + infos de stabilité."""
    from scipy.linalg import sqrtm
    mu_a, mu_b = a.mean(0), b.mean(0)
    s_a, s_b = np.cov(a.T), np.cov(b.T)
    if reg > 0:
        s_a = s_a + reg * np.eye(len(s_a)); s_b = s_b + reg * np.eye(len(s_b))
    cs = sqrtm(s_a @ s_b)
    imag = float(np.max(np.abs(cs.imag))) if np.iscomplexobj(cs) else 0.0
    cs = cs.real if np.iscomplexobj(cs) else cs
    diff = mu_a - mu_b
    fd = float(diff @ diff + np.trace(s_a + s_b - 2 * cs))
    return fd, {"imag_discarded": imag, "rank_a": int(np.linalg.matrix_rank(s_a)), "rank_b": int(np.linalg.matrix_rank(s_b)),
                "dim": int(len(s_a))}


def fd_aux_penalty_from_delta(delta, slope: Optional[float] = None):
    slope = CFG.LEGACY_FD_SLOPE if slope is None else slope
    return 1.0 / (1.0 + np.exp(slope * np.asarray(delta, dtype=np.float64)))


def fd_aux_deltas(real_feat, selected_feat, cand_feat, reg: float = 0.0):
    current, info = fd_aux_frechet(real_feat, selected_feat, reg)   # calculé UNE fois (constante)
    deltas, imags = np.zeros(len(cand_feat)), np.zeros(len(cand_feat))
    for i, f in enumerate(cand_feat):
        fd_i, inf_i = fd_aux_frechet(real_feat, np.vstack([selected_feat, f[None]]), reg)
        deltas[i], imags[i] = fd_i - current, inf_i["imag_discarded"]
    return deltas, dict(info, current_fd=current, imag_discarded_max=float(max(imags.max(initial=0), info["imag_discarded"])))


# [AJOUTE:SEL-F] Variante rapide et exacte de fd_aux_deltas pour la stabilité bootstrap (20 × pool) :
#   tr √(Σa·Σb) = Σ √λ(Σa^½·Σb·Σa^½) pour Σ symétriques positives, et ajout d'un candidat = mise à jour
#   de rang 1 de la covariance. Évite 20 × 3 000 appels à sqrtm (plusieurs heures sur le CPU de Colab).
#   Valeurs propres négatives d'arrondi tronquées à 0 (au lieu d'écarter une partie imaginaire).
def fd_aux_deltas_fast(real_feat, selected_feat, cand_feat):
    real_feat, selected_feat = np.asarray(real_feat, np.float64), np.asarray(selected_feat, np.float64)
    mu_a, S_a = real_feat.mean(0), np.cov(real_feat.T)
    w, V = np.linalg.eigh(S_a)
    Sa_half = (V * np.sqrt(np.clip(w, 0, None))) @ V.T
    n = len(selected_feat)
    m = selected_feat.mean(0)
    scatter = (selected_feat - m).T @ (selected_feat - m)
    A = Sa_half @ scatter @ Sa_half
    tr_a, tr_scatter = np.trace(S_a), np.trace(scatter)

    def fd(mu_b, tr_b, M):
        ev = np.clip(np.linalg.eigvalsh(M), 0, None)
        d = mu_a - mu_b
        return float(d @ d + tr_a + tr_b - 2 * np.sqrt(ev).sum())

    current = fd(m, tr_scatter / (n - 1), A / (n - 1))
    out = np.zeros(len(cand_feat))
    for i, x in enumerate(np.asarray(cand_feat, np.float64)):
        dx = x - m
        u = Sa_half @ dx
        c = n / (n + 1)
        out[i] = fd(m + dx / (n + 1), (tr_scatter + c * dx @ dx) / n, (A + c * np.outer(u, u)) / n) - current
    return out


def fd_aux_two_pass_scores(pool: dict, real_feat_cls: np.ndarray, k: int, reg: float = 0.0) -> dict:
    """Critère 2 d'origine (S.c7) : passe 1 = 0,25·N̄(LPIPS)+0,35·N(Conf)+0,25·N(Real_full) ; top-k figé ;
    passe 2 : + 0,15·N(φ), φ = 1/(1+exp(5·ΔFD_aux)). Real calculé sur la banque CORRIGÉE."""
    s = compute_scores(pool)
    W = CFG.LEGACY_W
    base = W["lpips"] * s["N"]["lpips"] + W["conf"] * s["N"]["conf"] + W["real"] * s["N"]["real_full"]
    top = np.argsort(-base, kind="stable")[:k]
    deltas, info = fd_aux_deltas(real_feat_cls, pool["feature_sel"][top], pool["feature_sel"], reg)
    phi = fd_aux_penalty_from_delta(deltas)
    final = base + W["fd"] * normalize_scores(phi, name="phi_fd")
    return {"score": final, "base": base, "delta": deltas, "phi": phi, "info": info, "top_pass1": top}


# ==============================================================================
# 11. SÉLECTION AVEC DIVERSITÉ ET CONTRÔLES (T7, SEL-A4, SEL-A6)
# ==============================================================================
# [AJOUTE:SEL-A4] Étape de diversité décrite dans le papier (ε = 0,05) absente du code d'origine.
# [DECISION:SEL-A4] Distance cosinus sur z ; ε = DIVERSITY_EPS ; complément sans ε si < k retenus.
def select_topk_with_diversity(scores, z, k: int, eps: Optional[float] = None) -> Tuple[np.ndarray, dict]:
    """Sélection gloutonne par score décroissant ; un candidat est écarté si sa distance cosinus (sur z) à un
    candidat déjà retenu est < ε. [SEL-A4b] Effet mesuré au split 42 avec ε ≈ 0,10 : au plus ~8 % des k écartés
    (recon, classe 0), ~1 % pour util. L'étape est active mais marginale : elle ne corrige pas le déficit de
    diversité des sélections et ne « garantit » pas une couverture sans redondance."""
    eps = CFG.DIVERSITY_EPS if eps is None else eps
    scores = np.asarray(scores, dtype=np.float64)
    k = min(k, len(scores))
    order = np.argsort(-scores, kind="stable")
    zn = np.asarray(z, dtype=np.float64)
    zn = zn / np.maximum(np.linalg.norm(zn, axis=1, keepdims=True), 1e-12)
    sel = np.empty(k, dtype=np.int64); n_sel = 0
    n_rej_eps = n_skipped_gate = 0
    taken = np.zeros(len(scores), dtype=bool)
    for i in order:
        if n_sel >= k:
            break
        if not np.isfinite(scores[i]):
            n_skipped_gate += 1; continue
        if n_sel and 1.0 - float(np.max(zn[sel[:n_sel]] @ zn[i])) < eps:
            n_rej_eps += 1; continue
        sel[n_sel] = i; n_sel += 1; taken[i] = True
    n_fill = 0
    for i in order:  # complément sans critère ε (les candidats filtrés par la porte viennent en dernier)
        if n_sel >= k:
            break
        if not taken[i]:
            sel[n_sel] = i; n_sel += 1; taken[i] = True; n_fill += 1
    n_fill_gated = int(np.sum(~np.isfinite(scores[sel[:n_sel]])))
    # [DIAGNOSTIC:SEL-F2] n_excluded_pool : candidats exclus par la porte (score −inf) comptés sur TOUT le pool ;
    #   n_filled_gated ne compte que ceux qui finissent quand même sélectionnés (complément).
    return sel[:n_sel], {"k": k, "eps": eps, "n_selected": int(n_sel), "n_rejected_eps": int(n_rej_eps),
                         "frac_rejected_eps": float(n_rej_eps / max(k, 1)),
                         "n_excluded_pool": int(np.sum(~np.isfinite(scores))),
                         "n_filled_without_eps": int(n_fill), "n_filled_gated": n_fill_gated,
                         "n_skipped_gate_first_pass": int(n_skipped_gate)}


def cosine_nn_distances(z) -> np.ndarray:
    zn = np.asarray(z, dtype=np.float64)
    zn = zn / np.maximum(np.linalg.norm(zn, axis=1, keepdims=True), 1e-12)
    d = 1.0 - zn @ zn.T
    np.fill_diagonal(d, np.inf)
    return d.min(axis=1)


def cosine_nn_percentiles(z, qs=(1, 5, 25, 50, 75, 95, 99)) -> dict:
    nn = cosine_nn_distances(z)
    return {f"p{q}": float(np.percentile(nn, q)) for q in qs}


FROZEN_RULE_MISMATCH = "RÈGLE FIGÉE ≠ DIAGNOSTIC DE CE SPLIT"


# [RECTIFIE:SEL-H2] Avant (SEL-H) : règles ré-évaluées split par split (le critère pouvait changer d'un split à
#   l'autre). Maintenant : règles lues dans frozen_rules.json, identiques pour tous les splits. Les diagnostics
#   du split (SELECTOR_VALID, ρ(SSIM, SSIM_ms)) sont calculés, affichés, et signalés s'ils contredisent une règle,
#   sans changer la sélection. Aucune donnée de test.
def selection_rules(pools: Dict[int, dict], validity: dict, split_id: Optional[int] = None) -> dict:
    from scipy.stats import spearmanr
    fr = load_frozen_rules()
    rho = {c: float(spearmanr(p["ssim"], p["ssim_ms"], nan_policy="omit")[0]) for c, p in pools.items()}
    drop_ms = fr["ssim_ms"] == "removed"
    conf_off = fr["conf"] == "removed"
    scope = list(fr["conf_scope"]) if conf_off else []
    w_util = {("real" if k.startswith("real") else k): float(v) for k, v in fr["w_util"].items()}
    real_mode = "full" if "real_full" in fr["w_util"] else "nn_only"
    conf_mode_util = "off" if conf_off and "util" in scope else CFG.CONF_MODE
    assert abs(float(fr["eps"]) - CFG.DIVERSITY_EPS) < 1e-12,         f"[SEL-A4b] ε de frozen_rules.json ({fr['eps']}) ≠ CFG.DIVERSITY_EPS ({CFG.DIVERSITY_EPS})"
    eps = {c: float(fr["eps"]) for c in pools}
    finite = [abs(r) for r in rho.values() if np.isfinite(r)]
    mismatches = []
    if conf_off and validity["SELECTOR_VALID"]:
        mismatches.append("Conf retiré (règle figée) alors que SELECTOR_VALID = True sur ce split")
    if not conf_off and not validity["SELECTOR_VALID"]:
        mismatches.append("Conf gardé (règle figée) alors que SELECTOR_VALID = False sur ce split")
    if drop_ms and finite and max(finite) <= CFG.MS_SSIM_RHO_MAX:
        mismatches.append(f"SSIM_ms retiré (règle figée) alors que max |ρ(SSIM, SSIM_ms)| = {max(finite):.3f} ≤ {CFG.MS_SSIM_RHO_MAX}")
    if not drop_ms and finite and max(finite) > CFG.MS_SSIM_RHO_MAX:
        mismatches.append(f"SSIM_ms gardé (règle figée) alors que max |ρ(SSIM, SSIM_ms)| = {max(finite):.3f} > {CFG.MS_SSIM_RHO_MAX}")
    for m in mismatches:
        warnings.warn(f"[SEL-H2] {FROZEN_RULE_MISMATCH} : {m} (sélection inchangée)")
        print(f"\n!!! {FROZEN_RULE_MISMATCH} : {m} — la sélection suit la règle figée !!!\n")
    role = None if split_id is None else ("calibration" if split_id == fr["calibration_split"] else "confirmation")
    return {"source": "frozen_rules.json", "frozen_rules_sha256": frozen_rules_sha256(), "calibration_split": fr["calibration_split"],
            "role": role, "drop_ssim_ms": drop_ms, "conf_off": conf_off, "conf_scope": scope,
            "w_recon": _renorm(fr["w_recon"]), "w_util": w_util, "real_mode": real_mode, "conf_mode_util": conf_mode_util,
            "eps": eps, "eps_rule": "fixed",
            "split_diagnostics": {"note": "informatif : n'influence pas la sélection",
                                  "selector_valid": bool(validity["SELECTOR_VALID"]), "rho_ssim_ssim_ms": rho,
                                  "mismatches": mismatches}}


def default_rules(pools: Dict[int, dict]) -> dict:
    """Règles neutres (configuration telle quelle) : comportement antérieur à SEL-H."""
    return {"source": "CFG", "role": None, "drop_ssim_ms": False, "conf_off": False, "conf_scope": [],
            "w_recon": _renorm(CFG.W_RECON), "w_util": dict(CFG.W_UTIL), "real_mode": CFG.REAL_MODE,
            "conf_mode_util": CFG.CONF_MODE, "eps": {c: float(CFG.DIVERSITY_EPS) for c in pools}, "eps_rule": "fixed",
            "split_diagnostics": {}}


def main_scores(pool: dict, rules: dict) -> dict:
    """Scores des deux variantes principales sous les règles du split (recalculables depuis le pool)."""
    return compute_scores(pool, w_recon=rules["w_recon"], w_util=rules["w_util"], conf_mode=rules["conf_mode_util"],
                          real_mode=rules.get("real_mode"))


def _perturbed(w: dict, term: str, delta: float) -> dict:
    w = dict(w); w[term] = max(0.0, w[term] + delta)
    return _renorm(w)


# [AJOUTE:SEL-A6] Contrôles (random_s*, first500) et ablations, tous lus depuis le MÊME pool.
#   [RECTIFIE:SEL-H] Les variantes principales suivent les règles du split (selection_rules) ; les définitions
#   de la configuration avant règles restent disponibles en ablation (recon_cfg, util_cfg) ; ε par classe.
def build_variants(pools: Dict[int, dict], k: int, seed: int, with_legacy_fd: bool = False,
                   real_feat_by_class: Optional[Dict[int, np.ndarray]] = None,
                   rules: Optional[dict] = None) -> Tuple[dict, dict]:
    """Renvoie (variants, extra) ; variants[name][cls] = (indices, info) ; extra = diagnostics legacy."""
    rules = rules or default_rules(pools)
    main, abl = {}, {}
    cm, rm = rules["conf_mode_util"], rules.get("real_mode") or CFG.REAL_MODE
    w_eff = {k_: v for k_, v in rules["w_util"].items() if not (cm == "off" and k_ == "conf")}
    defs_util = {"util_conf_gate": dict(w_util=rules["w_util"], conf_mode="gate", real_mode=rm),
                 "util_real_full": dict(w_util=rules["w_util"], real_mode="full", conf_mode=cm),
                 "util_noLPIPS": dict(w_util={k_: v for k_, v in w_eff.items() if k_ != "lpips"}, conf_mode=cm, real_mode=rm),
                 "util_noReal": dict(w_util={k_: v for k_, v in w_eff.items() if k_ != "real"}, conf_mode=cm, real_mode=rm)}
    if cm != "off":
        defs_util["util_conf_off"] = dict(w_util=rules["w_util"], conf_mode="off", real_mode=rm)
    for term in w_eff:
        for sign, d in (("plus", CFG.WEIGHT_PERTURBATION), ("minus", -CFG.WEIGHT_PERTURBATION)):
            defs_util[f"util_w_{term}_{sign}"] = dict(w_util=_perturbed(w_eff, term, d), conf_mode=cm, real_mode=rm)
    if cm != CFG.CONF_MODE:
        defs_util["util_cfg"] = dict(conf_mode=CFG.CONF_MODE)
    defs_recon = {"recon_noMS": {k_: v for k_, v in CFG.W_RECON.items() if k_ != "ssim_ms"}}
    if rules["w_recon"] != _renorm(CFG.W_RECON):
        defs_recon["recon_cfg"] = dict(CFG.W_RECON)
    defs_recon = {n_: w for n_, w in defs_recon.items() if _renorm(w) != rules["w_recon"]}
    extra = {"legacy_fd": {}}
    for cls, p in pools.items():
        n = len(p["x"]); kk = min(k, n)
        eps = rules["eps"][cls]
        s = main_scores(p, rules)
        main.setdefault("recon", {})[cls] = select_topk_with_diversity(s["recon"], p["z"], kk, eps)
        main.setdefault("util", {})[cls] = select_topk_with_diversity(s["util"], p["z"], kk, eps)
        for j in range(CFG.N_RANDOM_SEEDS):   # [RECTIFIE:SEL-N] préfixe d'une permutation fixe (avant : choice sans remise)
            r = np.sort(random_permutation(n, seed, j, cls)[:kk])
            main.setdefault(f"random_s{j}", {})[cls] = (r, {"k": kk, "n_selected": kk})
        main.setdefault("first500", {})[cls] = (np.arange(kk), {"k": kk, "n_selected": kk})
        for name, w in defs_recon.items():
            abl.setdefault(name, {})[cls] = select_topk_with_diversity(compute_scores(p, w_recon=w)["recon"], p["z"], kk, eps)
        for name, kw in defs_util.items():
            abl.setdefault(name, {})[cls] = select_topk_with_diversity(compute_scores(p, **kw)["util"], p["z"], kk, eps)
        if with_legacy_fd:
            rf = real_feat_by_class[cls]
            leg = fd_aux_two_pass_scores(p, rf, kk, reg=0.0)
            leg_reg = fd_aux_two_pass_scores(p, rf, kk, reg=CFG.FD_EPS)
            abl.setdefault("util_legacy_fd", {})[cls] = select_topk_with_diversity(leg["score"], p["z"], kk, eps)
            extra["legacy_fd"][cls] = {"plain": leg, "regularized": leg_reg}
    return {"main": main, "ablation": abl}, extra


def export_variant(out_dir: Path, name: str, pools: Dict[int, dict], sel: Dict[int, tuple]) -> dict:
    X, y, z, pidx, pcls = [], [], [], [], []
    for cls in (0, 1):
        idx = sel[cls][0]
        X.append(pools[cls]["x"][idx]); y.append(np.full(len(idx), cls)); z.append(pools[cls]["z"][idx])
        pidx.append(idx); pcls.append(np.full(len(idx), cls))
    X = np.concatenate(X).astype(np.float32)
    rec = {"X": X, "y": np.concatenate(y).astype(np.int64), "z": np.concatenate(z).astype(np.float32),
           "pool_index": np.concatenate(pidx).astype(np.int64), "pool_class": np.concatenate(pcls).astype(np.int64),
           "variant": np.array(name)}
    np.savez_compressed(out_dir / f"synthetic_{name}.npz", **rec)
    return {"n": int(len(X)), "n_per_class": {c: int(len(sel[c][0])) for c in (0, 1)},
            "hash": array_hash(rec["X"], rec["pool_index"]),
            "filters": {c: sel[c][1] for c in (0, 1)}}


# ==============================================================================
# 11b. BALAYAGE DE N (T14, SEL-N)
# ==============================================================================
# [AJOUTE:SEL-N] Liste ordonnée complète : glouton avec ε sur TOUT le pool (acceptés d'abord, dans l'ordre du
#   score), puis le reste dans l'ordre du score (drapeau no_eps), candidats exclus par la porte en dernier.
#   Le préfixe de longueur k est exactement la sélection de select_topk_with_diversity(k) : ensembles emboîtés.
def select_ranked_list(scores, z, eps: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    eps = CFG.DIVERSITY_EPS if eps is None else eps
    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-scores, kind="stable")
    zn = np.asarray(z, dtype=np.float64)
    zn = zn / np.maximum(np.linalg.norm(zn, axis=1, keepdims=True), 1e-12)
    max_sim = np.full(len(scores), -np.inf)
    accepted, rest = [], []
    for i in order:
        if np.isfinite(scores[i]) and (not accepted or 1.0 - max_sim[i] >= eps):
            accepted.append(i)
            np.maximum(max_sim, zn @ zn[i], out=max_sim)
        else:
            rest.append(i)
    rank = np.asarray(accepted + rest, dtype=np.int64)
    no_eps = np.zeros(len(rank), dtype=bool); no_eps[len(accepted):] = True
    return rank, no_eps


def random_permutation(n: int, seed: int, j: int, cls: int) -> np.ndarray:
    """Permutation fixe par (graine, j, classe) : random_s{j} de taille k = son préfixe de longueur k."""
    return np.random.default_rng(seed + 100 + j + 1000 * cls).permutation(n)


SWEEP_MAIN = ("recon", "util")
SWEEP_AT_TARGET = ("recon_cfg", "util_cfg")


def n_sweep_selections(pools: Dict[int, dict], rules: dict, seed: int, grid=None) -> dict:
    """[AJOUTE:SEL-N] Indices du pool par (variante, N, classe), sans régénérer de candidats.
    N = 0 : réels seuls (aucun indice) ; N ≥ taille du pool : `pool_all` (pool entier, sans sélection) ;
    recon_cfg / util_cfg seulement à N = TARGET_SYNTH_PER_CLASS (point de fonctionnement fixé à l'avance)."""
    grid = list(CFG.N_SWEEP if grid is None else grid)
    n_pool = min(len(p["x"]) for p in pools.values())
    w_recon_cfg = _renorm(CFG.W_RECON)
    ranked, sel = {}, {}
    for cls, p in pools.items():
        s = main_scores(p, rules)
        e = rules["eps"][cls]
        ranked[("recon", cls)] = select_ranked_list(s["recon"], p["z"], e)
        ranked[("util", cls)] = select_ranked_list(s["util"], p["z"], e)
        ranked[("recon_cfg", cls)] = select_ranked_list(compute_scores(p, w_recon=w_recon_cfg)["recon"], p["z"], e)
        ranked[("util_cfg", cls)] = select_ranked_list(compute_scores(p, conf_mode=CFG.CONF_MODE)["util"], p["z"], e)
        for j in range(CFG.N_RANDOM_SEEDS):
            ranked[(f"random_s{j}", cls)] = (random_permutation(len(p["x"]), seed, j, cls), np.zeros(len(p["x"]), bool))
    for N in grid:
        if N == 0:
            sel[("reals_only", 0)] = {c: np.zeros(0, np.int64) for c in pools}
        elif N >= n_pool:
            sel[("pool_all", N)] = {c: np.arange(len(p["x"]), dtype=np.int64) for c, p in pools.items()}
        else:
            names = list(SWEEP_MAIN) + [f"random_s{j}" for j in range(CFG.N_RANDOM_SEEDS)]
            if N == CFG.TARGET_SYNTH_PER_CLASS:
                names += list(SWEEP_AT_TARGET)
            for v in names:
                sel[(v, N)] = {c: ranked[(v, c)][0][:N] for c in pools}
    return {"selections": sel, "ranked": ranked, "grid": grid, "n_pool": n_pool}


def _sweep_key(variant: str, N: int, cls: int) -> str:
    return f"{variant}__N{N}__c{cls}"


def save_n_sweep(out_dir: Path, sweep: dict) -> None:
    """[AJOUTE:SEL-N] Indices seulement (pas de spectrogrammes) : selections_N.npz + listes ordonnées complètes."""
    arrs = {_sweep_key(v, N, c): idx.astype(np.int64) for (v, N), d in sweep["selections"].items() for c, idx in d.items()}
    for (v, c), (rank, no_eps) in sweep["ranked"].items():
        arrs[f"rank__{v}__c{c}"] = rank.astype(np.int64)
        arrs[f"no_eps__{v}__c{c}"] = no_eps
    np.savez_compressed(Path(out_dir) / "selections_N.npz", **arrs)


def load_synthetic(split_dir, variant: str, N: int) -> Tuple[np.ndarray, np.ndarray]:
    """[AJOUTE:SEL-N] Rend (X, y) d'une combinaison du balayage depuis pool_class{c}.npz et selections_N.npz.
    X : (n, IMG_H·IMG_W) float32, comme synthetic_*.npz ; N = 0 (reals_only) : tableaux vides."""
    split_dir = Path(split_dir)
    with np.load(split_dir / "selections_N.npz") as s:
        keys = {c: _sweep_key(variant, N, c) for c in (0, 1)}
        missing = [k for k in keys.values() if k not in s.files]
        if missing:
            raise KeyError(f"[SEL-N] combinaison absente de selections_N.npz : {missing}")
        idx = {c: s[k] for c, k in keys.items()}
    X, y = [], []
    for c in (0, 1):
        with np.load(split_dir / f"pool_class{c}.npz") as p:
            x = p["x"]
            X.append(x[idx[c]].reshape(len(idx[c]), int(np.prod(x.shape[1:]))).astype(np.float32))
            y.append(np.full(len(idx[c]), c, np.int64))
    return np.concatenate(X), np.concatenate(y)


def n_sweep_manifest(sweep: dict, n_real_per_class: Dict[int, int], split_id: int, frozen: str) -> dict:
    """[AJOUTE:SEL-N] Combinaisons que le code de classification doit parcourir (ratio synthétique : réel par classe)."""
    combos = []
    for (v, N), d in sweep["selections"].items():
        n_c = {int(c): int(len(idx)) for c, idx in d.items()}
        combos.append({"variant": v, "N": int(N), "n_per_class": n_c,
                       "ratio_synth_real": {int(c): n_c[c] / max(n_real_per_class[c], 1) for c in n_c},
                       "keys": {int(c): _sweep_key(v, N, c) for c in n_c},
                       "operating_point": bool(N == CFG.TARGET_SYNTH_PER_CLASS)})
    return {"split_id": split_id, "config_hash": frozen, "grid": sweep["grid"], "n_pool_per_class": sweep["n_pool"],
            "n_real_train_per_class": {int(c): int(n) for c, n in n_real_per_class.items()},
            "operating_point_N": CFG.TARGET_SYNTH_PER_CLASS,
            "rule": "N = TARGET_SYNTH_PER_CLASS est le point de fonctionnement fixé à l'avance ; le balayage est une "
                    "analyse de sensibilité ; N n'est jamais choisi d'après le test.",
            "loader": "cbvae_core.load_synthetic(split_dir, variant, N)", "combinations": combos}


def n_sweep_quality(ctx: "QualityContext", sweep: dict) -> dict:
    """[DIAGNOSTIC:SEL-N] Métriques d'ensemble (§5) pour chaque (variante, N) ; N = 0 : réels seuls."""
    res = {}
    for (v, N), d in sweep["selections"].items():
        res[f"{v}__N{N}"] = {"variant": v, "N": int(N),
                             "quality": ctx.describe_reals() if N == 0 else ctx.describe(d)}
    return res


def write_n_sweep_report(out_dir: Path, sweep: dict, q: dict, split_id: int, frozen: str, notes: dict) -> None:
    L = [f"# Balayage de N — split {split_id}", "", f"Configuration gelée : `{frozen[:16]}…`", "",
         f"N = {CFG.TARGET_SYNTH_PER_CLASS} par classe est le point de fonctionnement fixé à l'avance. Ce balayage est une "
         "analyse de sensibilité : N n'est jamais choisi d'après ces chiffres (mesurés contre le test).", "",
         f"_{notes['shared_evaluator']}_", ""]
    by_N: Dict[int, List[str]] = {}
    for key, r in q.items():
        by_N.setdefault(r["N"], []).append(key)
    for N in sorted(by_N):
        keys = by_N[N]
        if N == 0:
            L += [f"## N = 0 (réels seuls)", ""]
            L += quality_table_lines([], None, q[keys[0]]["quality"]["total"]) + [""]
            continue
        title = f"## N = {N} par classe" + (" (pool entier, sans sélection)" if any(q[k]["variant"] == "pool_all" for k in keys) else "")
        rows = [(q[k]["variant"], q[k]["quality"]["total"]) for k in keys if not q[k]["variant"].startswith("random_s")]
        rnd = [q[k]["quality"] for k in keys if q[k]["variant"].startswith("random_s")]
        L += [title, ""] + quality_table_lines(rows, rnd or None, None) + [""]
    (Path(out_dir) / "n_sweep_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ==============================================================================
# 12. DIAGNOSTICS ET RAPPORT (T8, SEL-F)
# ==============================================================================
def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


SPEARMAN_TERMS = ("psnr", "ssim", "ssim_ms", "conf_sel", "lpips_cross", "maha_score", "nn_score")


def spearman_matrix(pool: dict) -> dict:
    """[DIAGNOSTIC:SEL-F] Matrice de Spearman des termes bruts sur le pool (NaN si terme non calculé)."""
    import pandas as pd
    df = pd.DataFrame({t: np.asarray(pool[t], dtype=np.float64) for t in SPEARMAN_TERMS})
    return df.corr(method="spearman").to_dict()


def jaccard(a, b) -> float:
    a, b = set(np.asarray(a).tolist()), set(np.asarray(b).tolist())
    return len(a & b) / max(len(a | b), 1)


def jaccard_total(sel_a: dict, sel_b: dict) -> float:
    inter = sum(len(set(sel_a[c][0].tolist()) & set(sel_b[c][0].tolist())) for c in (0, 1))
    union = sum(len(set(sel_a[c][0].tolist()) | set(sel_b[c][0].tolist())) for c in (0, 1))
    return inter / max(union, 1)


def overlap_diagnostics(variants: dict) -> dict:
    """[DIAGNOSTIC:SEL-F] Recouvrement (Jaccard) avec `util`, par classe et au total."""
    main, abl = variants["main"], variants["ablation"]
    ref = main["util"]
    out = {}
    pairs = {"recon": main["recon"], "first500": main["first500"], **abl}
    for name, sel in pairs.items():
        out[name] = {**{f"class{c}": jaccard(sel[c][0], ref[c][0]) for c in (0, 1)}, "total": jaccard_total(sel, ref)}
    rnd = [jaccard_total(main[f"random_s{j}"], ref) for j in range(CFG.N_RANDOM_SEEDS)]
    out["random_s*"] = {"total_mean": float(np.mean(rnd)), "total_std": float(np.std(rnd)), "per_seed": rnd}
    out["recon_vs_util_reference"] = "Jaccard(variante, util)"
    return out


def legacy_fd_diagnostics(extra: dict, pools: dict, real_feat_by_class: dict, seed: int) -> dict:
    """[DIAGNOSTIC:SEL-F] φ_FD d'origine : distribution de ΔFD, part |ΔFD| < 1e-6, partie imaginaire écartée,
    rang des covariances, stabilité du classement sur LEGACY_FD_BOOTSTRAP rééchantillonnages des références."""
    from scipy.stats import spearmanr
    out = {}
    rng = np.random.default_rng(seed)
    for cls, d in extra.get("legacy_fd", {}).items():
        res = {}
        for variant, leg in d.items():
            delta = leg["delta"]
            res[variant] = {"delta_percentiles": {f"p{q}": float(np.percentile(delta, q)) for q in (0, 1, 5, 25, 50, 75, 95, 99, 100)},
                            "share_abs_delta_lt_1e-6": float(np.mean(np.abs(delta) < 1e-6)),
                            "imag_discarded_max": leg["info"]["imag_discarded_max"],
                            "rank_real_cov": leg["info"]["rank_a"], "rank_selected_cov": leg["info"]["rank_b"],
                            "feature_dim": leg["info"]["dim"], "current_fd": leg["info"]["current_fd"]}
        leg = d["plain"]
        rf = real_feat_by_class[cls]; sel_feat = pools[cls]["feature_sel"][leg["top_pass1"]]
        rhos = []
        for _ in range(CFG.LEGACY_FD_BOOTSTRAP):
            boot = rf[rng.integers(0, len(rf), size=len(rf))]
            db = fd_aux_deltas_fast(boot, sel_feat, pools[cls]["feature_sel"])
            rhos.append(float(spearmanr(db, leg["delta"]).statistic))
        res["ranking_stability_spearman"] = {"mean": float(np.nanmean(rhos)), "min": float(np.nanmin(rhos)), "n": len(rhos),
                                             "method": "fd_aux_deltas_fast (valeurs propres, exacte)"}
        out[int(cls)] = res
    return out


def _fd_eval(a, b, eps):
    return fd_aux_frechet(a, b, reg=eps)[0]


# [DIAGNOSTIC:SEL-F2] FD rapide entre statistiques (μ, Σ) : tr √(Σa·Σb) = Σ √λ(Σa^½ Σb Σa^½) (exacte pour Σ ≥ 0).
def _gauss_stats(F_, reg):
    F_ = np.asarray(F_, np.float64)
    S = np.cov(F_.T) + reg * np.eye(F_.shape[1])
    w, V = np.linalg.eigh(S)
    return {"mu": F_.mean(0), "S": S, "half": (V * np.sqrt(np.clip(w, 0, None))) @ V.T, "tr": float(np.trace(S))}


def _fd_stats(a: dict, b: dict) -> float:
    ev = np.clip(np.linalg.eigvalsh(a["half"] @ b["S"] @ a["half"]), 0, None)
    d = a["mu"] - b["mu"]
    return float(d @ d + a["tr"] + b["tr"] - 2 * np.sqrt(ev).sum())


def mel_band_stats(X) -> np.ndarray:
    """[DIAGNOSTIC:SEL-F2] Statistiques NON apprises : moyenne et écart-type de chaque bande mel sur le temps (2 × IMG_H)."""
    X = np.asarray(X, np.float32).reshape(-1, CFG.IMG_H, CFG.IMG_W)
    return np.concatenate([X.mean(axis=2), X.std(axis=2)], axis=1)


# [RECTIFIE:SEL-F2] Avant : _mean_pairwise prenait les 500 PREMIÈRES lignes (F_[:500]) ; pour un ensemble
#   empilé [classe 0 ; classe 1], c'étaient 500 lignes de la classe 0 seulement (pool et first500 identiques,
#   réels = deux classes ⇒ comparaison faussée). Maintenant : sous-échantillon aléatoire de taille fixe
#   (DIVERSITY_SUBSAMPLE, graine fixe) sur tout l'ensemble, distance euclidienne moyenne par paires, IC bootstrap
#   (paires d'un même point exclues).
def diversity_stats(F_, seed: int, n_sub: Optional[int] = None, n_boot: Optional[int] = None) -> dict:
    from scipy.spatial.distance import pdist, squareform
    n_sub = CFG.DIVERSITY_SUBSAMPLE if n_sub is None else n_sub
    n_boot = CFG.EVAL_BOOTSTRAP_N if n_boot is None else n_boot
    F_ = np.asarray(F_, np.float64)
    if len(F_) < 2:
        return {"mean": float("nan"), "ci95": [float("nan"), float("nan")], "n_used": int(len(F_))}
    rng = np.random.default_rng(seed)
    if len(F_) > n_sub:
        F_ = F_[np.sort(rng.choice(len(F_), size=n_sub, replace=False))]
    D = squareform(pdist(F_)); m = len(F_)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, m, size=m)
        mask = idx[:, None] != idx[None, :]
        if mask.any():
            boots.append(float(D[np.ix_(idx, idx)][mask].mean()))
    lo, hi = (np.quantile(boots, [0.025, 0.975]) if boots else (float("nan"), float("nan")))
    return {"mean": float(D[np.triu_indices(m, 1)].mean()), "ci95": [float(lo), float(hi)], "n_used": int(m)}


class QualityContext:
    """[DIAGNOSTIC:SEL-F2] Outils d'évaluation INDÉPENDANTS de la sélection, calculés une fois par split :
    features de l'évaluateur (PCA ajustée sur X_real_clean), statistiques mel non apprises (PCA ajustée sur
    X_real_clean), rééchantillonnages bootstrap des locuteurs de test. Descriptif : ne choisit aucune variante.
    Exige une configuration gelée (règle 6)."""

    def __init__(self, pools, evaluator, bank, X_real_clean, y_real_clean, X_test, y_test, speaker_test,
                 cfg_frozen_hash, seed: int):
        from sklearn.decomposition import PCA
        assert cfg_frozen_hash == config_hash(), "[Règle 6] La configuration a changé depuis le gel : calcul sur le test refusé"
        self.pools, self.bank, self.seed, self.eps = pools, bank, seed, CFG.FD_EPS
        self.y_real, self.y_test = np.asarray(y_real_clean), np.asarray(y_test)
        f_real = evaluator_features(evaluator, X_real_clean)
        n_comp = int(min(CFG.EVAL_PCA_DIM, len(f_real) - 1, f_real.shape[1]))
        pca = PCA(n_components=n_comp, random_state=0).fit(f_real)
        s_real = mel_band_stats(X_real_clean)
        n_comp_s = int(min(CFG.EVAL_PCA_DIM, len(s_real) - 1, s_real.shape[1]))
        pca_s = PCA(n_components=n_comp_s, random_state=0).fit(s_real)
        self.space = {
            "eval": {"real": pca.transform(f_real), "test": pca.transform(evaluator_features(evaluator, X_test)),
                     "pool": {c: pca.transform(evaluator_features(evaluator, pools[c]["x"])) for c in (0, 1)}},
            "stats": {"real": pca_s.transform(s_real), "test": pca_s.transform(mel_band_stats(X_test)),
                      "pool": {c: pca_s.transform(mel_band_stats(pools[c]["x"])) for c in (0, 1)}},
        }
        self.conf_real = predict_proba(evaluator, X_real_clean)[np.arange(len(self.y_real)), self.y_real]
        self.conf_test = predict_proba(evaluator, X_test)[np.arange(len(self.y_test)), self.y_test]
        # Bootstrap PAR LOCUTEUR des enregistrements de test (B tirages, partagés par tous les ensembles)
        spk = np.asarray(speaker_test); uniq = np.unique(spk)
        by_spk = {s: np.where(spk == s)[0] for s in uniq}
        rng = np.random.default_rng(seed + 7)
        self.test_boot = [np.concatenate([by_spk[s] for s in rng.choice(uniq, size=len(uniq), replace=True)])
                          for _ in range(CFG.EVAL_BOOTSTRAP_N)]
        self.test_stats = {sp: {"all": _gauss_stats(d["test"], self.eps),
                                "boot": [_gauss_stats(d["test"][b], self.eps) for b in self.test_boot],
                                **{c: _gauss_stats(d["test"][self.y_test == c], self.eps) for c in (0, 1)}}
                           for sp, d in self.space.items()}
        self.n_comp = {"eval": n_comp, "stats": n_comp_s}
        self.speaker_test_n = int(len(uniq))

    def _fd_block(self, F_, sp: str, cls_feats: Optional[dict] = None) -> dict:
        a = _gauss_stats(F_, self.eps)
        ts = self.test_stats[sp]
        boots = [_fd_stats(a, b) for b in ts["boot"]]
        out = {"fd": _fd_stats(a, ts["all"]), "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]}
        if cls_feats is not None:
            per = {c: _fd_stats(_gauss_stats(cls_feats[c], self.eps), ts[c]) for c in (0, 1) if len(cls_feats[c]) > 1}
            out["per_class"] = per
            out["class_mean"] = float(np.mean(list(per.values()))) if len(per) == 2 else float("nan")
        return out

    def describe(self, idx_by_class: Dict[int, np.ndarray]) -> dict:
        idx_c = {c: np.asarray(idx_by_class[c], dtype=np.int64) for c in (0, 1)}
        r = {}
        for c in (0, 1):
            idx = idx_c[c]
            r[f"class{c}"] = {"n": int(len(idx)),
                              "conf_eval_mean": float(np.mean(self.pools[c]["conf_eval"][idx])) if len(idx) else float("nan"),
                              "near_copy_rate": float(np.mean(self.pools[c]["nn_dist"][idx] < self.bank.meta[c]["nn_low"])) if len(idx) else float("nan")}
        tot = {"n": int(sum(len(v) for v in idx_c.values())),
               "conf_eval_mean": float(np.mean(np.concatenate([self.pools[c]["conf_eval"][idx_c[c]] for c in (0, 1)]))),
               "near_copy_rate": float(np.mean(np.concatenate([self.pools[c]["nn_dist"][idx_c[c]] < self.bank.meta[c]["nn_low"] for c in (0, 1)])))}
        for sp in ("eval", "stats"):
            feats = {c: self.space[sp]["pool"][c][idx_c[c]] for c in (0, 1)}
            tot[f"fd_{sp}"] = self._fd_block(np.vstack([feats[0], feats[1]]), sp, feats)
        tot["diversity"] = diversity_stats(np.vstack([self.space["eval"]["pool"][c][idx_c[c]] for c in (0, 1)]), self.seed)
        r["total"] = tot
        return r

    def describe_reals(self) -> dict:
        tot = {"n": int(len(self.y_real)), "conf_eval_mean_train_in_sample": float(np.mean(self.conf_real)),
               "conf_eval_mean_test": float(np.mean(self.conf_test)),
               "near_copy_rate": "par construction ≈ NN_LOW_Q (quantile de calibration)"}
        for sp in ("eval", "stats"):
            R = self.space[sp]["real"]
            tot[f"fd_{sp}"] = self._fd_block(R, sp, {c: R[self.y_real == c] for c in (0, 1)})
        tot["diversity"] = diversity_stats(self.space["eval"]["real"], self.seed)
        return {"total": tot}

    def notes(self) -> dict:
        return {"pca_dim": self.n_comp, "fd_regularization": self.eps, "n_test_recordings": int(len(self.y_test)),
                "n_test_per_class": {c: int(np.sum(self.y_test == c)) for c in (0, 1)},
                "n_test_speakers": self.speaker_test_n, "bootstrap_n": len(self.test_boot), "bootstrap_level": "locuteur (test)",
                "diversity_subsample": CFG.DIVERSITY_SUBSAMPLE,
                "warning": "FD sur peu d'échantillons et 32 dimensions : covariances mal estimées, chiffres indicatifs.",
                "shared_evaluator": "FD_eval et conf_eval partagent l'évaluateur ; chiffres descriptifs, non utilisés pour décider."}


# Ensembles décrits au §5 (dans cet ordre) : variantes principales, ablations, contrôles.
QUALITY_SETS = ("recon", "util", "recon_cfg", "util_cfg", "util_legacy_fd", "util_real_full", "util_noLPIPS",
                "util_noReal", "first500")


def set_quality(ctx: QualityContext, variants: dict) -> dict:
    """[DIAGNOSTIC:SEL-F] Qualité des ensembles (§5) à partir d'un QualityContext (outils indépendants de la sélection)."""
    allv = {**variants["main"], **variants.get("ablation", {})}
    out = {"pool": ctx.describe({c: np.arange(len(ctx.pools[c]["x"])) for c in (0, 1)})}
    for name in QUALITY_SETS:
        if name in allv:
            out[name] = ctx.describe({c: allv[name][c][0] for c in (0, 1)})
    out["random_seeds"] = [ctx.describe({c: variants["main"][f"random_s{j}"][c][0] for c in (0, 1)})
                           for j in range(CFG.N_RANDOM_SEEDS)]
    out["reals"] = ctx.describe_reals()
    out["notes"] = ctx.notes()
    return out


def _fmt(v, nd=3):
    if isinstance(v, (int, np.integer)):
        return str(v)
    if isinstance(v, (float, np.floating)):
        return "non calculé" if not np.isfinite(v) else f"{v:.{nd}f}"
    return str(v)


def _ci_txt(d: dict, key: str = "fd", nd: int = 1) -> str:
    lo, hi = d["ci95"]
    return f"{_fmt(d[key], nd)} [{_fmt(lo, nd)} ; {_fmt(hi, nd)}]"


QUALITY_HEADER = ["| ensemble | n | conf_eval | FD_eval [IC95] | FD_eval moy. classes | FD_stats [IC95] | diversité [IC95] | quasi-copies |",
                  "|---|---|---|---|---|---|---|---|"]


def _quality_row(name: str, t: dict) -> str:
    return (f"| {name} | {t['n']} | {_fmt(t['conf_eval_mean'])} | {_ci_txt(t['fd_eval'])} | {_fmt(t['fd_eval'].get('class_mean', float('nan')), 1)} | "
            f"{_ci_txt(t['fd_stats'])} | {_ci_txt(t['diversity'], 'mean', 2)} | {_fmt(t['near_copy_rate'])} |")


def _random_row(rnd: List[dict], label: str = "aléatoire (5 graines)") -> str:
    def ms(vals, nd=3):
        return f"{_fmt(float(np.mean(vals)), nd)} ± {_fmt(float(np.std(vals)), nd)}"
    t = [r["total"] for r in rnd]
    return (f"| {label} | {t[0]['n']} | {ms([x['conf_eval_mean'] for x in t])} | {ms([x['fd_eval']['fd'] for x in t], 1)} | "
            f"{ms([x['fd_eval']['class_mean'] for x in t], 1)} | {ms([x['fd_stats']['fd'] for x in t], 1)} | "
            f"{ms([x['diversity']['mean'] for x in t], 2)} | {ms([x['near_copy_rate'] for x in t])} |")


def _reals_row(rt: dict) -> str:
    return (f"| réels (train propre) | {rt['n']} | {_fmt(rt['conf_eval_mean_train_in_sample'])} (échantillon) ; test {_fmt(rt['conf_eval_mean_test'])} | "
            f"plancher {_ci_txt(rt['fd_eval'])} | {_fmt(rt['fd_eval']['class_mean'], 1)} | plancher {_ci_txt(rt['fd_stats'])} | "
            f"{_ci_txt(rt['diversity'], 'mean', 2)} | — |")


def quality_table_lines(rows: List[Tuple[str, dict]], random_seeds: Optional[List[dict]], reals: Optional[dict]) -> List[str]:
    """[DIAGNOSTIC:SEL-F2] Tableau §5 (et balayage N) : une ligne par ensemble, hasard en moyenne ± écart-type des graines."""
    L = list(QUALITY_HEADER) + [_quality_row(n, t) for n, t in rows]
    if random_seeds:
        L.append(_random_row(random_seeds))
    if reals:
        L.append(_reals_row(reals))
    return L


def write_report(out_dir: Path, rep: dict) -> None:
    (out_dir / "selection_report.json").write_text(json.dumps(_jsonable(rep), indent=2, ensure_ascii=False), encoding="utf-8")
    L = [f"# Rapport de sélection — split {rep['split_id']}", "",
         f"Configuration gelée : `{rep['config_hash'][:16]}…` · mode : {'SMOKE (données factices / VAE minuscule)' if rep['smoke'] else 'complet'}",
         f"LPIPS : {'calculé' if rep['lpips_available'] else '**non calculé** (paquet absent, --allow_no_lpips) : terme constant 0,5'}",
         "", "Ce rapport présente des chiffres ; il ne conclut pas.", ""]
    v = rep["selector_validity"]
    L += ["## 1. Validité du sélecteur (StratifiedGroupKFold par locuteur, hors-pli)", "",
          f"- Précision équilibrée : {_fmt(v['balanced_accuracy_oof'])} (IC95 bootstrap locuteur : [{_fmt(v['ci95_low'])} ; {_fmt(v['ci95_high'])}])",
          f"- AUC hors-pli : {_fmt(v['auc_oof'])} · locuteurs : {v['n_speakers']} · enregistrements : {v['n_recordings']}",
          f"- **SELECTOR_VALID = {v['SELECTOR_VALID']}**" + ("" if v["SELECTOR_VALID"] else " ⚠️ la confiance du sélecteur n'est pas établie"), ""]
    ru = rep.get("rules")
    if ru:
        L += [f"Rôle du split : **{rep.get('role') or 'non défini'}** (split de calibration : {ru.get('calibration_split')})", ""]
        L += ["## 1b. Règles de sélection figées (SEL-H2, `frozen_rules.json`, décidées sans le test)", "",
              f"- Source : `{ru['source']}` (sha256 `{str(ru.get('frozen_rules_sha256', ''))[:16]}…`)",
              f"- SSIM_ms retiré du critère 1 : **{ru['drop_ssim_ms']}**",
              f"- Conf retiré : **{ru['conf_off']}**" + (f" (critères : {', '.join(ru['conf_scope'])})" if ru["conf_off"] else ""),
              "- Poids du critère 1 : " + ", ".join(f"{t} {_fmt(w, 4)}" for t, w in ru["w_recon"].items()),
              "- Poids effectifs du critère 2 : " + ", ".join(f"{t} {_fmt(w, 4)}" for t, w in _renorm(
                  {t: w for t, w in ru["w_util"].items() if not (ru["conf_mode_util"] == "off" and t == "conf")}).items())
              + f" (Real = {ru.get('real_mode')}, mode Conf = {ru['conf_mode_util']})",
              f"- ε ({ru['eps_rule']}) : " + ", ".join(f"classe {c} : {_fmt(e, 4)}" for c, e in ru["eps"].items())]
        if rep.get("pool_reused_from_config_hash"):
            L.append(f"- Pool et modèles repris de la configuration `{rep['pool_reused_from_config_hash'][:16]}…`")
        dg = ru.get("split_diagnostics") or {}
        if dg:
            rho = ", ".join(f"classe {c} : {_fmt(r)}" for c, r in dg["rho_ssim_ssim_ms"].items())
            L += ["", "Diagnostics de ce split (**informatif : n'influence pas la sélection**) :", "",
                  f"- SELECTOR_VALID = {dg['selector_valid']} ; ρ(SSIM, SSIM_ms) : {rho}"]
            L += [f"- ⚠️ **{FROZEN_RULE_MISMATCH}** : {m}" for m in dg["mismatches"]] or ["- Aucune contradiction avec les règles figées."]
        L.append("")
    L += ["## 2. Termes sur le pool", ""]
    for c in (0, 1):
        sm = rep["spearman"][c]
        L += [f"### Classe {c} — Spearman", "", "| | " + " | ".join(SPEARMAN_TERMS) + " |", "|---" * (len(SPEARMAN_TERMS) + 1) + "|"]
        for a in SPEARMAN_TERMS:
            L.append(f"| {a} | " + " | ".join(_fmt(sm[b][a], 2) for b in SPEARMAN_TERMS) + " |")
        L += ["", "| terme | écart-type normalisé | (p99−p1)/(max−min) |", "|---|---|---|"]
        for t, sd in rep["normalized_std"][c].items():
            L.append(f"| {t} | {_fmt(sd)} | {_fmt(rep['compression'][c].get(TERM_TO_RAW.get(t, t), float('nan')))} |")
        if rep.get("n_conf_below_gate"):
            g = rep["n_conf_below_gate"][c]
            L.append(f"\nCandidats du pool avec conf_sel < {_fmt(g['gate'], 2)} : {g['n']} / {g['n_pool']} ({_fmt(g['n'] / max(g['n_pool'], 1))})")
        L += ["", f"Décision MS-SSIM (règle : retirer si |ρ(SSIM, SSIM_ms)| > 0,9) : ρ = {_fmt(sm['ssim']['ssim_ms'])}", ""]
    L += ["## 3. Recouvrement (Jaccard avec `util`)", "", "| variante | classe 0 | classe 1 | total |", "|---|---|---|---|"]
    for name, o in rep["overlap"].items():
        if name.startswith("random"):
            L.append(f"| random_s* (hasard) | | | {_fmt(o['total_mean'])} ± {_fmt(o['total_std'])} |")
        elif isinstance(o, dict):
            L.append(f"| {name} | {_fmt(o['class0'])} | {_fmt(o['class1'])} | {_fmt(o['total'])} |")
    L += [""]
    L += ["## 4. φ_FD legacy", ""]
    if rep.get("legacy_fd"):
        for c, d in rep["legacy_fd"].items():
            p = d["plain"]
            L += [f"- Classe {c} : ΔFD p1/p50/p99 = {_fmt(p['delta_percentiles']['p1'], 4)} / {_fmt(p['delta_percentiles']['p50'], 4)} / {_fmt(p['delta_percentiles']['p99'], 4)} ; "
                  f"part |ΔFD|<1e-6 = {_fmt(p['share_abs_delta_lt_1e-6'])} ; partie imaginaire écartée max = {p['imag_discarded_max']:.2e} ; "
                  f"rang cov. réels/sélection = {p['rank_real_cov']}/{p['rank_selected_cov']} (dim {p['feature_dim']}) ; "
                  f"stabilité du classement (Spearman moyen bootstrap) = {_fmt(d['ranking_stability_spearman']['mean'])}"]
    else:
        L.append("Non calculé (option `--with_legacy_fd` absente).")
    L += ["", "## 5. Qualité des ensembles (outils indépendants de la sélection)", ""]
    q = rep["set_quality"]
    L += quality_table_lines([(n, q[n]["total"]) for n in ("pool",) + QUALITY_SETS if n in q], q["random_seeds"], q["reals"]["total"])
    nt = q["notes"]
    L += ["", f"_{nt['shared_evaluator']}_", "",
          f"_{nt['warning']}_ PCA : {nt['pca_dim']['eval']} dim. (évaluateur), {nt['pca_dim']['stats']} dim. (statistiques) ; régularisation {nt['fd_regularization']} ; IC95 : bootstrap des "
          f"{nt['n_test_speakers']} locuteurs de test ({nt['bootstrap_n']} tirages) ; FD_stats = moyenne et écart-type par bande mel "
          f"(statistiques non apprises) ; diversité = distance moyenne par paires (features de l'évaluateur), sous-échantillon "
          f"aléatoire ≤ {nt['diversity_subsample']}, IC bootstrap. « FD moy. classes » = moyenne des FD par classe "
          f"(insensible aux proportions de classes : test {nt['n_test_per_class'][0]}/{nt['n_test_per_class'][1]}, synthétiques à parts égales).", ""]
    L += ["## 6. Filtres", "", "| classe | générés | rejetés std | rejetés MSE | valides | manque |", "|---|---|---|---|---|---|"]
    for c, k in rep["pool_counters"].items():
        L.append(f"| {c} | {k['n_generated']} | {k['n_rejected_std']} | {k['n_rejected_mse']} | {k['n_valid']} | {k['shortfall']} |")
    L += ["", "| variante | classe | écartés par ε | fraction de k | complétés sans ε | exclus par la porte (pool) |", "|---|---|---|---|---|---|"]
    for name, f in rep["filters"].items():
        for c in (0, 1):
            fi = f[c]
            if "n_rejected_eps" in fi:
                L.append(f"| {name} | {c} | {fi['n_rejected_eps']} | {_fmt(fi.get('frac_rejected_eps', float('nan')))} | {fi['n_filled_without_eps']} | {fi.get('n_excluded_pool', 0)} |")
    if rep.get("eps_warning"):
        L += ["", f"⚠️ {rep['eps_warning']['message']}", "", "```", json.dumps(_jsonable(rep["eps_warning"]["percentiles"]), indent=1), "```"]
    L += ["", "## Diagnostic SEL-A3 (jeu augmenté d'origine)", ""]
    for c, d in rep["legacy_self_copy"].items():
        L.append(f"- Classe {c} : part des latents dont le plus proche voisin est une copie de la même source = {_fmt(d['share_nn_same_source'])} "
                 f"(distance médiane {_fmt(d['median_nn_dist_legacy'], 4)}) ; banque corrigée nn_low = {_fmt(rep['bank'][c]['nn_low'], 4)}")
    L += ["", "## Durées mesurées (s)", "", "| étape | durée |", "|---|---|"] + [f"| {k} | {v:.1f} |" for k, v in rep["timings"].items()]
    (out_dir / "selection_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ==============================================================================
# 13. ORCHESTRATION D'UN SPLIT
# ==============================================================================
def freeze_config(out_dir: Path, split_id: int) -> str:
    """Règle 6 : la configuration est gelée et hachée AVANT tout calcul impliquant le test."""
    h = config_hash()
    (out_dir / "config_frozen.json").write_text(json.dumps({"split_id": split_id, "hash": h, "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                            "config": cfg_to_dict()}, indent=2, default=str), encoding="utf-8")
    return h


# [AJOUTE:SEL-G] Reprise après déconnexion (Colab) : réutilise les poids déjà sauvegardés DANS LE MÊME
#   dossier de split, seulement si la configuration gelée a le même hash. Jamais entre deux splits.
#   [RECTIFIE:SEL-H] Comparaison sur upstream_hash : un changement limité aux clés de sélection
#   (SELECTION_ONLY_KEYS) garde les modèles et le pool ; la config est alors regelée et l'ancien rapport archivé.
def _resume_state(out: Path, split_id: int, resume: bool) -> Optional[dict]:
    f = out / "config_frozen.json"
    if not resume:
        return None
    if not f.exists():
        print(f"[REPRISE] aucun config_frozen.json dans {out} : calcul complet")
        return None
    prev = json.loads(f.read_text(encoding="utf-8"))
    if prev.get("split_id") != split_id or upstream_hash(prev.get("config", {})) != upstream_hash():
        cur, old = cfg_to_dict(), prev.get("config", {})
        diff = sorted(k for k in set(cur) | set(old)
                      if k not in SELECTION_ONLY_KEYS + ("DEVICE",) and json.dumps(cur.get(k), sort_keys=True, default=str)
                      != json.dumps(old.get(k), sort_keys=True, default=str))
        warnings.warn("[SEL-G] Configuration des modèles différente de celle gelée dans ce dossier : reprise ignorée, "
                      f"tout est recalculé (split gelé {prev.get('split_id')} ; clés différentes : {diff})")
        return None
    return prev


def _archive_previous_outputs(out: Path, old_hash: str) -> None:
    """Conserve le gel, les règles et le rapport d'une configuration de sélection précédente."""
    tag = old_hash[:12]
    for name in ("config_frozen.json", "selection_rules.json", "selection_report.md", "selection_report.json",
                 "variants_manifest.json"):
        f = out / name
        if f.exists():
            f.replace(out / f"{f.stem}__{tag}{f.suffix}")
    print(f"[REPRISE] configuration de sélection modifiée : sorties précédentes archivées (suffixe __{tag})")


def _load_or_none(model: nn.Module, path: Path, enabled: bool) -> Optional[nn.Module]:
    if enabled and path.exists():
        model.load_state_dict(torch.load(path, map_location=CFG.DEVICE))
        model.to(CFG.DEVICE).eval()
        print(f"[REPRISE] poids rechargés : {path.name}")
        return model
    return None


def run_split(split_id: int, out_root, npy_dir: Optional[str] = None, overrides: Optional[dict] = None,
              smoke: bool = False, with_legacy_fd: bool = False, export_all: bool = False,
              allow_no_lpips: bool = False, lpips_distance_fn: Optional[Callable] = None, verbose: bool = True,
              resume: bool = False, n_sweep: bool = True) -> dict:
    snap = cfg_snapshot()
    T: Dict[str, float] = {}
    tick = time.perf_counter
    try:
        if smoke:
            apply_overrides(SMOKE_OVERRIDES)
        apply_overrides(overrides)
        out = Path(out_root) / f"split_{split_id}"
        out.mkdir(parents=True, exist_ok=True)
        prev = _resume_state(out, split_id, resume)
        resuming = prev is not None
        if resuming and prev["hash"] == config_hash():
            frozen = prev["hash"]
        else:
            if resuming:
                _archive_previous_outputs(out, prev["hash"])
            frozen = freeze_config(out, split_id)
        seed = CFG.SEED
        set_seed(seed)

        t0 = tick()
        raw = load_raw_recordings(npy_dir or CFG.NPY_DIR, CFG.CLASSES, CFG.TOP_DB)
        sd = make_split(*raw, split_id=split_id, verbose=verbose)
        write_split_files(sd, out)
        guard = SplitGuard(sd.test_speakers)
        ci = sd.clean_index()
        Xc, yc, sc, rc = sd.X[ci], sd.y[ci], sd.speaker_id[ci], sd.recording_id[ci]
        T["donnees_split"] = tick() - t0

        # VAE : réentraîné pour CE split, uniquement sur ses locuteurs d'entraînement (assert + registre)
        t0 = tick()
        tr_rows, va_rows, val_spk = vae_training_rows(sd)
        vae = ImprovedCBVAE()
        register_split_model(vae, split_id)
        if _load_or_none(vae, out / "vae_weights.pt", resuming) is not None:
            history = json.loads((out / "vae_history.json").read_text(encoding="utf-8")) if (out / "vae_history.json").exists() else []
        else:
            vae, history = train_vae_model(vae, sd.X[tr_rows], sd.y[tr_rows],
                                           sd.X[va_rows] if len(va_rows) else None, sd.y[va_rows] if len(va_rows) else None,
                                           seed=seed, speaker_ids=sd.speaker_id[tr_rows], guard=guard, verbose=verbose)
            torch.save(vae.state_dict(), out / "vae_weights.pt")
            (out / "vae_history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
        T["vae_entrainement"] = tick() - t0

        t0 = tick()
        if resuming and (out / "selector_validity.json").exists():
            validity = json.loads((out / "selector_validity.json").read_text(encoding="utf-8"))
        else:
            validity = selector_validity(Xc, yc, sc, seed=seed, out_path=out / "selector_validity.json", guard=guard)
        T["selecteur_validite"] = tick() - t0
        t0 = tick()
        selector = _load_or_none(AuxSpectrogramCNN(), out / "selector_weights.pt", resuming)
        if selector is None:
            selector = train_selector(Xc, yc, np.zeros(len(yc), bool), seed=seed, speaker_ids=sc, guard=guard)
            torch.save(selector.state_dict(), out / "selector_weights.pt")
        register_split_model(selector, split_id)
        evaluator = _load_or_none(ResNet18Evaluator(), out / "evaluator_weights.pt", resuming)
        if evaluator is None:
            evaluator = train_evaluator(Xc, yc, np.zeros(len(yc), bool), seed=seed, speaker_ids=sc, guard=guard)
            torch.save(evaluator.state_dict(), out / "evaluator_weights.pt")
        register_split_model(evaluator, split_id)
        T["selecteur_evaluateur"] = tick() - t0

        t0 = tick()
        mu_clean = encode_mu(vae, Xc, yc)
        bank = LatentReferenceBank(mu_clean, yc, sc, guard=guard)
        self_copy = legacy_self_copy_rate(encode_mu(vae, sd.X, sd.y), sd.y, sd.source_recording_id)
        refs = {c: Xc[yc == c] for c in (0, 1)}
        try:
            lp = LpipsCross(refs, distance_fn=lpips_distance_fn, speakers_by_class={c: sc[yc == c] for c in (0, 1)}, guard=guard)
            lpips_ok = True
        except ImportError:
            if not allow_no_lpips:
                raise
            warnings.warn("[SEL-C] lpips absent : LPIPS_cross non calculé (NaN → terme constant 0,5). --allow_no_lpips")
            lp, lpips_ok = None, False
        T["banque_lpips_init"] = tick() - t0

        t0 = tick()
        meta = {"split_id": split_id, "seed": seed, "config_hash": frozen, "vae_hash": state_dict_hash(vae),
                "selector_hash": state_dict_hash(selector), "evaluator_hash": state_dict_hash(evaluator),
                "lpips_available": lpips_ok, "lpips_n_refs": lp.n_refs if lp else None, "vae_val_speakers": val_spk,
                "smoke": smoke}
        # [AJOUTE:SEL-H] Pool réutilisé à la reprise s'il a été produit par les MÊMES modèles et le même LPIPS
        old_meta = json.loads((out / "pool_meta.json").read_text(encoding="utf-8")) if (out / "pool_meta.json").exists() else None
        same = ("vae_hash", "selector_hash", "evaluator_hash", "lpips_available", "lpips_n_refs", "split_id", "seed")
        meta_js = json.loads(json.dumps(meta, default=str))   # mêmes types que la version relue (clés en texte)
        if resuming and old_meta and all(old_meta.get(k_) == meta_js[k_] for k_ in same) and \
                all((out / f"pool_class{c}.npz").exists() for c in (0, 1)):
            pools = load_pool(out)
            assert {int(c): pool_hash(pools[c]) for c in (0, 1)} == {int(c): h for c, h in old_meta["pool_hash"].items()}, \
                "[SEL-H] pool sur disque différent de son hash : reprise refusée"
            old_meta.update(config_hash=frozen, pool_reused_from_config_hash=old_meta.get("config_hash"))
            (out / "pool_meta.json").write_text(json.dumps(old_meta, indent=2, default=str), encoding="utf-8")
            print("[REPRISE] pool rechargé (mêmes modèles, même LPIPS)")
        else:
            pools = generate_pool(vae, selector, evaluator, bank, mu_clean, yc, rc, sc, lp, seed=seed, guard=guard, verbose=verbose)
            save_pool(pools, out, meta)
        for c in (0, 1):
            guard.check(sc[pools[c]["parent_a"]], "selection(parents)"); guard.check(sc[pools[c]["parent_b"]], "selection(parents)")
        T["pool_generation"] = tick() - t0

        # Les deux critères relisent le MÊME fichier de pool
        t0 = tick()
        pools = load_pool(out)
        k = CFG.TARGET_SYNTH_PER_CLASS
        rules = selection_rules(pools, validity, split_id)   # avant tout calcul sur le test
        (out / "selection_rules.json").write_text(json.dumps(_jsonable(dict(rules, config_hash=frozen)), indent=2,
                                                             ensure_ascii=False), encoding="utf-8")
        for c in (0, 1):
            s = main_scores(pools[c], rules)
            np.savez_compressed(out / f"scores_class{c}.npz", recon=s["recon"], util=s["util"])
        real_feat = {c: selector_features(selector, Xc[yc == c]) for c in (0, 1)}
        variants, extra = build_variants(pools, k, seed, with_legacy_fd=with_legacy_fd, real_feat_by_class=real_feat,
                                         rules=rules)
        manifest = {"split_id": split_id, "config_hash": frozen, "k_per_class": k, "rules": rules, "variants": {}}
        to_export = dict(variants["main"], **(variants["ablation"] if export_all else {}))
        for name, sel in to_export.items():
            manifest["variants"][name] = export_variant(out, name, pools, sel)
        manifest["ablations_not_exported"] = [] if export_all else sorted(variants["ablation"])
        (out / "variants_manifest.json").write_text(json.dumps(_jsonable(manifest), indent=2), encoding="utf-8")
        T["scores_selection_export"] = tick() - t0

        eps_warning = None
        if all(variants["main"][v][c][1]["n_rejected_eps"] == 0 for v in ("recon", "util") for c in (0, 1)):
            eps_txt = ", ".join(f"classe {c} : {rules['eps'][c]:.4f}" for c in (0, 1))
            eps_warning = {"message": f"ε ({eps_txt}) n'a écarté AUCUN candidat sur recon/util : percentiles de la distance "
                                      "cosinus au plus proche voisin (pool et réels) pour recalibrer ε.",
                           "percentiles": {f"pool_class{c}": cosine_nn_percentiles(pools[c]["z"]) for c in (0, 1)} |
                                          {f"reals_class{c}": cosine_nn_percentiles(mu_clean[yc == c]) for c in (0, 1)}}
            warnings.warn(eps_warning["message"])

        # Diagnostics (la partie « test » n'est lancée qu'après vérification du gel)
        t0 = tick()
        rep = {"split_id": split_id, "role": rules.get("role"), "smoke": smoke, "config_hash": frozen, "lpips_available": lpips_ok,
               "selector_validity": validity, "rules": rules,
               "pool_reused_from_config_hash": json.loads((out / "pool_meta.json").read_text(encoding="utf-8")).get("pool_reused_from_config_hash"),
               "spearman": {c: spearman_matrix(pools[c]) for c in (0, 1)},
               "normalized_std": {c: {kk: float(np.std(vv)) for kk, vv in compute_scores(pools[c])["N"].items() if kk != "real"} for c in (0, 1)},
               "n_conf_below_gate": {c: {"gate": CFG.CONF_GATE, "n": int(np.sum(pools[c]["conf_sel"] < CFG.CONF_GATE)),
                                         "n_pool": int(len(pools[c]["conf_sel"]))} for c in (0, 1)},
               "compression": {c: compute_scores(pools[c])["compression"] for c in (0, 1)},
               "overlap": overlap_diagnostics(variants),
               "legacy_fd": legacy_fd_diagnostics(extra, pools, real_feat, seed) if with_legacy_fd else None,
               "pool_counters": json.loads((out / "pool_meta.json").read_text(encoding="utf-8"))["counters"],
               "filters": {name: {c: sel[c][1] for c in (0, 1)} for name, sel in {**variants["main"], **variants["ablation"]}.items()},
               "eps_warning": eps_warning, "legacy_self_copy": self_copy, "bank": bank.summary(),
               "vae_history_last": history[-1] if history else None}
        qctx = QualityContext(pools, evaluator, bank, Xc, yc, sd.X_test, sd.y_test, sd.speaker_test, frozen, seed)
        rep["set_quality"] = set_quality(qctx, variants)
        T["diagnostics"] = tick() - t0
        if n_sweep:   # [AJOUTE:SEL-N] balayage de N : indices du pool seulement, métriques descriptives
            t0 = tick()
            sweep = n_sweep_selections(pools, rules, seed)
            save_n_sweep(out, sweep)
            n_real = {c: int(np.sum(yc == c)) for c in (0, 1)}
            (out / "n_sweep_manifest.json").write_text(json.dumps(_jsonable(n_sweep_manifest(sweep, n_real, split_id, frozen)),
                                                                  indent=2, ensure_ascii=False), encoding="utf-8")
            sq = n_sweep_quality(qctx, sweep)
            (out / "n_sweep_report.json").write_text(json.dumps(_jsonable(sq), indent=1, ensure_ascii=False), encoding="utf-8")
            write_n_sweep_report(out, sweep, sq, split_id, frozen, qctx.notes())
            T["balayage_N"] = tick() - t0
        rep["timings"] = T
        write_report(out, rep)
        if verbose:
            print(f"[SPLIT {split_id}] terminé → {out}")
        return {"out_dir": str(out), "report": rep, "manifest": manifest, "pool_hash": json.loads((out / "pool_meta.json").read_text(encoding="utf-8"))["pool_hash"]}
    finally:
        cfg_restore(snap)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="CB-VAE v2 : génération et sélection pour un split")
    ap.add_argument("--npy_dir", default=None)
    ap.add_argument("--split_id", type=int, default=42)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--smoke", action="store_true", help="VAE minuscule, petit pool (CPU, plomberie seulement)")
    ap.add_argument("--fake_data", action="store_true", help="génère un jeu factice dans <out>/_fake_npy")
    ap.add_argument("--with_legacy_fd", action="store_true")
    ap.add_argument("--export_all", action="store_true")
    ap.add_argument("--allow_no_lpips", action="store_true")
    ap.add_argument("--resume", action="store_true", help="réutilise les poids déjà sauvegardés de CE split (même config)")
    ap.add_argument("--legacy_fd_bootstrap", type=int, default=None, help="nombre de rééchantillonnages (défaut CFG : 20)")
    ap.add_argument("--no_n_sweep", action="store_true", help="ne pas faire le balayage de N (SEL-N)")
    a = ap.parse_args(argv)
    npy_dir = a.npy_dir
    if a.fake_data:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent / "tools"))
        from make_fake_data import make_fake_npy_dataset
        npy_dir = str(make_fake_npy_dataset(Path(a.out) / "_fake_npy"))
    ov = {"LEGACY_FD_BOOTSTRAP": a.legacy_fd_bootstrap} if a.legacy_fd_bootstrap is not None else None
    run_split(a.split_id, a.out, npy_dir=npy_dir, overrides=ov, smoke=a.smoke, with_legacy_fd=a.with_legacy_fd,
              export_all=a.export_all, allow_no_lpips=a.allow_no_lpips, resume=a.resume, n_sweep=not a.no_n_sweep)


if __name__ == "__main__":
    main()
