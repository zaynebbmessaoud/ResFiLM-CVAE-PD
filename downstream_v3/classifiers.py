"""
[AVAL-6] Classifieurs.

  - Light CNN (primaire) et CDIL-CNN : architectures du papier (§4.3.2), copiées sans changement du notebook
    « cross validation_ Impact of Generative Augmentation_ An Ablation Study.ipynb » (cellule 3) ; mêmes
    hyperparamètres : AdamW lr 1e-3, wd 1e-4, lot 32, 30 époques au plus, ReduceLROnPlateau (patience 3,
    facteur 0,5), arrêt précoce (patience 7) sur la perte des locuteurs de VALIDATION propres, écrêtage du
    gradient 1,0 (comme le papier), initialisation de Kaiming pour le Light CNN. Les poids de la meilleure perte
    de validation sont restaurés (fixé avant exécution).
  - Régression logistique (L2, C = 1, max_iter = 1000) sur statistiques temporelles : moyenne et écart-type par
    bande mel (256 traits), standardisation ajustée sur l'entraînement.
  - Référence « acoustique classique » : F0 (moyenne, écart-type), jitter local, shimmer local, HNR
    (parselmouth ; sinon librosa, signalé), MFCC 1 à 13 (moyenne, écart-type), sur les mêmes fenêtres temporelles
    du signal prétraité ; régression logistique standardisée.
  - Planchers : durée seule (durée de l'enregistrement) et niveau seul (niveau moyen de la fenêtre).
"""
import copy
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from downstream_v3.config import PARAMS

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


# ============================================================================================================
# Architectures du papier (copie verbatim)
# ============================================================================================================
class ConvBNAct2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


def circular_pad_2d(x: torch.Tensor, pad: Tuple[int, int, int, int]) -> torch.Tensor:
    return F.pad(x, pad=pad, mode="circular")


class CircularDilatedConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, dilation: int = 1) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        effective = dilation * (kernel_size - 1) + 1
        self.pad_total = effective - 1
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, dilation=dilation, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        left = self.pad_total // 2
        right = self.pad_total - left
        top = self.pad_total // 2
        bottom = self.pad_total - top
        x = circular_pad_2d(x, (left, right, top, bottom))
        x = self.conv(x)
        x = self.bn(x)
        return self.act(x)


class CDILBlock2D(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.conv1 = CircularDilatedConv2d(channels, channels, kernel_size=3, dilation=dilation)
        self.conv2 = CircularDilatedConv2d(channels, channels, kernel_size=3, dilation=dilation)
        self.dropout = nn.Dropout2d(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.dropout(x)
        return residual + x


class CDILCNN2D(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 2, channels: int = 32, depth: int = 6, dropout: float = 0.1) -> None:
        super().__init__()
        self.stem = ConvBNAct2d(in_channels, channels, kernel_size=3, padding=1)
        self.blocks = nn.Sequential(*[CDILBlock2D(channels, dilation=2 ** i, dropout=dropout) for i in range(depth)])
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(channels, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        return self.head(x)


class LightCNN(nn.Module):
    def __init__(self, n_cls=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.SiLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.SiLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.SiLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 192, 3, 1, 1), nn.BatchNorm2d(192), nn.SiLU(), nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Linear(192, n_cls)
        self.dropout = nn.Dropout(0.3)

    def apply_kaiming(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
        x = self.dropout(x)
        return self.classifier(x)


def make_cnn(name: str, tiny: bool = False) -> nn.Module:
    if name == "light_cnn":
        m = LightCNN(n_cls=2)
        m.apply_kaiming()
        return m
    if name == "cdil_cnn":
        c = PARAMS["cnn"]["cdil"]
        return CDILCNN2D(in_channels=1, num_classes=2, channels=8 if tiny else c["channels"],
                         depth=2 if tiny else c["depth"], dropout=c["dropout"])
    raise ValueError(name)


def _img(X) -> torch.Tensor:
    return torch.as_tensor(np.asarray(X, np.float32)).view(-1, 1, 128, 128)


def train_cnn(name: str, X_tr, y_tr, X_val, y_val, seed: int, max_epochs: Optional[int] = None,
              tiny: bool = False, device: str = DEVICE) -> Tuple[nn.Module, dict]:
    """Entraînement du papier ; arrêt précoce sur la perte de validation (locuteurs de validation propres)."""
    p = PARAMS["cnn"]
    set_seed(seed)
    model = make_cnn(name, tiny).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", patience=p["plateau_patience"],
                                                       factor=p["plateau_factor"])
    crit = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)
    ltr = DataLoader(TensorDataset(_img(X_tr), torch.as_tensor(np.asarray(y_tr)).long()), batch_size=p["batch_size"],
                     shuffle=True, generator=gen)
    lva = DataLoader(TensorDataset(_img(X_val), torch.as_tensor(np.asarray(y_val)).long()), batch_size=p["batch_size"],
                     shuffle=False)
    best, best_state, best_epoch, bad, hist = float("inf"), None, 0, 0, []
    for epoch in range(max_epochs or p["max_epochs"]):
        model.train()
        for xb, yb in ltr:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=p["clip_grad_norm"])
            opt.step()
        model.eval()
        vl = 0.0
        with torch.no_grad():
            for xb, yb in lva:
                vl += crit(model(xb.to(device)), yb.to(device)).item()
        vl /= max(len(lva), 1)
        sched.step(vl)
        hist.append(vl)
        if vl < best:
            best, best_epoch, bad = vl, epoch + 1, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
            if bad >= p["early_stop_patience"]:
                break
    if p["restore_best"] and best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, {"best_val_loss": best, "best_epoch": best_epoch, "n_epochs": len(hist), "val_loss": hist}


@torch.no_grad()
def predict_cnn(model: nn.Module, X, device: str = DEVICE, batch: int = 128) -> np.ndarray:
    model.eval()
    out = [torch.softmax(model(xb.to(device)), dim=1)[:, 1].cpu().numpy() for xb in torch.split(_img(X), batch)]
    return np.concatenate(out).astype(np.float64)


# ============================================================================================================
# Régression logistique : statistiques temporelles, acoustique, planchers
# ============================================================================================================
def temporal_stats(X) -> np.ndarray:
    """Moyenne et écart-type sur le temps, par bande mel : (N, 256)."""
    x = np.asarray(X, np.float64).reshape(-1, 128, 128)
    return np.concatenate([x.mean(axis=2), x.std(axis=2)], axis=1)


def window_level(X) -> np.ndarray:
    """Plancher « niveau seul » : niveau moyen de la fenêtre (N, 1)."""
    return np.asarray(X, np.float64).reshape(len(X), -1).mean(axis=1, keepdims=True)


def fit_logreg(F_tr, y_tr):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p = PARAMS["logreg"]
    m = make_pipeline(StandardScaler(), LogisticRegression(C=p["C"], max_iter=p["max_iter"]))  # pénalité L2 = valeur par défaut
    m.fit(np.asarray(F_tr, np.float64), np.asarray(y_tr))
    return m


def predict_logreg(m, F_) -> np.ndarray:
    return m.predict_proba(np.asarray(F_, np.float64))[:, 1]


ACOUSTIC_NAMES = (["f0_mean", "f0_std", "jitter_local", "shimmer_local", "hnr"]
                  + [f"mfcc{i}_{s}" for i in range(1, 14) for s in ("mean", "std")])


def acoustic_features(segments, sr: int) -> Tuple[np.ndarray, str]:
    """(N, 31) et le moteur utilisé ('parselmouth' ou 'librosa'). Valeur non définie (pas de voisement) :
    NaN, remplacée ensuite par la médiane de l'entraînement (comptée et rapportée)."""
    import librosa
    try:
        import parselmouth
        from parselmouth.praat import call
        engine = "parselmouth"
    except ImportError:  # pragma: no cover
        parselmouth = None
        engine = "librosa"
    rows = []
    for x in segments:
        x = np.asarray(x, np.float64)
        mf = librosa.feature.mfcc(y=x.astype(np.float32), sr=sr, n_mfcc=14)[1:14]
        mfcc = np.concatenate([[a, b] for a, b in zip(mf.mean(axis=1), mf.std(axis=1))])
        if engine == "parselmouth":
            snd = parselmouth.Sound(x, sampling_frequency=sr)
            pitch = snd.to_pitch(pitch_floor=75, pitch_ceiling=500)
            f0 = pitch.selected_array["frequency"]
            f0 = f0[f0 > 0]
            pp = call(snd, "To PointProcess (periodic, cc)", 75, 500)
            jit = call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
            shim = call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
            harm = call(snd, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
            hnr = call(harm, "Get mean", 0, 0)
        else:  # pragma: no cover - repli signalé
            f0, _, _ = librosa.pyin(x, fmin=75, fmax=500, sr=sr)
            f0 = f0[np.isfinite(f0)]
            per = 1.0 / f0 if len(f0) > 1 else np.array([np.nan])
            jit = float(np.mean(np.abs(np.diff(per))) / np.mean(per)) if len(per) > 1 else np.nan
            amp = librosa.feature.rms(y=x)[0]
            shim = float(np.mean(np.abs(np.diff(amp))) / np.mean(amp)) if len(amp) > 1 else np.nan
            hnr = np.nan
        rows.append([np.mean(f0) if len(f0) else np.nan, np.std(f0) if len(f0) else np.nan, jit, shim, hnr, *mfcc])
    F_ = np.asarray(rows, np.float64)
    F_[~np.isfinite(F_)] = np.nan
    return F_, engine


def impute_train_median(F_tr, *others):
    med = np.nanmedian(F_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    n_nan = int(np.isnan(F_tr).sum()) + sum(int(np.isnan(o).sum()) for o in others)
    fill = lambda A: np.where(np.isnan(A), med, A)  # noqa: E731
    return (fill(F_tr), *[fill(o) for o in others], n_nan)
