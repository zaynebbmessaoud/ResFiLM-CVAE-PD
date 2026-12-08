"""
Copie LITTÉRALE des classes du notebook v2 `Improved_CBVAE_Full.ipynb` (cellule « FULL IMPROVED CB-VAE ») :
CFG (seule configuration reproduite), image_gradient_loss, FiLM, FiLMResBlock, BayesianLinear,
ResNetBayesianEncoder, ResNetConditionalDecoder, ImprovedCBVAE. Extrait par `tools/extract_legacy_generator.py` :
ne pas modifier à la main. Sert uniquement au contrôle de l'architecture et de la perte `legacy`.

`legacy_v2_loss` reprend mot pour mot les lignes de la perte de `train_vae_model` (v2), placées dans une
fonction pour pouvoir les appeler depuis les tests.
"""
import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, kl_divergence

class CFG:
    # --- DONNÉES ---
    IMG_H = 128
    IMG_W = 128
    IN_CHANNELS = 1
    NUM_CLASSES = 2
    TRAIN_AUG_COPIES = 4
    SEED = 42
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # --- CHEMINS DE SAUVEGARDE ---
    SAVE_DIR = "/content/drive/MyDrive/Data_augmentation/ablation_4_Improved_CBVAE_Full"
    MODEL_SAVE_PATH = os.path.join(SAVE_DIR, "model_improved_cbvae.pth")
    DATA_SAVE_PATH = os.path.join(SAVE_DIR, "dataset_Improved_CBVAE.npz")

    # --- ARCHITECTURE ---
    LATENT_DIM = 64
    COND_DIM = 64
    CONV_CHANNELS = [32, 64, 128, 256]
    HIDDEN_DIM = 512
    DROPOUT = 0.10           # Régularisation contre le sur-apprentissage
    LOG_VAR_INIT = -5.0
    PRIOR_MU = 0.0
    PRIOR_SIGMA = 1.0

    # --- ENTRAÎNEMENT ---
    BATCH_SIZE = 32
    EPOCHS = 150
    AUX_EPOCHS = 20
    LR = 5e-4
    AUX_LR = 2e-4
    WEIGHT_DECAY = 1e-4

    BETA_MAX = 0.0005
    KL_CYCLES = 4
    KL_RAMP_RATIO = 0.90
    GRAD_LOSS_WEIGHT = 1.0  # Force la netteté des spectrogrammes

    # --- GÉNÉRATION ---
    TARGET_SYNTH_PER_CLASS = 500
    OVERSAMPLE_FACTOR = 6
    CANDIDATE_BATCH_SIZE = 64
    LATENT_NOISE_SCALE = 0.15
    MAX_SAMPLING_ROUNDS = 200

    # --- POIDS DES MÉTRIQUES (SCORE COMPOSITE) ---
    W_PSNR = 0.10
    W_SSIM = 0.15
    W_MSSSIM = 0.20
    W_CLASS_CONF = 0.30
    W_LATENT_REALISM = 0.25


def image_gradient_loss(pred, target):
    """Pénalise le flou en forçant le réseau à dessiner des arêtes nettes."""
    pred_img = pred.view(-1, 1, CFG.IMG_H, CFG.IMG_W)
    target_img = target.view(-1, 1, CFG.IMG_H, CFG.IMG_W)
    dx_pred = torch.abs(pred_img[:, :, :, 1:] - pred_img[:, :, :, :-1])
    dx_target = torch.abs(target_img[:, :, :, 1:] - target_img[:, :, :, :-1])
    dy_pred = torch.abs(pred_img[:, :, 1:, :] - pred_img[:, :, :-1, :])
    dy_target = torch.abs(target_img[:, :, 1:, :] - target_img[:, :, :-1, :])
    return F.l1_loss(dx_pred, dx_target) + F.l1_loss(dy_pred, dy_target)


class FiLM(nn.Module):
    def __init__(self, cond_dim: int, num_features: int):
        super().__init__()
        self.fc = nn.Linear(cond_dim, num_features * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.fc(cond).chunk(2, dim=1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return x * (1 + gamma) + beta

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


def legacy_v2_loss(model, recon, xb, mu, lv, beta):
    """Lignes littérales de `train_vae_model` (v2) ; renvoie (loss, l1, grad, kl_vae, kl_bayes)."""
    l1 = F.smooth_l1_loss(recon, xb)
    grad = image_gradient_loss(recon, xb)

    lv_c = lv.clamp(-10, 10)
    kl_vae = -0.5 * torch.sum(1.0 + lv_c - mu.pow(2) - lv_c.exp(), dim=1).mean()
    kl_bayes = model.encoder.kl_loss()

    loss = l1 + (CFG.GRAD_LOSS_WEIGHT * grad) + beta * (kl_vae + kl_bayes)
    return loss, l1, grad, kl_vae, kl_bayes
