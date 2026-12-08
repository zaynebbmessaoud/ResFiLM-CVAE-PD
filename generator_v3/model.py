"""
G2. Modèle v3 : ResFiLM-CBVAE avec trois têtes d'encodeur (`legacy`, `gap`, `tpool`) et deux décodeurs.

Conventions : une fenêtre est une image (1, H, W) avec H = 128 bandes mel (axe FRÉQUENCE) et W = 128 trames
(axe TEMPS). L'entrée et la sortie du modèle sont à plat (B, 16 384), comme dans le v2, pour que la sélection
existante (`model.encoder(x, y)[0]`, `model.decoder(z, y)`) fonctionne sans changement.

Conservé du v2 (classes importées de `legacy_model`, copie littérale) : étiquette par `nn.Embedding(2, 64)`,
`FiLMResBlock` (BatchNorm, SiLU, suréchantillonnage `nearest`), `init_conv` 32, blocs encodeur [64, 128, 256]
avec sous-échantillonnage (carte 256 × 16 × 16), dropout 0,10, latent 64, `BayesianLinear` (μ à l'inférence).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from generator_v3.config import DEFAULTS
from generator_v3.legacy_model import (BayesianLinear, FiLMResBlock, ResNetBayesianEncoder,
                                       ResNetConditionalDecoder)


class CompactEncoder(nn.Module):
    """[GEN-1] ancien v2 : aplatissement de la carte 256 × 16 × 16 (65 536) → Bayes 512 → Bayes 256 → (μ, logvar),
    soit 67,11 M de paramètres dans `bayes_fc1` pour 240 enregistrements.

    Têtes v3 :
      - `tpool` : conv 1×1 256 → 64 + SiLU, puis moyenne et écart-type sur l'axe TEMPS (W) en gardant l'axe
        FRÉQUENCE (H = 16) : 64 × 16 × 2 = 2 048 → dropout → Bayes 256 → (μ, logvar). La structure en fréquence
        (harmoniques, formants) est conservée ; la position temporelle est supprimée, ce qui convient à une
        voyelle tenue, et le latent n'encode plus la durée.
      - `gap` (ablation) : moyenne sur (H, W) → 256 → dropout → Bayes 256 → (μ, logvar). Perd aussi la position
        en fréquence.
    """

    def __init__(self, head: str, p: dict = DEFAULTS["model"]):
        super().__init__()
        assert head in ("gap", "tpool")
        self.head, self.p = head, p
        ch = p["enc_channels"]
        self.label_embed = nn.Embedding(p["num_classes"], p["cond_dim"])
        self.init_conv = nn.Conv2d(1, ch[0], kernel_size=3, padding=1)
        self.blocks = nn.ModuleList()
        in_ch = ch[0]
        for out_ch in ch[1:]:
            self.blocks.append(FiLMResBlock(in_ch, out_ch, p["cond_dim"], downsample=True))
            in_ch = out_ch
        n_freq = p["img_h"] // (2 ** (len(ch) - 1))  # 16
        if head == "tpool":
            self.t_proj = nn.Conv2d(in_ch, p["tpool_channels"], kernel_size=1)
            feat = p["tpool_channels"] * n_freq * 2
        else:
            feat = in_ch
        self.bayes_fc = BayesianLinear(feat, p["head_hidden"])
        self.fc_mu = nn.Linear(p["head_hidden"], p["latent_dim"])
        self.fc_logvar = nn.Linear(p["head_hidden"], p["latent_dim"])

    def features(self, x, label):
        B = x.size(0)
        cond = self.label_embed(label)
        h = self.init_conv(x.view(B, 1, self.p["img_h"], self.p["img_w"]))
        for block in self.blocks:
            h = block(h, cond)
        if self.head == "tpool":
            h = F.silu(self.t_proj(h))                          # (B, 64, F=16, T=16)
            mean_t = h.mean(dim=3)                              # moyenne sur le temps
            std_t = torch.sqrt(h.var(dim=3, unbiased=False) + self.p["tpool_std_eps"])
            h = torch.stack([mean_t, std_t], dim=-1).flatten(1)  # (B, 64·16·2)
        else:
            h = h.mean(dim=(2, 3))                              # (B, 256)
        return h

    def forward(self, x, label):
        h = self.features(x, label)
        h = F.dropout(h, p=self.p["dropout"], training=self.training)
        h = F.silu(self.bayes_fc(h))
        return self.fc_mu(h), self.fc_logvar(h)

    def kl_loss(self):
        return self.bayes_fc.kl_loss()


class CompactDecoder(nn.Module):
    """[GEN-2] ancien v2 : `fc_proj` 64 → 256·16·16 (4,26 M de paramètres) puis 3 blocs « up » 256→128→64→32.
    v3 : 64 → 128·8·8, puis 4 blocs « up » 128→128→64→32→16 (8 → 128), conv finale 16 → 1 (sigmoïde)."""

    def __init__(self, p: dict = DEFAULTS["model"]):
        super().__init__()
        self.p = p
        c0, h0, w0 = p["compact_dec_start"]
        self._shape = (c0, h0, w0)
        self.label_embed = nn.Embedding(p["num_classes"], p["cond_dim"])
        self.fc_proj = nn.Linear(p["latent_dim"], c0 * h0 * w0)
        chans = p["compact_dec_channels"]
        self.blocks = nn.ModuleList(FiLMResBlock(a, b, p["cond_dim"], upsample=True)
                                    for a, b in zip(chans[:-1], chans[1:]))
        self.final_conv = nn.Sequential(nn.BatchNorm2d(chans[-1]), nn.SiLU(),
                                        nn.Conv2d(chans[-1], 1, kernel_size=3, padding=1), nn.Sigmoid())

    def forward(self, z, label):
        B = z.size(0)
        cond = self.label_embed(label)
        h = self.fc_proj(z).view(B, *self._shape)
        for block in self.blocks:
            h = block(h, cond)
        return self.final_conv(h).view(B, -1)


class CBVAEv3(nn.Module):
    """VAE conditionnel. `legacy` reprend exactement les modules du v2 (contrôle) ; `gap` et `tpool` utilisent
    l'encodeur et le décodeur compacts. Même interface que `ImprovedCBVAE` : forward → (recon, mu, logvar, z)."""

    def __init__(self, arch: str, p: dict = DEFAULTS["model"]):
        super().__init__()
        self.arch = arch
        if arch == "legacy":
            self.encoder, self.decoder = ResNetBayesianEncoder(), ResNetConditionalDecoder()
        elif arch in ("gap", "tpool"):
            self.encoder, self.decoder = CompactEncoder(arch, p), CompactDecoder(p)
        else:
            raise ValueError(arch)
        if arch != "legacy":
            total = count_params(self)["total"]
            if total > p["param_budget_non_legacy"]:
                raise ValueError(f"[GEN] {arch} : {total} paramètres > budget {p['param_budget_non_legacy']}")

    def forward(self, x, label):
        mu, logvar = self.encoder(x, label)
        std = torch.exp(0.5 * logvar.clamp(-10, 10))   # même bornage que le v2
        z = mu + std * torch.randn_like(std)
        return self.decoder(z, label), mu, logvar, z


def count_params(model: nn.Module) -> dict:
    """Deux comptes : total (avec les ρ des couches bayésiennes) et « μ seul » (sans les ρ)."""
    total = sum(p.numel() for p in model.parameters())
    rho = sum(p.numel() for n, p in model.named_parameters() if n.endswith("_rho"))
    return {"total": int(total), "mu_only": int(total - rho)}
