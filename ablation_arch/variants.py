"""
Variantes d'architecture par substitution de modules (le code gelé de `generator_v3` n'est pas modifié).

- `full` et `nograd` : `CBVAEv3("tpool")` d'origine, sans aucune substitution.
- `nofilm` : blocs sans FiLM ; label en 2e canal d'entrée de l'encodeur ; plongement de classe concaténé à z avant
  `fc_proj` dans le décodeur.
- `nores` : blocs sans raccourci.
- `nonn` : décodeur à convolutions transposées (branche principale k = 4, s = 2, p = 1 ; raccourci k = 2, s = 2).

`patched_model(arm)` remplace temporairement `CBVAEv3` dans `generator_v3.train` et `generator_v3.api`, pour que
`train_run_cycle_end`, `api.load` et l'audit A1 (inchangés) construisent la variante ; il restaure à la sortie.
"""
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

from ablation_arch.config import ABL_PARAMS, AblError
from generator_v3.config import DEFAULTS
from generator_v3.legacy_model import FiLM
from generator_v3.model import CBVAEv3, CompactDecoder, CompactEncoder


class AblBlock(nn.Module):
    """Même ordre d'opérations que `FiLMResBlock` (raccourci calculé sur l'entrée, suréchantillonné ou
    sous-échantillonné comme la branche principale), avec FiLM, raccourci et mode de suréchantillonnage réglables."""

    def __init__(self, in_ch, out_ch, cond_dim, downsample=False, upsample=False, film=True, residual=True,
                 up="nearest"):
        super().__init__()
        assert up in ("nearest", "transpose")
        self.downsample, self.upsample, self.film, self.residual, self.up = downsample, upsample, film, residual, up
        tp = ABL_PARAMS["transpose"]
        if upsample and up == "transpose":
            self.conv1 = nn.ConvTranspose2d(in_ch, out_ch, bias=False, **tp["main"])
        else:
            self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        if film:
            self.film1, self.film2 = FiLM(cond_dim, out_ch), FiLM(cond_dim, out_ch)
        if residual:
            if upsample and up == "transpose":
                self.shortcut = nn.ConvTranspose2d(in_ch, out_ch, bias=False, **tp["shortcut"])
            elif in_ch != out_ch or downsample or upsample:
                self.shortcut = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
            else:
                self.shortcut = nn.Sequential()

    def forward(self, x, cond):
        sc = self.shortcut(x) if self.residual else None
        if self.upsample and self.up == "nearest":
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            if sc is not None:
                sc = F.interpolate(sc, scale_factor=2, mode="nearest")
        out = self.conv1(x)
        if self.downsample:
            out = F.avg_pool2d(out, 2)
            if sc is not None:
                sc = F.avg_pool2d(sc, 2)
        out = self.bn1(out)
        if self.film:
            out = self.film1(out, cond)
        out = F.silu(out)
        out = self.bn2(self.conv2(out))
        if self.film:
            out = self.film2(out, cond)
        if sc is not None:
            out = out + sc
        return F.silu(out)


class AblEncoder(CompactEncoder):
    """Encodeur tpool ; blocs `AblBlock` ; sans FiLM : label en 2e canal d'entrée (plan constant 0 ou 1)."""

    def __init__(self, p, film: bool, residual: bool):
        super().__init__("tpool", p)
        self.film = film
        ch = p["enc_channels"]
        self.blocks = nn.ModuleList(AblBlock(a, b, p["cond_dim"], downsample=True, film=film, residual=residual)
                                    for a, b in zip(ch[:-1], ch[1:]))
        if not film:
            self.init_conv = nn.Conv2d(2, ch[0], kernel_size=3, padding=1)
            del self.label_embed

    def features(self, x, label):
        if self.film:
            return super().features(x, label)
        B, H, W = x.size(0), self.p["img_h"], self.p["img_w"]
        img = x.view(B, 1, H, W)
        plane = label.to(img.dtype).view(B, 1, 1, 1).expand(B, 1, H, W)
        h = self.init_conv(torch.cat([img, plane], dim=1))
        for block in self.blocks:
            h = block(h, None)
        h = F.silu(self.t_proj(h))
        mean_t = h.mean(dim=3)
        std_t = torch.sqrt(h.var(dim=3, unbiased=False) + self.p["tpool_std_eps"])
        return torch.stack([mean_t, std_t], dim=-1).flatten(1)


class AblDecoder(CompactDecoder):
    """Décodeur compact ; blocs `AblBlock` ; sans FiLM : [z, plongement de classe] → `fc_proj`."""

    def __init__(self, p, film: bool, residual: bool, up: str):
        super().__init__(p)
        self.film = film
        chans = p["compact_dec_channels"]
        self.blocks = nn.ModuleList(AblBlock(a, b, p["cond_dim"], upsample=True, film=film, residual=residual, up=up)
                                    for a, b in zip(chans[:-1], chans[1:]))
        if not film:
            c0, h0, w0 = p["compact_dec_start"]
            self.fc_proj = nn.Linear(p["latent_dim"] + p["cond_dim"], c0 * h0 * w0)

    def forward(self, z, label):
        B = z.size(0)
        cond = self.label_embed(label)
        h = self.fc_proj(z if self.film else torch.cat([z, cond], dim=1)).view(B, *self._shape)
        for block in self.blocks:
            h = block(h, cond if self.film else None)
        return self.final_conv(h).view(B, -1)


def arm_spec(arm: str) -> dict:
    if arm not in ABL_PARAMS["arms"]:
        raise AblError(f"[ABL] bras inconnu : {arm}")
    return ABL_PARAMS["arms"][arm]


def is_original(arm: str) -> bool:
    a = arm_spec(arm)
    return a["film"] and a["residual"] and a["up"] == "nearest"


def build_model(arm: str, p: dict = DEFAULTS["model"]) -> nn.Module:
    """Modèle du bras (interface de `CBVAEv3` : encoder, decoder, forward, encoder.kl_loss)."""
    a = arm_spec(arm)
    m = CBVAEv3("tpool", p)
    if is_original(arm):
        return m
    if not (a["film"] and a["residual"]):
        m.encoder = AblEncoder(p, a["film"], a["residual"])
    m.decoder = AblDecoder(p, a["film"], a["residual"], a["up"])
    m.ablation_arm = arm
    total = sum(t.numel() for t in m.parameters())
    if total > p["param_budget_non_legacy"]:
        raise AblError(f"[ABL] {arm} : {total} paramètres > budget")
    return m


@contextmanager
def patched_model(arm: str):
    """Remplace `CBVAEv3` dans `generator_v3.train` et `generator_v3.api` pendant le bloc, puis restaure."""
    import generator_v3.api as A
    import generator_v3.train as T
    arm_spec(arm)
    orig = (T.CBVAEv3, A.CBVAEv3)

    def factory(arch, p=DEFAULTS["model"]):
        if arch != "tpool":
            raise AblError(f"[ABL] architecture {arch} inattendue")
        return build_model(arm, p)

    T.CBVAEv3 = A.CBVAEv3 = factory
    try:
        yield
    finally:
        T.CBVAEv3, A.CBVAEv3 = orig
