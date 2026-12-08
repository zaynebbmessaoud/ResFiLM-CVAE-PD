"""
G3. Pertes du générateur v3 (§2.3) et critère de validation commun `val_nelbo` (§2.5).

Aucun réseau pré-entraîné (LPIPS, VGG, ResNet-18 évaluateur) n'est utilisé ici : ces réseaux servent ensuite
à la sélection et à l'évaluation, les mettre dans la perte rendrait ces critères circulaires (§0.4).

Notation : x fenêtre dans [0, 1]^D, x̂ sortie du décodeur (sigmoïde), D = 128·128 = 16 384.
"""
import math

import torch
import torch.nn.functional as F

from generator_v3.config import DEFAULTS
from generator_v3.legacy_model import image_gradient_loss

H = W = 128
D = H * W


def beta_schedule(epoch: int, beta_max: float, max_epochs: int, cycles: int, ramp: float) -> float:
    """Calendrier cyclique du v2 (même formule, `epoch` compté à partir de 0) ; indépendant de l'arrêt précoce."""
    return float(beta_max * min(1.0, ((epoch / max(max_epochs - 1, 1)) * cycles) % 1.0 / max(ramp, 1e-8)))


def kl_per_dim(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """kl_j = moyenne sur le lot de 0,5·(μ_j² + exp(lv_j) − 1 − lv_j), en nats ; lv borné à [−10, 10] comme dans
    le v2 (même bornage que l'échantillonnage du postérieur)."""
    lv = logvar.clamp(-10, 10)
    return (0.5 * (mu.pow(2) + lv.exp() - 1.0 - lv)).mean(dim=0)


def kl_per_sample(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    lv = logvar.clamp(-10, 10)
    return (0.5 * (mu.pow(2) + lv.exp() - 1.0 - lv)).sum(dim=1)


def residual_views(recon: torch.Tensor, x: torch.Tensor, names) -> dict:
    """Résidus par vue, à plat (B, D_k).
    (i) `pix` : pixels ; (ii) `grad` : différences premières sur les deux axes ; (iii) `pool2` : après
    avg_pool2d(2) (64 × 64) ; (iv) `pool4` : après avg_pool2d(4) (32 × 32)."""
    B = x.size(0)
    xi, ri = x.view(B, 1, H, W), recon.view(B, 1, H, W)
    out = {}
    for n in names:
        if n == "pix":
            out[n] = (ri - xi).flatten(1)
        elif n == "grad":
            dw = (ri[..., :, 1:] - ri[..., :, :-1]) - (xi[..., :, 1:] - xi[..., :, :-1])
            dh = (ri[..., 1:, :] - ri[..., :-1, :]) - (xi[..., 1:, :] - xi[..., :-1, :])
            out[n] = torch.cat([dw.flatten(1), dh.flatten(1)], dim=1)
        elif n in ("pool2", "pool4"):
            k = 2 if n == "pool2" else 4
            out[n] = (F.avg_pool2d(ri, k) - F.avg_pool2d(xi, k)).flatten(1)
        else:
            raise ValueError(n)
    return out


def sigma_nll(r: torch.Tensor, sigma_min: float):
    """σ-VAE analytique (Rybkin et al., 2021) pour une vue : MSE_k = moyenne de r² sur le lot et les éléments,
    σ_k = sqrt(max(MSE_k, σ_min²)), NLL_k = D_k·(log σ_k + MSE_k / (2σ_k²)) par échantillon. Le gradient
    traverse σ_k (pas de detach). Renvoie (NLL_k, σ_k, plancher actif)."""
    d_k = r.shape[1]
    mse = r.pow(2).mean()
    floor = bool(mse.detach() < sigma_min ** 2)
    sigma = torch.sqrt(torch.clamp(mse, min=sigma_min ** 2))
    nll = d_k * (torch.log(sigma) + mse / (2.0 * sigma.pow(2)))
    return nll, sigma, floor


def compute_loss(loss_name: str, model, recon, x, mu, logvar, beta: float, p: dict = DEFAULTS["loss"]):
    """Perte d'entraînement et termes à journaliser.

    [GEN-3] ancien v2 : `smooth_l1_loss` moyenne par pixel (β = 1 ⇒ ½·MSE sur [0, 1]) + gradient L1 (poids 1)
    + β(t)·(KL_vae + KL_bayes), β_max = 5e-4, KL somme sur 64 dimensions non divisée par D, soit en échelle
    « somme » avec variance 1 un β effectif de D·5e-4 ≈ 8,2.
      - `legacy` : exactement le v2 ; `l1` : même convention, mais vrai L1 (`F.l1_loss`).
      - `sigma`, `sigma_ms`, `sigma_ms_fb` : total PAR ÉCHANTILLON (Σ_k w_k·NLL_k + β(t)·KL) divisé par D,
        β_max = 1 (vraisemblance gaussienne calibrée par σ_k).
    Dans `sigma_ms`, les vues `grad`, `pool2`, `pool4` (poids 0,5) sont des régularisateurs d'échelle : la somme
    des NLL de vues dépendantes n'est PAS une vraisemblance.
    [GEN-4] `sigma_ms_fb` : free bits, KL_fb = Σ_j max(kl_j, λ), λ = 0,1 nat par dimension.
    KL_bayes reste la moyenne par poids du v2 (même β) : elle n'est pas à l'échelle d'un ELBO bayésien complet.
    """
    kl_j = kl_per_dim(mu, logvar)
    kl = kl_j.sum()
    kl_b = model.encoder.kl_loss()
    terms = {"beta": beta, "kl": float(kl.detach()), "kl_bayes": float(kl_b.detach())}
    if loss_name in ("legacy", "l1"):
        # [GEN-3] convention v2 (moyennes par pixel, KL somme non divisée par D)
        rec = F.smooth_l1_loss(recon, x) if loss_name == "legacy" else F.l1_loss(recon, x)
        grad = image_gradient_loss(recon, x)
        loss = rec + p["grad_weight"] * grad + beta * (kl + kl_b)
        terms.update(recon_pix=float(rec.detach()), grad=float(grad.detach()), floor_any=0.0)
    elif loss_name in ("sigma", "sigma_ms", "sigma_ms_fb"):
        names = ["pix"] if loss_name == "sigma" else ["pix", "grad", "pool2", "pool4"]
        nll_total, floor_any = 0.0, False
        for n, r in residual_views(recon, x, names).items():
            nll, sig, floor = sigma_nll(r, p["sigma_min"])
            nll_total = nll_total + p["view_weights"][n] * nll
            floor_any |= floor
            terms[f"recon_{n}"] = float(nll.detach()) / r.shape[1]
            terms[f"sigma_{n}"] = float(sig.detach())
            terms[f"floor_{n}"] = float(floor)
        kl_term = torch.clamp(kl_j, min=p["free_bits_lambda"]).sum() if loss_name == "sigma_ms_fb" else kl
        terms["kl_fb"] = float(kl_term.detach())
        loss = (nll_total + beta * (kl_term + kl_b)) / D
        terms["floor_any"] = float(floor_any)
    else:
        raise ValueError(loss_name)
    terms["total"] = float(loss.detach())
    return loss, terms


def val_nelbo(recon_mu: torch.Tensor, x: torch.Tensor, kl_true: torch.Tensor, sigma_c: float) -> torch.Tensor:
    """[GEN-5] Critère de validation commun à toutes les pertes, PAR PIXEL, moyenne sur les fenêtres :
    (D·log σ_c + Σ(x − x̂)²/(2σ_c²) + KL_vraie) / D, avec σ_c = 0,05 fixe, x̂ reconstruit depuis μ, KL sans
    plancher des free bits et sans KL_bayes. Ne dépend ni de la perte ni du calendrier de β."""
    d = x.shape[1]
    sse = (recon_mu - x).pow(2).sum(dim=1)
    return ((d * math.log(sigma_c) + sse / (2.0 * sigma_c ** 2) + kl_true) / d).mean()
