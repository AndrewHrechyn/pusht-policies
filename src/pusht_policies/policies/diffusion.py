"""Diffusion Policy (Chi et al., 2023): DDPM training, deterministic DDIM sampling.

The U-Net predicts the noise added to a normalised action chunk, conditioned on the
observation encoding and the timestep (via FiLM).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..encoders import make_encoder
from ..nets import Unet1D


def cosine_alphas_cumprod(T: int) -> torch.Tensor:
    """Squared-cosine schedule (Nichol & Dhariwal, 2021)."""
    s = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos(((s / T) + 0.008) / 1.008 * math.pi / 2) ** 2
    betas = (1 - f[1:] / f[:-1]).clamp(max=0.999).float()
    return torch.cumprod(1 - betas, 0)


class DiffusionPolicy(nn.Module):
    def __init__(self, obs_type: str, obs_h: int = 2, pred_h: int = 16, T: int = 100,
                 infer_steps: int = 16, unet_dims=(256, 512, 1024), pretrained_resnet: bool = False,
                 act_dim: int = 2):
        super().__init__()
        self.obs_type, self.pred_h, self.act_dim = obs_type, pred_h, act_dim
        self.enc = make_encoder(obs_type, obs_h, pretrained_resnet)
        self.unet = Unet1D(self.enc.out_dim, act_dim, tuple(unet_dims))
        self.T, self.K = T, infer_steps
        self.register_buffer("ac", cosine_alphas_cumprod(T))

    def loss(self, b):
        a = b["action"]
        n = torch.randn_like(a)
        t = torch.randint(0, self.T, (a.shape[0],), device=a.device)
        ac = self.ac[t].view(-1, 1, 1)
        return F.mse_loss(self.unet(ac.sqrt() * a + (1 - ac).sqrt() * n, t, self.enc(b)), n)

    @torch.no_grad()
    def predict(self, b, steps: int | None = None):
        """DDIM (eta = 0) with `steps` evenly spaced timesteps; x0 is clipped to [-1, 1]."""
        K = steps or self.K
        c = self.enc(b)
        x = torch.randn(c.shape[0], self.pred_h, self.act_dim, device=c.device)
        ts = torch.linspace(self.T - 1, 0, K).round().long().tolist()
        one = torch.tensor(1.0, device=c.device)
        for k, t in enumerate(ts):
            at = self.ac[t]
            ap = self.ac[ts[k + 1]] if k + 1 < len(ts) else one
            eps = self.unet(x, torch.tensor([t], device=c.device), c)
            x0 = ((x - (1 - at).sqrt() * eps) / at.sqrt()).clamp(-1, 1)
            eps = (x - at.sqrt() * x0) / (1 - at).sqrt()  # re-derive eps from the clipped x0
            x = ap.sqrt() * x0 + (1 - ap).sqrt() * eps
        return x
