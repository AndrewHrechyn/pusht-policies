"""Flow Matching policy (Lipman et al., 2023; rectified flow, Liu et al., 2023).

Same encoder and U-Net as DiffusionPolicy; only the objective and the sampler change:
  x_t = (1 - t) * noise + t * action,   t ~ U[0, 1]
  the network regresses the constant velocity v = action - noise,
  sampling integrates dx/dt = v(x, t) from t = 0 (noise) to t = 1 with Euler steps.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..encoders import make_encoder
from ..nets import Unet1D


class FlowMatchingPolicy(nn.Module):
    def __init__(self, obs_type: str, obs_h: int = 2, pred_h: int = 16, infer_steps: int = 10,
                 unet_dims=(256, 512, 1024), pretrained_resnet: bool = False, act_dim: int = 2,
                 time_scale: float = 100.0, t_sampling: str = "uniform"):
        super().__init__()
        self.obs_type, self.pred_h, self.act_dim = obs_type, pred_h, act_dim
        self.enc = make_encoder(obs_type, obs_h, pretrained_resnet)
        self.unet = Unet1D(self.enc.out_dim, act_dim, tuple(unet_dims))
        self.K = infer_steps
        # PosEmb was designed for integer diffusion steps; scale t in [0, 1] to a similar range.
        self.time_scale = time_scale
        self.t_sampling = t_sampling

    def _sample_t(self, n, device):
        if self.t_sampling == "logit_normal":  # puts more weight on mid-trajectory t (SD3)
            return torch.sigmoid(torch.randn(n, device=device))
        return torch.rand(n, device=device)

    def loss(self, b):
        a = b["action"]
        n = torch.randn_like(a)
        t = self._sample_t(a.shape[0], a.device)
        xt = (1 - t.view(-1, 1, 1)) * n + t.view(-1, 1, 1) * a
        v = self.unet(xt, t * self.time_scale, self.enc(b))
        return F.mse_loss(v, a - n)

    @torch.no_grad()
    def predict(self, b, steps: int | None = None):
        K = steps or self.K
        c = self.enc(b)
        x = torch.randn(c.shape[0], self.pred_h, self.act_dim, device=c.device)
        dt = 1.0 / K
        for k in range(K):
            t = torch.tensor([k * dt], device=c.device)
            x = x + dt * self.unet(x, t * self.time_scale, c)
        return x.clamp(-1, 1)
