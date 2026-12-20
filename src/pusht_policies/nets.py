"""Conditional 1-D U-Net over action sequences (noise / velocity predictor)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class PosEmb(nn.Module):
    """Sinusoidal embedding of the diffusion timestep."""

    def __init__(self, d: int):
        super().__init__()
        self.d = d

    def forward(self, t):
        h = self.d // 2
        f = torch.exp(torch.arange(h, device=t.device) * -(math.log(10000) / (h - 1)))
        x = t[:, None].float() * f[None]
        return torch.cat([x.sin(), x.cos()], -1)


def conv(i: int, o: int, k: int = 5) -> nn.Sequential:
    return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.GroupNorm(8, o), nn.Mish())


class ResBlock(nn.Module):
    """Two convs with FiLM conditioning (per-channel scale and bias) in between."""

    def __init__(self, i: int, o: int, c: int):
        super().__init__()
        self.c1, self.c2 = conv(i, o), conv(o, o)
        self.film = nn.Sequential(nn.Mish(), nn.Linear(c, 2 * o))
        self.res = nn.Conv1d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x, c):
        s, b = self.film(c).unsqueeze(-1).chunk(2, 1)
        return self.c2(s * self.c1(x) + b) + self.res(x)


class Unet1D(nn.Module):
    """x: (B, T, act_dim), t: (B,) or (1,), cond: (B, cond_dim) -> (B, T, act_dim).

    T must be divisible by 2 ** (len(dims) - 1).
    """

    def __init__(self, cond_dim: int, act_dim: int = 2, dims=(256, 512, 1024), ted: int = 128):
        super().__init__()
        self.temb = nn.Sequential(PosEmb(ted), nn.Linear(ted, ted * 4), nn.Mish(), nn.Linear(ted * 4, ted))
        c = ted + cond_dim
        io = list(zip([act_dim] + list(dims[:-1]), dims))
        self.down = nn.ModuleList([
            nn.ModuleList([ResBlock(i, o, c), ResBlock(o, o, c),
                           nn.Conv1d(o, o, 3, 2, 1) if k < len(io) - 1 else nn.Identity()])
            for k, (i, o) in enumerate(io)])
        self.mid = nn.ModuleList([ResBlock(dims[-1], dims[-1], c), ResBlock(dims[-1], dims[-1], c)])
        self.up = nn.ModuleList([
            nn.ModuleList([ResBlock(o * 2, i, c), ResBlock(i, i, c), nn.ConvTranspose1d(i, i, 4, 2, 1)])
            for i, o in reversed(io[1:])])
        self.final = nn.Sequential(conv(dims[0], dims[0]), nn.Conv1d(dims[0], act_dim, 1))

    def forward(self, x, t, cond):
        x = x.transpose(1, 2)
        c = torch.cat([self.temb(t.expand(x.shape[0])), cond], -1)
        hs = []
        for r1, r2, d in self.down:
            x = r2(r1(x, c), c)
            hs.append(x)
            x = d(x)
        for m in self.mid:
            x = m(x, c)
        for r1, r2, u in self.up:
            x = u(r2(r1(torch.cat([x, hs.pop()], 1), c), c))
        return self.final(x).transpose(1, 2)
