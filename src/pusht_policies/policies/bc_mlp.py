"""Explicit behaviour cloning: MLP regresses the whole action chunk with MSE.

Unimodal by construction: when demonstrations go around the block both ways,
the MSE optimum is their average, which is usually a bad action.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPPolicy(nn.Module):
    obs_type = "state"

    def __init__(self, obs_h: int = 2, pred_h: int = 16, hidden: int = 512, depth: int = 4,
                 dropout: float = 0.1, act_dim: int = 2):
        super().__init__()
        self.pred_h, self.act_dim = pred_h, act_dim
        layers, d = [], 5 * obs_h
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.Mish(), nn.Dropout(dropout)]
            d = hidden
        self.net = nn.Sequential(*layers, nn.Linear(d, act_dim * pred_h))

    def forward(self, b):
        return self.net(b["obs"].flatten(1)).view(-1, self.pred_h, self.act_dim)

    def loss(self, b):
        return F.mse_loss(self(b), b["action"])

    @torch.no_grad()
    def predict(self, b):
        return self(b)
