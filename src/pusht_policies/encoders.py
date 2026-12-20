"""Observation encoders. Both return a flat conditioning vector of size `out_dim`."""
from __future__ import annotations

import torch
import torch.nn as nn
import torchvision


class StateEnc(nn.Module):
    """Normalised 5-D state for each of the `obs_h` frames, concatenated."""

    def __init__(self, obs_h: int = 2):
        super().__init__()
        self.out_dim = 5 * obs_h

    def forward(self, b):
        return b["obs"].flatten(1)


def bn_to_gn(m: nn.Module) -> nn.Module:
    """Replace BatchNorm with GroupNorm: BN statistics interact badly with EMA weights
    and small batches (Chi et al., 2023)."""
    for k, ch in m.named_children():
        if isinstance(ch, nn.BatchNorm2d):
            setattr(m, k, nn.GroupNorm(ch.num_features // 16, ch.num_features))
        else:
            bn_to_gn(ch)
    return m


class ImageEnc(nn.Module):
    """ResNet-18 (GroupNorm) on 84x84 crops + normalised agent position, per frame.

    Random crop during training, centre crop at evaluation.
    """

    def __init__(self, obs_h: int = 2, pretrained: bool = False, crop: int = 84):
        super().__init__()
        self.obs_h, self.crop = obs_h, crop
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet18(weights=weights)
        r.fc = nn.Identity()
        # GroupNorm replaces BN after loading, so pretrained affine params are re-initialised
        # while conv weights are kept.
        self.net = bn_to_gn(r)
        self.out_dim = (512 + 2) * obs_h

    def forward(self, b):
        x = b["image"].flatten(0, 1).float() / 255
        m = x.shape[-1] - self.crop
        if self.training:
            i, j = torch.randint(0, m + 1, (2,)).tolist()
        else:
            i = j = m // 2
        f = self.net(x[..., i:i + self.crop, j:j + self.crop]).view(b["image"].shape[0], self.obs_h, -1)
        return torch.cat([f, b["agent_pos"]], -1).flatten(1)


def make_encoder(obs_type: str, obs_h: int, pretrained: bool = False) -> nn.Module:
    return StateEnc(obs_h) if obs_type == "state" else ImageEnc(obs_h, pretrained)
