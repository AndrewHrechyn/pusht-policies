"""Policy registry. Every policy implements `loss(batch)` and `predict(batch)` on normalised
actions of shape (B, pred_h, 2) and exposes `obs_type` ("state" or "image")."""
from __future__ import annotations

from .bc_mlp import MLPPolicy
from .diffusion import DiffusionPolicy
from .flow_matching import FlowMatchingPolicy

REGISTRY = {"bc_mlp": MLPPolicy, "diffusion": DiffusionPolicy, "flow_matching": FlowMatchingPolicy}


def make_policy(cfg: dict):
    """Build a policy from a config dict (see configs/*.yaml)."""
    kind = cfg["policy"]
    h = cfg["horizons"]
    model = dict(cfg.get("model", {}))
    if kind == "bc_mlp":
        return MLPPolicy(obs_h=h["obs"], pred_h=h["pred"], **model)
    return REGISTRY[kind](cfg["obs_type"], obs_h=h["obs"], pred_h=h["pred"], **model)


__all__ = ["MLPPolicy", "DiffusionPolicy", "FlowMatchingPolicy", "REGISTRY", "make_policy"]
