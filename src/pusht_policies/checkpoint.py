"""Checkpoint I/O.

New format: {"format": 1, "config": cfg, "norms": {...}, "state_dict": ..., "meta": {...}}.
Legacy format (from the original lab notebook): a bare EMA state_dict; the config is then taken
from configs/<name>.yaml and the normalisers are refitted on the dataset (they are deterministic
min/max values, so this reproduces the originals exactly).
"""
from __future__ import annotations

from pathlib import Path

import torch
import yaml

from .data import DEFAULT_ZARR, load_pusht, norms_from_dict, norms_to_dict
from .env_utils import REPO_ROOT
from .policies import make_policy


def load_config(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def save_checkpoint(path, policy, cfg, norms, meta=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": 1, "config": cfg, "norms": norms_to_dict(norms),
                "state_dict": policy.state_dict(), "meta": meta or {}}, path)


def load_checkpoint(path, device="cpu", config: str | Path | None = None, zarr_path: str = DEFAULT_ZARR):
    """Returns (policy in eval mode, cfg, norms)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    if isinstance(ck, dict) and ck.get("format") == 1:
        cfg, norms, sd = ck["config"], norms_from_dict(ck["norms"]), ck["state_dict"]
    else:  # legacy bare state_dict
        config = config or REPO_ROOT / "configs" / f"{Path(path).stem}.yaml"
        cfg, sd = load_config(config), ck
        norms = load_pusht(zarr_path, load_images=False).norms()
    pol = make_policy(cfg)
    pol.load_state_dict(sd)
    return pol.to(device).eval(), cfg, norms
