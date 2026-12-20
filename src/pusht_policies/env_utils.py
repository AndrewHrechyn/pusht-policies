"""Thin helpers around PushTEnv from the course repo (third_party/push_t_lab)."""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def ensure_pusht_on_path() -> None:
    """Make `import pusht_env` work. Looks at $PUSHT_LAB_DIR, then third_party/push_t_lab."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    warnings.filterwarnings("ignore", module="gym")
    lab = Path(os.environ.get("PUSHT_LAB_DIR", REPO_ROOT / "third_party" / "push_t_lab"))
    if not (lab / "pusht_env").is_dir():
        raise FileNotFoundError(
            f"Push-T env not found at {lab}. Run `git submodule update --init` "
            "or set PUSHT_LAB_DIR to a clone of https://github.com/YaroslavHladun/push_t_lab")
    if str(lab) not in sys.path:
        sys.path.insert(0, str(lab))


def make_env(render_size: int = 96):
    ensure_pusht_on_path()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from pusht_env.pusht_env import PushTEnv
    return PushTEnv(render_size=render_size)


def get_obs(env, obs_type: str):
    """State vector, or {"image": (3, 96, 96) uint8, "agent_pos": (2,)} for image policies.

    "image+state" also returns the true state (for logging pose-estimation errors only).
    """
    s = env._get_observation()
    if obs_type == "state":
        return s
    env.render_action = False
    o = {"image": np.moveaxis(env._render_frame("rgb_array"), -1, 0).copy(), "agent_pos": s[:2]}
    if obs_type == "image+state":
        o["state"] = s
    return o


def render_frame(env, size: int = 384) -> np.ndarray:
    """High-resolution frame for videos (with the action marker); restores the 96 px policy view."""
    old = env.render_size
    env.render_size, env.render_action = size, True
    img = env._render_frame("rgb_array")
    env.render_size = old
    return img
