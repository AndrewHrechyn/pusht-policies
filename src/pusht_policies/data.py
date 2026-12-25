"""Push-T dataset: zarr loading, min-max normalisation and windowed samples."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

DEFAULT_ZARR = "data/pusht/pusht_cchi_v7_replay.zarr"


@dataclass
class Horizons:
    obs: int = 2    # observation history fed to the policy
    pred: int = 16  # length of the predicted action chunk
    act: int = 8    # actions actually executed before re-planning


class Norm:
    """Per-dimension min-max scaling to [-1, 1]."""

    def __init__(self, lo: np.ndarray, hi: np.ndarray):
        self.lo, self.hi = np.asarray(lo, np.float32), np.asarray(hi, np.float32)

    @classmethod
    def fit(cls, x: np.ndarray) -> "Norm":
        return cls(x.min(0), x.max(0))

    def n(self, x):
        return (x - self.lo) / (self.hi - self.lo) * 2 - 1

    def u(self, x):
        return (x + 1) / 2 * (self.hi - self.lo) + self.lo

    def to_dict(self) -> dict:
        return {"lo": self.lo.tolist(), "hi": self.hi.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "Norm":
        return cls(np.array(d["lo"]), np.array(d["hi"]))


@dataclass
class PushTData:
    state: np.ndarray    # (N, 5)  agent xy, block xy, block angle
    action: np.ndarray   # (N, 2)  target agent xy
    img: np.ndarray      # (N, 3, 96, 96) uint8
    ends: np.ndarray     # (E,) episode end indices

    def norms(self) -> dict[str, Norm]:
        return {"state": Norm.fit(self.state), "pos": Norm.fit(self.state[:, :2]),
                "action": Norm.fit(self.action)}


def load_pusht(path: str = DEFAULT_ZARR, load_images: bool = True) -> PushTData:
    import zarr

    root = zarr.open(path, "r")
    state = root["data"]["state"][:].astype(np.float32)
    action = root["data"]["action"][:].astype(np.float32)
    ends = root["meta"]["episode_ends"][:]
    if load_images:
        src = root["data"]["img"]
        img = np.empty((src.shape[0], 3, 96, 96), np.uint8)
        for i in range(0, len(img), 2048):  # chunked: the float32 source is ~2.8 GB
            img[i:i + 2048] = np.moveaxis(src[i:i + 2048], -1, 1).clip(0, 255).astype(np.uint8)
    else:
        img = np.zeros((0, 3, 96, 96), np.uint8)
    return PushTData(state, action, img, ends)


def norms_to_dict(norms: dict[str, Norm]) -> dict:
    return {k: v.to_dict() for k, v in norms.items()}


def norms_from_dict(d: dict) -> dict[str, Norm]:
    return {k: Norm.from_dict(v) for k, v in d.items()}


def make_indices(ends: np.ndarray, h: Horizons) -> list[tuple[int, int, int]]:
    """(episode start, episode length, window start) for every training window.

    Windows may start before the episode (padded with the first frame) and end after it
    (padded with the last frame), as in the original Diffusion Policy implementation.
    """
    idx = []
    for e in range(len(ends)):
        s0 = 0 if e == 0 else int(ends[e - 1])
        L = int(ends[e]) - s0
        for t in range(-(h.obs - 1), L - h.pred + h.act):
            idx.append((s0, L, t))
    return idx


class WindowDS(torch.utils.data.Dataset):
    """`obs_noise` (state policies only) perturbs the block pose in the observation, so that the
    policy learns to tolerate an imperfect pose estimator. Each frame gets Gaussian noise with
    std `pos_px` / `ang_deg`, or with probability `outlier_p` the larger `outlier_pos_px` /
    `outlier_ang_deg`. Actions are left untouched."""

    def __init__(self, data: PushTData, norms: dict[str, Norm], obs_type: str, h: Horizons,
                 obs_noise: dict | None = None):
        assert obs_type in ("state", "image")
        assert obs_noise is None or obs_type == "state"
        self.data, self.obs_type, self.h = data, obs_type, h
        self.norms, self.noise = norms, obs_noise
        self.idx = make_indices(data.ends, h)
        self.act = norms["action"].n(data.action).astype(np.float32)
        self.state = norms["state"].n(data.state).astype(np.float32)
        self.pos = norms["pos"].n(data.state[:, :2]).astype(np.float32)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        s0, L, t = self.idx[i]
        rows = s0 + np.clip(np.arange(t, t + self.h.pred), 0, L - 1)
        out = {"action": torch.from_numpy(self.act[rows])}
        o = rows[:self.h.obs]
        if self.obs_type == "state" and self.noise:
            out["obs"] = torch.from_numpy(self._noisy(self.data.state[o]))
        elif self.obs_type == "state":
            out["obs"] = torch.from_numpy(self.state[o])
        else:
            out["image"] = torch.from_numpy(self.data.img[o])
            out["agent_pos"] = torch.from_numpy(self.pos[o])
        return out

    def _noisy(self, s: np.ndarray) -> np.ndarray:
        z, n = self.noise, len(s)
        out = np.random.random(n) < z.get("outlier_p", 0.0)
        sp = np.where(out, z.get("outlier_pos_px", 0.0), z["pos_px"])
        sa = np.radians(np.where(out, z.get("outlier_ang_deg", 0.0), z["ang_deg"]))
        s = s.copy()
        s[:, 2:4] += np.random.randn(n, 2) * sp[:, None]
        s[:, 4] = (s[:, 4] + np.random.randn(n) * sa) % (2 * np.pi)
        return self.norms["state"].n(s).astype(np.float32)
