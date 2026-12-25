"""Modular vision: a ResNet-18 pose estimator + the state-based policy.

Instead of learning image features end-to-end through the diffusion loss (dp_image), a separate
network is trained with direct supervision to read the block pose (x, y, angle) off the 96x96
image; the dataset stores the true state of every frame, so the labels are free. At test time the
estimated pose replaces the true one in the input of the unchanged state policy (dp_state); the
agent position comes from proprioception, as for dp_image.

Targets: x / 256 - 1, y / 256 - 1, sin(angle), cos(angle) (no wrap-around at 2 pi).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision

from .encoders import bn_to_gn


class PoseNet(nn.Module):
    def __init__(self):
        super().__init__()
        r = torchvision.models.resnet18(weights=None)
        r.fc = nn.Linear(512, 4)
        self.net = bn_to_gn(r)

    def forward(self, img_uint8):
        return self.net(img_uint8.float() / 255)

    @torch.no_grad()
    def pose(self, img_uint8) -> np.ndarray:
        """(B, 3, 96, 96) uint8 -> (B, 3) block x, y in px and angle in [0, 2 pi)."""
        o = self(img_uint8).float().cpu().numpy()
        return np.stack([(o[:, 0] + 1) * 256, (o[:, 1] + 1) * 256,
                         np.arctan2(o[:, 2], o[:, 3]) % (2 * np.pi)], 1)


def targets(state: np.ndarray) -> np.ndarray:
    return np.stack([state[:, 2] / 256 - 1, state[:, 3] / 256 - 1,
                     np.sin(state[:, 4]), np.cos(state[:, 4])], 1).astype(np.float32)


def pose_errors(est: np.ndarray, state: np.ndarray) -> dict[str, np.ndarray]:
    """Position error (px) and absolute angle error (degrees) of estimates vs true states."""
    pos = np.linalg.norm(est[:, :2] - state[:, 2:4], axis=1)
    ang = np.degrees(np.abs((est[:, 2] - state[:, 4] + np.pi) % (2 * np.pi) - np.pi))
    return {"pos_px": pos, "ang_deg": ang}


def split_episodes(ends: np.ndarray, val_frac: float = 0.1, seed: int = 0):
    """Frame indices of train / validation episodes (whole episodes held out)."""
    starts = np.concatenate([[0], ends[:-1]])
    rng = np.random.default_rng(seed)
    val = set(rng.choice(len(ends), max(1, round(val_frac * len(ends))), replace=False).tolist())
    tr = np.concatenate([np.arange(s, e) for k, (s, e) in enumerate(zip(starts, ends)) if k not in val])
    va = np.concatenate([np.arange(s, e) for k, (s, e) in enumerate(zip(starts, ends)) if k in val])
    return tr, va


def train_pose(data, out: str, epochs: int = 40, batch_size: int = 128, lr: float = 3e-4,
               device: str = "cuda", seed: int = 0, extra=None) -> dict:
    """`extra` = (img, state) of additional training frames (e.g. synthetic renders); validation
    always uses held-out demonstration episodes."""
    torch.manual_seed(seed)
    tr, va = split_episodes(data.ends, seed=seed)
    img_np, st_np = data.img, data.state
    if extra is not None:
        n0 = len(img_np)
        img_np, st_np = np.concatenate([img_np, extra[0]]), np.concatenate([st_np, extra[1]])
        tr = np.concatenate([tr, np.arange(n0, len(img_np))])
    y = torch.from_numpy(targets(st_np))
    img = torch.from_numpy(img_np)
    model = PoseNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(tr) // batch_size)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    print(f"pose: {len(tr)} train / {len(va)} val frames, {steps} steps on {device}", flush=True)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.from_numpy(np.random.default_rng(seed + ep).permutation(tr))
        ls = []
        for k in range(len(tr) // batch_size):
            idx = perm[k * batch_size:(k + 1) * batch_size]
            with torch.autocast("cuda", torch.float16, enabled=device == "cuda"):
                loss = nn.functional.mse_loss(model(img[idx].to(device)).float(), y[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sch.step()
            ls.append(loss.item())
        if (ep + 1) % 5 == 0 or ep == 0:
            e = evaluate_pose(model, data, va, device)
            print(f"pose epoch {ep + 1}/{epochs} loss {np.mean(ls):.5f} val median "
                  f"{np.median(e['pos_px']):.2f} px {np.median(e['ang_deg']):.2f} deg "
                  f"{time.time() - t0:.0f}s", flush=True)
    e = evaluate_pose(model, data, va, device)
    meta = {"epochs": epochs, "train_sec": time.time() - t0, "val_frames": int(len(va)),
            "train_frames": int(len(tr)), "synthetic_frames": 0 if extra is None else int(len(extra[0])),
            "val_pos_px": e["pos_px"].tolist(), "val_ang_deg": e["ang_deg"].tolist()}
    torch.save({"state_dict": model.state_dict(), "meta": {k: v for k, v in meta.items()
                                                           if not k.startswith("val_")}}, out)
    return meta


@torch.no_grad()
def evaluate_pose(model, data, idx, device="cuda", bs=512) -> dict[str, np.ndarray]:
    model.eval()
    est = np.concatenate([model.pose(torch.from_numpy(data.img[idx[i:i + bs]]).to(device))
                          for i in range(0, len(idx), bs)])
    return pose_errors(est, data.state[idx])


def load_pose(path: str, device="cpu") -> PoseNet:
    m = PoseNet()
    m.load_state_dict(torch.load(path, map_location=device)["state_dict"])
    return m.to(device).eval()


def modular_act_fn(policy, norms, h, posenet, device="cpu", log: list | None = None):
    """dp_state driven by estimated block poses. Observations: {"image", "agent_pos", "state"};
    the true "state" is used only to log the estimation error, never as policy input."""

    def f(hist):
        imgs = torch.from_numpy(np.stack([x["image"] for x in hist])).to(device)
        est = posenet.pose(imgs)
        s = np.concatenate([np.stack([x["agent_pos"] for x in hist]), est], 1).astype(np.float32)
        if log is not None:
            log.append(pose_errors(est[-1:], hist[-1]["state"][None]))
        b = {"obs": torch.from_numpy(norms["state"].n(s).astype(np.float32))[None].to(device)}
        a = norms["action"].u(policy.predict(b)[0].float().cpu().numpy())
        return a[h.obs - 1:h.obs - 1 + h.act]

    return f


# ---------------------------------------------------------------- synthetic training data

def sample_state(rng: np.random.Generator) -> np.ndarray:
    """Random block pose over the whole reachable area; the agent is near the block half of the
    time (contact and occlusion are where the estimator fails), anywhere otherwise."""
    bx, by = rng.uniform(60, 452, 2)
    th = rng.uniform(0, 2 * np.pi)
    if rng.random() < 0.5:
        r, phi = rng.uniform(20, 90), rng.uniform(0, 2 * np.pi)
        ax, ay = bx + r * np.cos(phi), by + r * np.sin(phi)
    else:
        ax, ay = rng.uniform(20, 492, 2)
    return np.array([np.clip(ax, 20, 492), np.clip(ay, 20, 492), bx, by, th])


def render_random_states(n: int, seed: int = 0, max_shift: float = 2.0):
    """Render n random states. The label is the state the simulator reports after placing the
    bodies (one physics step can push an overlapping agent away); samples where the bodies moved
    by more than `max_shift` px (heavy overlap) are rejected. Returns (img (n,3,96,96) uint8, state (n,5))."""
    from .env_utils import get_obs, make_env

    env, rng = make_env(96), np.random.default_rng(seed)
    env.seed(0)
    env.reset()
    imgs, states = np.empty((n, 3, 96, 96), np.uint8), np.empty((n, 5), np.float32)
    k = 0
    while k < n:
        s = sample_state(rng)
        env.agent.velocity = (0, 0)
        env.block.velocity, env.block.angular_velocity = (0, 0), 0
        env._set_state(s)
        o = get_obs(env, "image+state")
        if np.abs(o["state"][:4] - s[:4]).max() > max_shift:
            continue
        imgs[k], states[k] = o["image"], o["state"]
        k += 1
    return imgs, states
