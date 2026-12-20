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
               device: str = "cuda", seed: int = 0) -> dict:
    torch.manual_seed(seed)
    tr, va = split_episodes(data.ends, seed=seed)
    y = torch.from_numpy(targets(data.state))
    img = torch.from_numpy(data.img)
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
