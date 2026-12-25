"""Training loop shared by all imitation-learning policies.

AdamW + linear warm-up (500 steps) + cosine decay, grad clipping at 1.0, EMA of weights
(the EMA copy is what gets saved and evaluated), optional fp16 autocast on CUDA.
"""
from __future__ import annotations

import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .checkpoint import save_checkpoint
from .data import Horizons, PushTData, WindowDS
from .policies import make_policy


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train(cfg: dict, data: PushTData, out_ckpt: str | Path, device: str = "cuda", seed: int = 0,
          log_every: int = 10, max_batches: int | None = None) -> dict:
    """Train one policy and save the EMA checkpoint. Returns {"losses": [...], "train_sec": ...}.

    `max_batches` caps batches per epoch (only for smoke tests).
    """
    set_seed(seed)
    t = cfg["train"]
    h = Horizons(**cfg["horizons"])
    norms = data.norms()
    ds = WindowDS(data, norms, cfg["obs_type"], h, cfg.get("obs_noise"))
    g = torch.Generator().manual_seed(seed)
    dl = torch.utils.data.DataLoader(ds, t["batch_size"], shuffle=True, drop_last=True,
                                     num_workers=t.get("num_workers", 0),
                                     pin_memory=device == "cuda", generator=g)
    pol = make_policy(cfg).to(device)
    ema = copy.deepcopy(pol).eval()
    decay = t["ema_decay"]
    opt = torch.optim.AdamW(pol.parameters(), lr=t["lr"], weight_decay=t.get("weight_decay", 1e-6))
    steps_per_epoch = min(len(dl), max_batches) if max_batches else len(dl)
    total = t["epochs"] * steps_per_epoch
    warmup = t.get("warmup_steps", 500)
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, s / warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    amp = bool(t.get("amp", False)) and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    n_params = sum(p.numel() for p in pol.parameters()) / 1e6
    print(f"[{cfg['name']}] seed {seed}, {n_params:.2f}M params, {len(ds)} windows, "
          f"{steps_per_epoch} batches/epoch on {device}", flush=True)

    hist, t0 = [], time.time()
    for ep in range(t["epochs"]):
        pol.train()
        ls = []
        for k, b in enumerate(dl):
            if max_batches and k >= max_batches:
                break
            b = {kk: v.to(device, non_blocking=True) for kk, v in b.items()}
            with torch.autocast("cuda", torch.float16, enabled=amp):
                loss = pol.loss(b)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(pol.parameters(), t.get("grad_clip", 1.0))
            scaler.step(opt)
            scaler.update()
            sch.step()
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), pol.parameters()):
                    pe.mul_(decay).add_(p.detach(), alpha=1 - decay)
                for be, bb in zip(ema.buffers(), pol.buffers()):
                    be.copy_(bb)
            ls.append(loss.item())
        hist.append(float(np.mean(ls)))
        if (ep + 1) % log_every == 0 or ep == 0 or ep + 1 == t["epochs"]:
            print(f"[{cfg['name']}] epoch {ep + 1}/{t['epochs']} loss {hist[-1]:.5f} "
                  f"{time.time() - t0:.0f}s", flush=True)
    train_sec = time.time() - t0
    meta = {"seed": seed, "losses": hist, "train_sec": train_sec, "params_m": n_params}
    save_checkpoint(out_ckpt, ema, cfg, norms, meta)
    Path(out_ckpt).with_suffix(".losses.json").write_text(json.dumps(meta))
    return meta
