"""Closed-loop evaluation in PushTEnv.

Protocol (identical for every method): seeds `seed_start .. seed_start + episodes - 1`
(training-time PPO seeds are 0..99999, so they never overlap), at most `max_steps` env steps,
score = max env reward over the episode (coverage / 0.95, clipped to 1),
success = coverage > 95% at any step (env `done`).
"""
from __future__ import annotations

import collections
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .data import Horizons, Norm
from .env_utils import get_obs, make_env, render_frame

ActFn = Callable[[list], np.ndarray]  # observation history -> (n, 2) absolute env actions


def policy_act_fn(policy, norms: dict[str, Norm], h: Horizons, device="cpu") -> ActFn:
    """Receding horizon: predict `pred` actions, execute `act` of them starting at the current step."""
    obs_type = policy.obs_type

    def f(hist):
        if obs_type == "state":
            b = {"obs": torch.from_numpy(norms["state"].n(np.stack(hist)).astype(np.float32))[None]}
        else:
            b = {"image": torch.from_numpy(np.stack([x["image"] for x in hist]))[None],
                 "agent_pos": torch.from_numpy(
                     norms["pos"].n(np.stack([x["agent_pos"] for x in hist])).astype(np.float32))[None]}
        b = {k: v.to(device) for k, v in b.items()}
        a = norms["action"].u(policy.predict(b)[0].float().cpu().numpy())
        return a[h.obs - 1:h.obs - 1 + h.act]

    return f


def random_act_fn(n: int = 8, rng: np.random.Generator | None = None) -> ActFn:
    rng = rng or np.random.default_rng(0)
    return lambda hist: rng.uniform(0, 512, (n, 2))


def evaluate(act_fn: ActFn, obs_type: str = "state", obs_h: int = 2, episodes: int = 100,
             seed_start: int = 100000, max_steps: int = 300, n_videos: int = 0,
             video_dir: str | Path = "videos", name: str = "policy", verbose: bool = True,
             physics: str | dict | None = None) -> list[dict]:
    """`physics`: a test set of `physics.TEST_SETS` (parameters drawn per seed, identical for every
    policy) or one fixed parameter dict; None = the unmodified env."""
    from . import physics as phys
    env, res = make_env(96), []
    if n_videos:
        import imageio
        Path(video_dir).mkdir(parents=True, exist_ok=True)
    for i in range(episodes):
        seed = seed_start + i
        env.seed(seed)
        env.reset()
        params = None
        if physics is not None:
            params = phys.episode_params(physics, seed) if isinstance(physics, str) else physics
            phys.apply(env, params)
        hist = collections.deque([get_obs(env, obs_type)] * obs_h, maxlen=obs_h)
        rew, done, step, frames = [0.0], False, 0, []
        rec = i < n_videos
        if rec:
            frames.append(render_frame(env))
        while not done and step < max_steps:
            for a in act_fn(list(hist)):
                _, r, done, _ = env.step(a)
                hist.append(get_obs(env, obs_type))
                rew.append(float(r))
                step += 1
                if rec:
                    frames.append(render_frame(env))
                if done or step >= max_steps:
                    break
        if rec:
            imageio.mimsave(Path(video_dir) / f"{name}_seed{seed}.mp4", frames + frames[-1:] * 10, fps=10)
        res.append({"seed": seed, "score": max(rew), "success": bool(done), "steps": step})
        if params is not None:
            res[-1]["physics"] = params
        if verbose and (i + 1) % 10 == 0:
            sc = np.mean([r["score"] for r in res])
            print(f"  {name}: {i + 1}/{episodes} episodes, mean score {sc:.3f}", flush=True)
    return res


def summarize(res: list[dict]) -> dict:
    sc = np.array([r["score"] for r in res])
    return {"episodes": len(sc), "mean_score": float(sc.mean()),
            "ci95": float(1.96 * sc.std(ddof=1) / np.sqrt(len(sc))) if len(sc) > 1 else 0.0,
            "success_rate": float(np.mean([r["success"] for r in res])),
            "mean_steps": float(np.mean([r["steps"] for r in res]))}
