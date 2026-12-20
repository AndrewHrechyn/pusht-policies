"""Evaluate a policy in PushTEnv and merge per-episode results into results/results.json.

  python scripts/eval.py --ckpt checkpoints/dp_state_s0.pt --name dp_state
  python scripts/eval.py --ckpt checkpoints/dp_state.pt                   # legacy notebook checkpoint
  python scripts/eval.py --ckpt checkpoints/dp_state.pt --infer-steps 4 --name dp_state_K4
  python scripts/eval.py --ppo checkpoints/ppo.pt --name ppo
  python scripts/eval.py --random --name random
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pusht_policies.data import DEFAULT_ZARR, Horizons  # noqa: E402
from pusht_policies.evaluate import evaluate, policy_act_fn, random_act_fn, summarize  # noqa: E402


def merge_results(path: Path, name: str, res: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    allres = json.loads(path.read_text()) if path.exists() else {}
    allres[name] = res
    path.write_text(json.dumps(allres, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--ckpt", help="IL checkpoint (new or legacy format)")
    g.add_argument("--ppo", help="PPO checkpoint")
    g.add_argument("--random", action="store_true")
    p.add_argument("--name")
    p.add_argument("--config", help="config for a legacy checkpoint (default configs/<ckpt stem>.yaml)")
    p.add_argument("--data", default=DEFAULT_ZARR, help="dataset, only needed for legacy checkpoints")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed-start", type=int, default=100000)
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--videos", type=int, default=8)
    p.add_argument("--video-dir", default="videos")
    p.add_argument("--infer-steps", type=int, help="override denoising / integration steps")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="results/results.json")
    a = p.parse_args()

    if a.random:
        name, act_fn, obs_type, obs_h = a.name or "random", random_act_fn(8), "state", 2
    elif a.ppo:
        from pusht_policies.rl import ppo
        name = a.name or "ppo"
        act_fn, obs_type, obs_h = ppo.make_act_fn(ppo.load_policy(a.ppo, a.device), a.device), "state", 2
    else:
        from pusht_policies.checkpoint import load_checkpoint
        pol, cfg, norms = load_checkpoint(a.ckpt, a.device, a.config, a.data)
        if a.infer_steps:
            pol.K = a.infer_steps
        name = a.name or cfg["name"]
        h = Horizons(**cfg["horizons"])
        act_fn, obs_type, obs_h = policy_act_fn(pol, norms, h, a.device), pol.obs_type, h.obs

    torch.manual_seed(0)
    res = evaluate(act_fn, obs_type, obs_h, a.episodes, a.seed_start, a.max_steps, a.videos, a.video_dir, name)
    s = summarize(res)
    print(f"{name}: score {s['mean_score']:.3f} +- {s['ci95']:.3f}, success {s['success_rate']:.2f} "
          f"({s['episodes']} episodes)")
    merge_results(Path(a.out), name, res)
