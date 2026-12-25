"""Robustness to changed physics: one policy, every condition, saved to results/physics/<name>.json.

Conditions (src/pusht_policies/physics.py):
  random      - 100 episodes, all parameters drawn per episode from the PPO-DR training box
  wide        - 100 episodes, drawn from a wider box (partly outside what PPO-DR saw)
  <param>=<v> - 50 episodes, one parameter changed, the rest nominal (one-factor sweep)
The nominal env itself is the main evaluation in results/results.json (same seeds).
Physics per episode depends only on the seed, so every policy meets the same worlds.

  python scripts/eval_physics.py --ppo checkpoints/ppo_fixed.pt --name ppo_fixed
  python scripts/eval_physics.py --ckpt checkpoints/dp_state.pt --name dp_state
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pusht_policies import physics as P  # noqa: E402
from pusht_policies.data import DEFAULT_ZARR, Horizons  # noqa: E402
from pusht_policies.evaluate import evaluate, policy_act_fn, summarize  # noqa: E402


def conditions():
    out = [("random", "random", 100), ("wide", "wide", 100)]
    for k, vals in P.SWEEP.items():
        for v in vals:
            if v != P.NOMINAL[k]:
                out.append((f"{k}={v:g}", dict(P.NOMINAL, **{k: v}), 50))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--ckpt")
    g.add_argument("--ppo")
    p.add_argument("--name", required=True)
    p.add_argument("--data", default=DEFAULT_ZARR)
    p.add_argument("--only", nargs="*", help="run only these condition names")
    p.add_argument("--seed-start", type=int, default=100000)
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    if a.ppo:
        from pusht_policies.rl import ppo
        act_fn, obs_h = ppo.make_act_fn(ppo.load_policy(a.ppo, a.device), a.device), 2
    else:
        from pusht_policies.checkpoint import load_checkpoint
        pol, cfg, norms = load_checkpoint(a.ckpt, a.device, None, a.data)
        assert pol.obs_type == "state", "physics tests use state policies"
        h = Horizons(**cfg["horizons"])
        act_fn, obs_h = policy_act_fn(pol, norms, h, a.device), h.obs

    out = Path("results/physics") / f"{a.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    for cname, phys, n in conditions():
        if a.only and cname not in a.only:
            continue
        torch.manual_seed(0)
        res = evaluate(act_fn, "state", obs_h, n, a.seed_start, a.max_steps, 0, name=a.name,
                       verbose=False, physics=phys)
        s = summarize(res)
        print(f"{a.name} {cname:>14}: success {s['success_rate']:.2f}, score {s['mean_score']:.3f}", flush=True)
        allres = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
        allres[cname] = res
        out.write_text(json.dumps(allres), encoding="utf-8")
