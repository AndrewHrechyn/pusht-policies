"""Train PPO from scratch (no demonstrations).

  python scripts/train_ppo.py --config configs/ppo.yaml
  python scripts/train_ppo.py --config configs/ppo.yaml --steps 2000000 --n-proc 4   # quick run
  python scripts/train_ppo.py --config configs/ppo_dr.yaml --ckpt checkpoints/ppo_dr.pt --log results/ppo_dr_log.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if __name__ == "__main__":  # required for multiprocessing with spawn (Windows / macOS)
    import torch
    from pusht_policies.checkpoint import load_config
    from pusht_policies.rl import ppo

    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/ppo.yaml")
    p.add_argument("--steps", type=int)
    p.add_argument("--n-proc", type=int)
    p.add_argument("--envs-per-proc", type=int)
    p.add_argument("--ckpt", default="checkpoints/ppo_fixed.pt")
    p.add_argument("--log", default="results/ppo_fixed_log.csv")
    a = p.parse_args()

    c = load_config(a.config)
    dev = c.get("device", "cpu")
    if dev == "cuda" and not torch.cuda.is_available():
        dev = "cpu"
    ppo.train(a.steps or c["steps"], a.n_proc or c["n_proc"], a.envs_per_proc or c["envs_per_proc"],
              c["rollout"], a.ckpt, a.log, dev, c["ent_coef"], c["gamma"],
              c.get("ent_coef_final", c["ent_coef"]), c.get("domain_randomization", False))
