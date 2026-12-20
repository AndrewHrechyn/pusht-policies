"""Train an imitation-learning policy, then (optionally) evaluate it.

  python scripts/train.py --config configs/dp_state.yaml --seed 0
  python scripts/train.py --config configs/fm_state.yaml --seed 0 --eval

Checkpoint: checkpoints/<name>_s<seed>.pt (EMA weights + config + normalisers).
With --eval, per-episode results are merged into results/results.json under "<name>_s<seed>".
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pusht_policies.checkpoint import load_config  # noqa: E402
from pusht_policies.data import DEFAULT_ZARR, load_pusht  # noqa: E402
from pusht_policies.training import train  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data", default=DEFAULT_ZARR)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int, help="override train.epochs")
    p.add_argument("--max-batches", type=int, help="cap batches per epoch (smoke tests only)")
    p.add_argument("--out", help="checkpoint path (default checkpoints/<name>_s<seed>.pt)")
    p.add_argument("--eval", action="store_true", help="evaluate after training")
    p.add_argument("--episodes", type=int, help="override eval.episodes")
    a = p.parse_args()

    cfg = load_config(a.config)
    if a.epochs:
        cfg["train"]["epochs"] = a.epochs
    out = a.out or f"checkpoints/{cfg['name']}_s{a.seed}.pt"
    data = load_pusht(a.data, load_images=cfg["obs_type"] == "image")
    meta = train(cfg, data, out, device=a.device, seed=a.seed, max_batches=a.max_batches)
    print(f"saved {out} ({meta['train_sec'] / 60:.1f} min)")

    if a.eval:
        import subprocess
        cmd = [sys.executable, str(Path(__file__).with_name("eval.py")), "--ckpt", out,
               "--name", f"{cfg['name']}_s{a.seed}", "--device", a.device]
        if a.episodes:
            cmd += ["--episodes", str(a.episodes)]
        subprocess.run(cmd, check=True)
