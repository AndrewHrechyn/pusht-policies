"""Train the ResNet-18 block-pose estimator (modular vision, see src/pusht_policies/pose.py).

  python scripts/train_pose.py
  python scripts/train_pose.py --synthetic 100000 --out checkpoints/pose_synth.pt --errors-key val_synth
  python scripts/eval.py --ckpt checkpoints/dp_state.pt --pose checkpoints/pose.pt --name dp_state_pose

Writes checkpoints/pose.pt and the validation errors to results/pose_errors.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pusht_policies.data import DEFAULT_ZARR, load_pusht  # noqa: E402
from pusht_policies.pose import train_pose  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=DEFAULT_ZARR)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--out", default="checkpoints/pose.pt")
    p.add_argument("--errors", default="results/pose_errors.json")
    p.add_argument("--errors-key", default="val", help="key for the validation errors in --errors")
    p.add_argument("--synthetic", type=int, default=0,
                   help="add this many simulator renders of random states to the training set")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    extra = None
    if a.synthetic:
        from pusht_policies.pose import render_random_states
        cache = Path("data") / f"pose_synth_{a.synthetic}.npz"  # data/ is git-ignored
        if cache.exists():
            z = np.load(cache)
            extra = (z["img"], z["state"])
        else:
            print(f"rendering {a.synthetic} random states ...", flush=True)
            extra = render_random_states(a.synthetic, seed=12345)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, img=extra[0], state=extra[1])
    meta = train_pose(load_pusht(a.data), a.out, a.epochs, device=a.device, extra=extra)
    pos, ang = np.array(meta["val_pos_px"]), np.array(meta["val_ang_deg"])
    print(f"val ({meta['val_frames']} frames of held-out episodes): position median {np.median(pos):.2f} px, "
          f"p90 {np.quantile(pos, 0.9):.2f} px; angle median {np.median(ang):.2f} deg, p90 {np.quantile(ang, 0.9):.2f} deg")
    path = Path(a.errors)
    allerr = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    allerr[a.errors_key] = {"pos_px": meta["val_pos_px"], "ang_deg": meta["val_ang_deg"]}
    path.write_text(json.dumps(allerr), encoding="utf-8")
