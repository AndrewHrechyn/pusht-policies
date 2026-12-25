import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pusht_policies.pose import PoseNet, pose_errors, split_episodes, targets  # noqa: E402


def test_targets_roundtrip():
    s = np.array([[100, 200, 300, 400, 0.1], [0, 0, 50, 460, 6.2]], np.float32)
    t = targets(s)
    x, y = (t[:, 0] + 1) * 256, (t[:, 1] + 1) * 256
    ang = np.arctan2(t[:, 2], t[:, 3]) % (2 * np.pi)
    est = np.stack([x, y, ang], 1)
    e = pose_errors(est, s)
    assert e["pos_px"].max() < 1e-3 and e["ang_deg"].max() < 1e-3


def test_angle_error_wraps():
    s = np.array([[0, 0, 0, 0, 0.01]], np.float32)
    e = pose_errors(np.array([[0, 0, 2 * np.pi - 0.01]]), s)
    assert abs(e["ang_deg"][0] - np.degrees(0.02)) < 1e-3


def test_posenet_shapes():
    m = PoseNet().eval()
    p = m.pose(torch.randint(0, 255, (3, 3, 96, 96), dtype=torch.uint8))
    assert p.shape == (3, 3) and (p[:, 2] >= 0).all() and (p[:, 2] < 2 * np.pi).all()


def test_split_holds_out_whole_episodes():
    ends = np.array([10, 25, 40, 60, 75, 90, 100, 120, 130, 150])
    tr, va = split_episodes(ends, 0.2)
    assert len(set(tr) & set(va)) == 0 and len(tr) + len(va) == 150


def test_obs_noise_only_changes_block_pose():
    from pusht_policies.data import Horizons, PushTData, WindowDS
    rng = np.random.default_rng(0)
    n = 40
    st = np.c_[rng.uniform(0, 512, (n, 4)), rng.uniform(0, 2 * np.pi, n)].astype(np.float32)
    d = PushTData(st, rng.uniform(0, 512, (n, 2)).astype(np.float32), np.zeros((0, 3, 96, 96), np.uint8), np.array([n]))
    noise = {"pos_px": 5.0, "ang_deg": 2.0, "outlier_p": 0.0}
    clean, noisy = WindowDS(d, d.norms(), "state", Horizons()), WindowDS(d, d.norms(), "state", Horizons(), noise)
    a, b = clean[5], noisy[5]
    assert torch.equal(a["action"], b["action"])
    assert torch.allclose(a["obs"][:, :2], b["obs"][:, :2]) and not torch.allclose(a["obs"][:, 2:], b["obs"][:, 2:])
