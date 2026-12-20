import numpy as np
import torch

from pusht_policies.pose import PoseNet, pose_errors, split_episodes, targets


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
