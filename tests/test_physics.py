"""Physics perturbations: the nominal parameters change nothing, perturbations keep the start pose."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pusht_policies import physics as P  # noqa: E402
from pusht_policies.env_utils import make_env  # noqa: E402


def rollout(params, seed=100000, n=40):
    env = make_env(96)
    env.seed(seed)
    s = env.reset()
    if params is not None:
        P.apply(env, params)
    rng = np.random.default_rng(0)
    out = []
    for _ in range(n):
        s, *_ = env.step(s[2:4] + rng.uniform(-20, 20, 2))   # push into the T
        out.append(s)
    return np.array(out)


def test_nominal_is_identity():
    assert np.allclose(rollout(None), rollout(P.NOMINAL))


def test_perturbation_keeps_start_pose_and_changes_dynamics():
    env = make_env(96)
    env.seed(100001)
    s0 = env.reset()
    p = dict(P.NOMINAL, cog_dx=15, cog_dy=-10, inertia=2.0, friction=1.0, glide=0.8)
    P.apply(env, p)
    assert np.allclose(env._get_observation(), s0)
    s1, *_ = env.step(s0[:2])            # pusher holds still: the T must not jump
    assert np.allclose(s1[2:], s0[2:])
    assert not np.allclose(rollout(None, 100001), rollout(p, 100001))


def test_episode_params_deterministic_and_in_range():
    a, b = P.episode_params("random", 123), P.episode_params("random", 123)
    assert a == b and a != P.episode_params("random", 124)
    for k, (lo, hi) in P.TRAIN_RANGES.items():
        assert lo <= a[k] <= hi
    assert P.episode_params("nominal", 5) == P.NOMINAL
