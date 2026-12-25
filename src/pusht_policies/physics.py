"""Physics perturbations of PushTEnv for domain randomization and robustness tests.

What the nominal env actually simulates (pymunk, no gravity):
  * friction   - contact friction of the pusher and the T. Nominal 0: the env sets `body.friction = 1`,
                 but pymunk only reads friction from shapes, whose default is 0.
  * glide      - fraction of its velocity the T keeps over one 0.1 s control step once it is no longer
                 pushed (pymunk `space.damping` = glide**10, the fraction kept per second). Nominal 0:
                 the T stops the instant contact ends (quasi-static). Even glide 0.6 (damping 0.006)
                 makes it slide on noticeably, so this parameter is sampled in glide units.
  * cog_dx/dy  - shift of the T's centre of gravity in its own frame, px (changes how it rotates).
  * inertia    - scale of the T's moment of inertia (mass is irrelevant against a kinematic pusher).
  * k_p, k_v   - gains of the PD controller that moves the pusher towards the commanded point.

Parameters must be re-applied after every `env.reset()`, which rebuilds the pymunk space.
"""
from __future__ import annotations

import numpy as np

NOMINAL = {"friction": 0.0, "glide": 0.0, "cog_dx": 0.0, "cog_dy": 0.0, "inertia": 1.0,
           "k_p": 100.0, "k_v": 20.0}

# Training distribution for PPO-DR (uniform per episode).
TRAIN_RANGES = {"friction": (0.0, 1.0), "glide": (0.0, 0.8), "cog_dx": (-10.0, 10.0),
                "cog_dy": (-10.0, 10.0), "inertia": (0.5, 2.0), "k_p": (60.0, 140.0), "k_v": (12.0, 28.0)}

# Test distribution: the same box (in-distribution) or a wider one (out-of-distribution).
TEST_SETS = {
    "nominal": None,
    "random": TRAIN_RANGES,
    "wide": {"friction": (0.0, 1.5), "glide": (0.0, 0.9), "cog_dx": (-15.0, 15.0),
             "cog_dy": (-15.0, 15.0), "inertia": (0.33, 3.0), "k_p": (40.0, 160.0), "k_v": (8.0, 32.0)},
}

# One-factor-at-a-time sweep: every other parameter stays nominal.
SWEEP = {
    "friction": [0.0, 0.25, 0.5, 1.0, 1.5],
    "glide": [0.0, 0.2, 0.4, 0.6, 0.8, 0.9],
    "cog_dx": [-15.0, -7.5, 0.0, 7.5, 15.0],
    "inertia": [0.33, 0.5, 1.0, 2.0, 3.0],
    "k_p": [40.0, 70.0, 100.0, 130.0, 160.0],
    "k_v": [8.0, 14.0, 20.0, 26.0, 32.0],
}


def sample(rng: np.random.Generator, ranges: dict | None) -> dict:
    p = dict(NOMINAL)
    for k, (lo, hi) in (ranges or {}).items():
        if k == "inertia":  # log-uniform: 0.5x and 2x are equally far from 1x
            p[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        else:
            p[k] = float(rng.uniform(lo, hi))
    return p


def apply(env, p: dict) -> None:
    """Apply parameters to a freshly reset env (the T's pose is kept)."""
    for s in list(env.block.shapes) + list(env.agent.shapes):
        s.friction = p["friction"]
    env.space.damping = p["glide"] ** 10
    b = env.block  # rebuilt by reset, so its centre of gravity and moment are nominal here
    pos, ang, cog0 = b.position, b.angle, b.center_of_gravity
    b.center_of_gravity = (cog0[0] + p["cog_dx"], cog0[1] + p["cog_dy"])
    # pymunk would otherwise move the T by the shift at the next step: pin its origin again
    b.position, b.angle = pos, ang
    env.space.reindex_shapes_for_body(b)
    b.moment = b.moment * p["inertia"]
    env.k_p, env.k_v = p["k_p"], p["k_v"]


def episode_params(test_set: str, seed: int) -> dict:
    """Deterministic parameters for an evaluation episode (same for every policy)."""
    return sample(np.random.default_rng(10_000_000 + seed), TEST_SETS[test_set])
