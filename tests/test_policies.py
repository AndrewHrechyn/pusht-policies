"""Fast CPU tests: shapes, losses, sampling and a tiny overfit check for every policy."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pusht_policies.policies import make_policy  # noqa: E402

OBS_H, PRED_H, B = 2, 16, 4
SMALL = {"unet_dims": [32, 64, 128]}


def cfg(policy, obs_type, **model):
    return {"name": "t", "policy": policy, "obs_type": obs_type,
            "horizons": {"obs": OBS_H, "pred": PRED_H, "act": 8}, "model": model}


def batch(obs_type):
    b = {"action": torch.rand(B, PRED_H, 2) * 2 - 1}
    if obs_type == "state":
        b["obs"] = torch.rand(B, OBS_H, 5) * 2 - 1
    else:
        b["image"] = torch.randint(0, 255, (B, OBS_H, 3, 96, 96), dtype=torch.uint8)
        b["agent_pos"] = torch.rand(B, OBS_H, 2) * 2 - 1
    return b


CASES = [("bc_mlp", "state", {}),
         ("diffusion", "state", {**SMALL, "infer_steps": 4}),
         ("diffusion", "image", {**SMALL, "infer_steps": 2}),
         ("flow_matching", "state", {**SMALL, "infer_steps": 4}),
         ("flow_matching", "image", {**SMALL, "infer_steps": 2})]


@pytest.mark.parametrize("policy,obs_type,model", CASES)
def test_loss_and_predict(policy, obs_type, model):
    torch.manual_seed(0)
    pol = make_policy(cfg(policy, obs_type, **model))
    b = batch(obs_type)
    loss = pol.loss(b)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    pol.eval()
    a = pol.predict(b)
    assert a.shape == (B, PRED_H, 2)
    assert torch.isfinite(a).all()
    if policy != "bc_mlp":  # generative samplers clip to the normalised action range
        assert a.abs().max() <= 1.0 + 1e-5


@pytest.mark.parametrize("policy", ["diffusion", "flow_matching"])
def test_generative_policy_overfits_fixed_chunk(policy):
    """A generative policy must reproduce one fixed action chunk after a short fit."""
    torch.manual_seed(0)
    pol = make_policy(cfg(policy, "state", **SMALL, infer_steps=8))
    b = batch("state")
    b = {k: v[:1].repeat(32, *[1] * (v.ndim - 1)) for k, v in b.items()}
    opt = torch.optim.Adam(pol.parameters(), 1e-3)
    for _ in range(600):
        opt.zero_grad()
        pol.loss(b).backward()
        opt.step()
    pol.eval()
    err = (pol.predict(b) - b["action"]).abs().mean().item()
    assert err < 0.1, err


def test_legacy_state_dict_keys_match():
    """Module names must stay identical to the original notebook so old checkpoints load."""
    pol = make_policy(cfg("diffusion", "state"))
    keys = set(pol.state_dict())
    assert "ac" in keys and any(k.startswith("unet.down.0.0.c1") for k in keys)
    mlp = make_policy(cfg("bc_mlp", "state"))
    assert "net.0.weight" in mlp.state_dict()
