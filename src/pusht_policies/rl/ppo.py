"""PPO for Push-T (state-based), trained from scratch without demonstrations.

Run:  python scripts/train_ppo.py --config configs/ppo.yaml
Outputs: checkpoints/ppo_fixed.pt, results/ppo_fixed_log.csv
(results/ppo_log.csv is the run with the original reward, see the README)

Lives in a module (not a notebook) because multiprocessing with `spawn` (Windows, macOS)
can only import worker code from an importable module.

Setup:
  * observation: current and previous state (same OBS_H=2 as the IL policies) -> features
    with relative positions agent->block, block->goal and sin/cos of angles, plus deltas;
  * action: offset of the agent target from the agent position, up to MAX_DELTA px
    (expert data: 95% of offsets < 55 px), then clipped to [0, 512];
  * reward: (env reward - 1) + potential-based shaping (block->goal distance, angle error,
    agent->block distance) + success bonus. Env reward is coverage / 0.95 in [0, 1] at every
    step and success ends the episode, so without the -1 hovering just below the threshold
    (~0.93 / (1 - gamma) = 93) would pay more than finishing (1 + 20). Potential-based shaping
    keeps the optimal policy unchanged (Ng et al., 1999);
  * episode: up to 300 steps (as in evaluation), success = coverage > 95% (env done);
  * domain randomization (`dr=True`, configs/ppo_dr.yaml): every episode draws new physics
    from physics.TRAIN_RANGES (friction, glide, centre of gravity, inertia, PD gains).
"""
import os, time, multiprocessing as mp
import numpy as np

GOAL = np.array([256.0, 256.0, np.pi / 4])
MAX_DELTA = 60.0
MAX_STEPS = 300
OBS_DIM = 2 * 10
ACT_DIM = 2


def angdiff(a, b):
    return (a - b + np.pi) % (2 * np.pi) - np.pi


def state_feat(s):
    ax, ay, bx, by, th = s
    e = angdiff(th, GOAL[2])
    return np.array([ax / 256 - 1, ay / 256 - 1, bx / 256 - 1, by / 256 - 1,
                     np.sin(th), np.cos(th),
                     (bx - ax) / 256, (by - ay) / 256,
                     np.sin(e), np.cos(e)], np.float32)


def features(prev_s, s):
    """Features from two consecutive states (current + scaled difference, i.e. velocities)."""
    f, fp = state_feat(s), state_feat(prev_s)
    return np.concatenate([f, (f - fp) * 10]).astype(np.float32)


def to_env_action(a, s):
    """a in [-1, 1]^2 -> absolute agent target for PushTEnv."""
    return np.clip(s[:2] + np.clip(a, -1, 1) * MAX_DELTA, 0, 512)


def potential(s):
    d_bg = np.linalg.norm(s[2:4] - GOAL[:2])
    ang = abs(angdiff(s[4], GOAL[2]))
    d_ab = np.linalg.norm(s[:2] - s[2:4])
    return -(d_bg / 100) - (ang / (np.pi / 4)) * 0.5 - max(d_ab - 40, 0) / 200


class PushTTask:
    """PushTEnv wrapper: features, relative actions, reward shaping, step limit."""

    def __init__(self, gamma=0.99, seed_lo=0, seed_hi=99999, dr=False):
        from ..env_utils import make_env
        self.env, self.gamma, self.dr = make_env(96), gamma, dr
        self.rng = np.random.default_rng()
        self.seed_lo, self.seed_hi = seed_lo, seed_hi   # eval seeds 100000+ never overlap

    def reset(self):
        self.env.seed(int(self.rng.integers(self.seed_lo, self.seed_hi)))
        self.s = self.env.reset()
        if self.dr:
            from .. import physics
            physics.apply(self.env, physics.sample(self.rng, physics.TRAIN_RANGES))
        self.prev, self.t, self.best = self.s.copy(), 0, 0.0
        return features(self.prev, self.s)

    def step(self, a):
        s0 = self.s
        _, r_env, done, _ = self.env.step(to_env_action(a, s0))
        s1 = self.env._get_observation()
        self.prev, self.s, self.t = s0, s1, self.t + 1
        self.best = max(self.best, float(r_env))
        r = (r_env - 1.0) + 10.0 * (self.gamma * potential(s1) * (not done) - potential(s0)) + 20.0 * done
        trunc = (not done) and self.t >= MAX_STEPS
        info = {"score": self.best, "success": bool(done),
                "d_bg": float(np.linalg.norm(s1[2:4] - GOAL[:2])), "ang": float(abs(angdiff(s1[4], GOAL[2])))}
        return features(s0, s1), float(r), bool(done), bool(trunc), info


def _worker(remote, n, gamma, dr=False):
    tasks = [PushTTask(gamma, dr=dr) for _ in range(n)]
    obs = [t.reset() for t in tasks]
    remote.send(np.stack(obs))
    while True:
        cmd, data = remote.recv()
        if cmd == "close":
            break
        out = []
        for t, a in zip(tasks, data):
            o, r, d, tr, info = t.step(a)
            final = o
            if d or tr:
                o = t.reset()
            out.append((o, r, d, tr, final, info if (d or tr) else None))
        remote.send(out)


class VecEnv:
    """Minimal vectorised env: n_proc processes with envs_per_proc envs each."""

    def __init__(self, n_proc, envs_per_proc, gamma, dr=False):
        ctx = mp.get_context("spawn")
        self.remotes, self.procs = [], []
        for _ in range(n_proc):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, envs_per_proc, gamma, dr), daemon=True)
            p.start(); self.remotes.append(a); self.procs.append(p)
        self.n = n_proc * envs_per_proc
        self.k = envs_per_proc

    def reset(self):
        return np.concatenate([r.recv() for r in self.remotes])

    def step(self, actions):
        for i, r in enumerate(self.remotes):
            r.send(("step", actions[i * self.k:(i + 1) * self.k]))
        res = sum((r.recv() for r in self.remotes), [])
        o, rew, d, tr, final, info = zip(*res)
        return (np.stack(o), np.array(rew, np.float32), np.array(d), np.array(tr),
                np.stack(final), info)

    def close(self):
        for r in self.remotes:
            r.send(("close", None))
        for p in self.procs:
            p.join(timeout=5)


def build_model():
    import torch, torch.nn as nn

    class RunningNorm(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.register_buffer("mean", torch.zeros(d)); self.register_buffer("var", torch.ones(d))
            self.register_buffer("count", torch.tensor(1e-4))
        def update(self, x):
            bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
            d, tot = bm - self.mean, self.count + bc
            self.mean += d * bc / tot
            self.var = (self.var * self.count + bv * bc + d ** 2 * self.count * bc / tot) / tot
            self.count = tot
        def forward(self, x):
            return ((x - self.mean) / (self.var + 1e-8).sqrt()).clamp(-10, 10)

    def mlp(o):
        m = nn.Sequential(nn.Linear(OBS_DIM, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, o))
        for l in m:
            if isinstance(l, nn.Linear):
                nn.init.orthogonal_(l.weight, np.sqrt(2)); nn.init.zeros_(l.bias)
        nn.init.orthogonal_(m[-1].weight, 0.01 if o == ACT_DIM else 1.0)
        return m

    class ActorCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm, self.pi, self.v = RunningNorm(OBS_DIM), mlp(ACT_DIM), mlp(1)
            self.log_std = nn.Parameter(torch.full((ACT_DIM,), -0.5))
        def dist(self, x):
            return torch.distributions.Normal(self.pi(self.norm(x)), self.log_std.exp())
        def value(self, x):
            return self.v(self.norm(x)).squeeze(-1)
        @torch.no_grad()
        def act(self, x, deterministic=True):
            d = self.dist(x)
            return d.mean if deterministic else d.sample()

    return ActorCritic()


def load_policy(path, device="cpu"):
    import torch
    m = build_model()
    m.load_state_dict(torch.load(path, map_location=device))
    return m.to(device).eval()


def train(steps, n_proc, envs_per_proc, rollout, out_ckpt, out_log, device, ent_coef=0.01, gamma=0.99,
          ent_coef_final=0.0, dr=False):
    import torch, torch.nn as nn
    lam, clip, epochs, n_mb = 0.95, 0.2, 10, 8
    lr0, vf_coef = 3e-4, 0.5
    torch.manual_seed(0)
    if device == "cpu":
        torch.set_num_threads(4)          # leave the other cores to env workers
    env = VecEnv(n_proc, envs_per_proc, gamma, dr)
    N = env.n
    model = build_model().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr0, eps=1e-5)
    n_updates = steps // (N * rollout)
    ret_rms_var, ret_run = 1.0, np.zeros(N)       # reward scaling by running std of returns
    ret_m, ret_c = 0.0, 1e-4

    obs = env.reset()
    os.makedirs(os.path.dirname(out_log), exist_ok=True)
    os.makedirs(os.path.dirname(out_ckpt), exist_ok=True)
    log = open(out_log, "w")
    log.write("update,timesteps,score,success,episodes,policy_loss,value_loss,entropy,approx_kl,fps,final_d_bg,final_ang\n")
    ep_scores, ep_succ, ep_dbg, ep_ang = [], [], [], []
    t0, total = time.time(), 0
    print(f"PPO: {N} envs, {n_updates} updates x {N * rollout} steps on {device}"
          f"{', domain randomization' if dr else ''}", flush=True)
    for u in range(n_updates):
        for g in opt.param_groups:
            g["lr"] = lr0 * (1 - u / n_updates)
        ent_c = ent_coef + (ent_coef_final - ent_coef) * u / n_updates   # anneal exploration
        B_obs = np.zeros((rollout, N, OBS_DIM), np.float32)
        B_act = np.zeros((rollout, N, ACT_DIM), np.float32)
        B_logp, B_rew, B_val, B_done = (np.zeros((rollout, N), np.float32) for _ in range(4))
        ep_scores, ep_succ, ep_dbg, ep_ang = [], [], [], []
        for t in range(rollout):
            ot = torch.from_numpy(obs).to(device)
            model.norm.update(ot)
            with torch.no_grad():
                d = model.dist(ot); a = d.sample()
                B_logp[t] = d.log_prob(a).sum(-1).cpu().numpy()
                B_val[t] = model.value(ot).cpu().numpy()
            a = a.cpu().numpy()
            B_obs[t], B_act[t] = obs, a
            obs, r, done, trunc, final, info = env.step(a)
            # time-limit truncation: bootstrap with V(final) instead of treating it as terminal
            if trunc.any():
                with torch.no_grad():
                    vf = model.value(torch.from_numpy(final[trunc]).to(device)).cpu().numpy()
                r = r.copy(); r[trunc] += gamma * vf * np.sqrt(ret_rms_var)
            ret_run = ret_run * gamma + r
            bm, bv = ret_run.mean(), ret_run.var()
            tot = ret_c + N; dd = bm - ret_m
            ret_m += dd * N / tot
            ret_rms_var = (ret_rms_var * ret_c + bv * N + dd ** 2 * ret_c * N / tot) / tot
            ret_c = tot
            B_rew[t] = r / np.sqrt(ret_rms_var + 1e-8)
            end = done | trunc
            B_done[t] = end
            ret_run[end] = 0
            for i in info:
                if i is not None:
                    ep_scores.append(i["score"]); ep_succ.append(i["success"])
                    ep_dbg.append(i["d_bg"]); ep_ang.append(i["ang"])
        total += N * rollout
        with torch.no_grad():
            last_v = model.value(torch.from_numpy(obs).to(device)).cpu().numpy()
        adv = np.zeros_like(B_rew); g = 0
        for t in reversed(range(rollout)):
            nv = last_v if t == rollout - 1 else B_val[t + 1]
            nonterm = 1.0 - B_done[t]
            delta = B_rew[t] + gamma * nv * nonterm - B_val[t]
            g = delta + gamma * lam * nonterm * g
            adv[t] = g
        ret = adv + B_val
        T = lambda x: torch.from_numpy(x.reshape(rollout * N, *x.shape[2:])).to(device)
        o_, a_, lp_, adv_, ret_ = T(B_obs), T(B_act), T(B_logp), T(adv), T(ret)
        M = rollout * N; mb = M // n_mb
        pls, vls, ents, kls = [], [], [], []
        for _ in range(epochs):
            perm = torch.randperm(M, device=device)
            for k in range(n_mb):
                idx = perm[k * mb:(k + 1) * mb]
                d = model.dist(o_[idx]); lp = d.log_prob(a_[idx]).sum(-1)
                ratio = (lp - lp_[idx]).exp()
                A = adv_[idx]; A = (A - A.mean()) / (A.std() + 1e-8)
                pl = -torch.min(ratio * A, ratio.clamp(1 - clip, 1 + clip) * A).mean()
                vl = 0.5 * (model.value(o_[idx]) - ret_[idx]).pow(2).mean()
                ent = d.entropy().sum(-1).mean()
                loss = pl + vf_coef * vl - ent_c * ent
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5); opt.step()
                with torch.no_grad():
                    kls.append(((ratio - 1) - (lp - lp_[idx])).mean().item())
                pls.append(pl.item()); vls.append(vl.item()); ents.append(ent.item())
        fps = total / (time.time() - t0)
        sc = float(np.mean(ep_scores)) if ep_scores else float("nan")
        su = float(np.mean(ep_succ)) if ep_succ else float("nan")
        log.write(f"{u + 1},{total},{sc:.4f},{su:.4f},{len(ep_scores)},{np.mean(pls):.5f},{np.mean(vls):.5f},"
                  f"{np.mean(ents):.4f},{np.mean(kls):.5f},{fps:.0f},"
                  f"{np.mean(ep_dbg) if ep_dbg else float('nan'):.2f},{np.mean(ep_ang) if ep_ang else float('nan'):.4f}\n"); log.flush()
        if (u + 1) % 20 == 0 or u == 0:
            print(f"update {u + 1}/{n_updates} steps {total / 1e6:.1f}M score {sc:.3f} success {su:.2f} "
                  f"fps {fps:.0f} {(time.time() - t0) / 60:.1f} min", flush=True)
            torch.save(model.state_dict(), out_ckpt)
    torch.save(model.state_dict(), out_ckpt)
    log.close(); env.close()
    print(f"done: {total} steps, {(time.time() - t0) / 60:.1f} min", flush=True)


def make_act_fn(model, device="cpu"):
    """Evaluation act_fn: one deterministic action (policy mean) per env step, closed loop."""
    import torch

    def f(hist):
        x = torch.from_numpy(features(hist[-2], hist[-1]))[None].to(device)
        return to_env_action(model.act(x)[0].cpu().numpy(), hist[-1])[None]

    return f
