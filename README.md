# Push-T: Behaviour Cloning vs Diffusion Policy vs PPO

Imitation learning and reinforcement learning on the **Push-T** manipulation benchmark, implemented from scratch in PyTorch:
an MLP behaviour-cloning baseline, **Diffusion Policy** (state- and image-based), a **Flow Matching** policy, and **PPO** trained without any demonstrations. Every method is evaluated with the same protocol and compared with proper statistics (Barnard exact test, Mann–Whitney U, Holm correction, compact letter display).

<p align="center"><img src="assets/rollouts.gif" alt="BC-MLP, Diffusion Policy, Flow Matching, PPO with the original reward and PPO with the fixed reward on the same held-out seed"></p>
<p align="center"><sub>Same held-out start state (seed 100000). Green T = goal pose, red cross = commanded agent target.</sub></p>

## Results

100 held-out episodes per method (seeds 100000–100099, never seen in training), 300 env steps max.
**Score** = max coverage / 0.95 over the episode (clipped to 1); **success** = coverage > 95%.

| Method | Obs | Params | Train time | Mean score [95% CI] | Success [95% CI] |
|---|---|---|---|---|---|
| Random | – | – | – | 0.115 [0.087, 0.145] | 0% [0, 4] |
| BC-MLP (explicit) | state | 0.8 M | 1.5 min | 0.430 [0.372, 0.489] | 0% [0, 4] |
| Diffusion Policy | state | 63 M | 11 min | 0.939 [0.898, 0.971] | 34% [26, 44] |
| Diffusion Policy | image | 89 M | 32 min | 0.733 [0.683, 0.783] | 6% [2, 16] ¹ |
| Pose estimator + Diffusion Policy (modular) ³ | image | 11 M + 63 M | 7 min + DP-state | 0.833 [0.769, 0.894] | 39% [30, 49] |
| Pose estimator v2 (+100 k synthetic frames) + Diffusion Policy ³ | image | 11 M + 63 M | 20 min + DP-state | 0.934 [0.890, 0.969] | 37% [28, 47] |
| Flow Matching | state | 63 M | 13 min | 0.909 [0.855, 0.956] | 44% [35, 54] |
| PPO, original reward (RL, no expert data) | state | 0.14 M | 45 min, 30 M steps | 0.886 [0.872, 0.897] | 1% [0, 5] |
| **PPO, fixed reward** (RL, no expert data) ² | state | 0.14 M | 43 min, 30 M steps | **1.000** [1.000, 1.000] | **100%** [96, 100] |
| **PPO, fixed reward + domain randomization** ⁴ | state | 0.14 M | 76 min, 30 M steps | **1.000** [1.000, 1.000] | **100%** [96, 100] |

<sub>Score CI: bootstrap; success CI: Wilson. ¹ 50 episodes. ² Same network, budget and evaluation as the original PPO; only the reward (and an entropy-bonus schedule) changed, see [Why the original PPO failed](#why-the-original-ppo-failed).
³ A ResNet-18 trained to read the block pose from the image feeds the unchanged DP-state policy, see [Images: end-to-end vs pose estimator](#images-end-to-end-vs-pose-estimator).
⁴ Trained with new physics every episode; evaluated here in the nominal env. Under changed physics it keeps 95% vs 31% for the fixed-reward PPO, see [Robustness to changed physics](#robustness-to-changed-physics-domain-randomization). Train time includes sharing the CPU with evaluation jobs.
One training seed per method, on a laptop RTX 5070 (IL methods) and a 24-thread CPU (PPO's 176 simulators are CPU-bound).
Full pairwise tests: [`results/stats.md`](results/stats.md).</sub>

<p align="center">
  <img src="assets/violin.png" width="49%">
  <img src="assets/success.png" width="49%">
</p>

Letters are a compact letter display: methods sharing a letter are **not** significantly different (α = 0.05, Holm-corrected).
On score, DP-state, Flow Matching and both modular pose-estimator pipelines are not distinguishable from each other.
On success, PPO with the fixed reward (with or without domain randomization) separates from everything (100/100 vs 44/100 for Flow Matching, Barnard p < 1e-4);
DP-state, Flow Matching and both modular pipelines form the second group (34, 44, 39 and 37 of 100, no significant difference);
the DP variants trained on noisy poses (15–20 of 100) sit between that group and the bottom one (random, BC-MLP, the original PPO,
end-to-end image DP). Exact letters and every pairwise p-value: [`results/stats.md`](results/stats.md).

## Findings

1. **Multimodality breaks explicit BC.** Experts go around the T on either side; an MSE regressor averages the modes and
   pushes the block into nowhere (score 0.43, 0 successes). Same data, same horizons, but a generative action head
   (Diffusion Policy) gets 0.94: the gap is the action distribution, not the network size or the data.
2. **Most failures are near misses.** 59% of DP-state episodes reach coverage ≥ 85.5% (score ≥ 0.9) without crossing 95%
   before the 300-step limit; the score distribution is a spike near 1.0. Success rate is a much harsher (and more
   honest) metric than mean score here.
3. **Images cost a lot at this budget.** Image-based DP (ResNet-18 from scratch, GroupNorm, random crops) trails the state
   version by 0.2 score after 60 epochs; its score distribution is bimodal (it either solves the task or stalls around 0.7).
   Planned ablations: ImageNet-pretrained encoder, longer training (see Roadmap).
4. **Supervising the vision part fixes most of that gap.** A ResNet-18 trained separately to read the block pose off the
   same 96×96 images (median error 2.5 px and 1.1° while the policy runs) lets the unchanged DP-state policy reach 39%
   success, vs 6% end-to-end (Barnard p < 1e-3) and 34% with the true state (not significant). Its failures come from the
   error tail: estimates are off by more than 10 px in 31% of closed-loop frames vs 20% of held-out dataset frames.
5. **Flow Matching is on par with Diffusion Policy, with fewer sampling steps.** Same encoder, U-Net and training budget,
   only the objective and the sampler differ: 44% vs 34% success and 0.909 vs 0.939 score, neither difference significant
   (one training seed each). Flow Matching needs 10 network evaluations per action chunk instead of 16.
6. **The original PPO got close but did not finish, because its reward paid it not to.** It learned to bring the block near the goal very
   consistently (score 0.886; at the end of training the block stops ≈5 px and ≈3° from the goal) but almost never crossed
   95% coverage (1% success). An earlier version of this README blamed the shaping terms; the real cause is the per-step
   environment reward, see below.
7. **With the reward fixed, PPO solves every held-out episode.** 100/100 successes, in a median of 31 environment steps
   (DP-state's successful episodes take a median of 178). It reaches 98% training success after about 5 M steps.
   The price is data: 30 M simulator steps, about 1,200× the 25.6 k frames of the demonstration dataset,
   and it is evaluated in the same simulator it was trained in. Under changed physics it drops to 31% success; training with
   domain randomization brings that back to 95%, see [Robustness to changed physics](#robustness-to-changed-physics-domain-randomization).

<p align="center"><img src="assets/ppo_curves.png" width="95%"></p>
<p align="center"><sub>Original reward: training curves of the run reported in the first PPO row.</sub></p>

## Why the original PPO failed

The original reward was

```python
r = r_env + 10 * shaping + 20 * done
```

where `r_env` = coverage / 0.95 is paid **at every step** and `done` (coverage > 95%) **ends the episode**.
PPO maximises the discounted sum of rewards, so near the goal it compares two options (γ = 0.99):

| Option | Original reward | Fixed reward: `(r_env − 1) + 10 * shaping + 20 * done` |
|---|---|---|
| hover at score ≈ 0.93 (coverage ≈ 88%), never finish | 0.93 / (1 − γ) ≈ **93** | (0.93 − 1) / (1 − γ) ≈ **−7** |
| cross 95% and end the episode | 1 + 20 = **21** | 0 + 20 = **20** |

With the original reward, hovering just below the threshold was worth about four times more than solving the task.
The 300-step limit does not help: on truncation the return is bootstrapped with V(final), so to the agent the stream of
per-step rewards looks endless. The potential-based shaping is not the culprit: it telescopes to the same total for both options
and cannot change the optimal policy (Ng et al., 1999).

The logs of the original run show the symptoms: training success plateaus at 4–5% from 12 M steps on, it is higher with
exploration noise than in the deterministic evaluation (1%), i.e. successes were accidents, and the policy's action noise
grows back to ≈27 px, because precision was never rewarded.

The fix subtracts 1 from the per-step reward, so every step before success costs something and finishing is the best option.
The entropy bonus is also annealed linearly from 0.01 to 0. Both changes were made in the same run, so this experiment does not
separate their effects; the return calculation above points to the reward as the main one.

<p align="center"><img src="assets/ppo_comparison.png" width="100%"></p>
<p align="center"><sub>Left: discounted return of the two options (computed, not measured). Right: training curves of both runs, same budget and seed.</sub></p>

The original reward is kept in the history (commit `51bfd43`); its training log is `results/ppo_log.csv`,
the fixed run's is `results/ppo_fixed_log.csv`.

## Images: end-to-end vs pose estimator

End-to-end image DP learns its ResNet-18 features only through the diffusion loss, so it has to discover by itself that the
block pose is what matters. The modular alternative uses the fact that the dataset stores the true state of every frame:

1. a ResNet-18 (same architecture as the image encoder, GroupNorm, trained from scratch on the same 96×96 frames) regresses
   the block pose (x, y, sin θ, cos θ) with MSE, 60 epochs, 7 minutes; 10% of the episodes are held out;
2. at test time its estimate, plus the agent position from proprioception, replaces the true state in the input of the
   **unchanged** DP-state policy. Nothing is fine-tuned.

<p align="center"><img src="assets/vision_comparison.png" width="100%"></p>
<p align="center"><sub>Left: same 100 held-out episodes (image DP: 50). Right: cumulative distribution of the pose error on held-out dataset frames and while the policy runs (one frame per re-planning step).</sub></p>

The typical estimate is accurate (median 2.2 px and 1.1° on held-out frames, about half a pixel of the 96×96 image), and the
median does not degrade in closed loop (2.5 px). The tail does: once the policy drives the block into situations that are rare
in the demonstrations, large errors become more frequent, and the 14 episodes with score below 0.5 (vs 4 with the true state)
are likely where the policy acted on a wrong pose. Two possible remedies, tried in the follow-up below: train the estimator on simulator renders
of random states instead of only the demonstration frames, and train DP-state on noisy poses so that it tolerates errors.

Caveat: the labels are free here because the simulator knows the state; on a real robot they would need motion capture or
manual annotation, which is the main reason end-to-end training is popular.

### Follow-up: more data for the estimator, noise for the policy

Both remedies above, tried with the same 100 held-out episodes:

- **Estimator v2: + 100 k synthetic frames.** The simulator renders random states (block anywhere, any angle; the agent next
  to the block half of the time, where v1 failed), labelled with the state the simulator reports; 2.5 minutes of rendering on
  one CPU core. Trained on demonstrations + synthetic frames for 30 epochs, validated on the same held-out demonstration episodes.
- **DP-state trained on noisy poses** (`configs/dp_state_noisy.yaml`): the block pose in every observation frame gets Gaussian
  noise (σ = 3 px, 1.5°; in 20% of frames σ = 25 px, 20° to imitate the error tail), actions stay clean.

| Pose source | DP-state: success | DP-state: score | Noisy-pose DP: success | Noisy-pose DP: score | Closed-loop error > 10 px |
|---|---|---|---|---|---|
| true pose | 34/100 | 0.939 | 15/100 | 0.890 | – |
| estimator v1 (demonstrations only) | 39/100 | 0.833 | 20/100 | 0.813 | 31% of frames |
| **estimator v2 (+ 100 k synthetic)** | **37/100** | **0.934** | 16/100 | 0.890 | **0%** of frames |

<p align="center"><img src="assets/pose_experiments.png" width="100%"></p>
<p align="center"><sub>Left: success and score of the six combinations. Right: cumulative pose-error distributions (log scale) of both estimators, on held-out frames (dashed) and while the policy runs (solid).</sub></p>

1. **Synthetic data removes the error tail.** v2's 90th-percentile error drops from 22 px / 17° to 2.9 px / 1.3° on held-out
   frames and from 63 px / 65° to 2.9 px / 1.4° in closed loop, so it is as accurate where the policy goes as on the demonstrations.
   With v2 the image pipeline matches the true state on both metrics (37 vs 34 successes, score 0.934 vs 0.939; failures with
   score < 0.5: 5 vs 4, v1 had 14).
2. **Noise augmentation hurts.** Trained on noisy poses, DP-state loses precision: 15/100 successes with the true pose vs 34/100
   (Barnard p = 0.002, 0.04 after Holm correction), and it does not make v1's errors harmless either (14 failures with score < 0.5, as without noise).
   At this noise level the policy learns to be vague rather than robust; fixing the estimator is the better lever.

## Robustness to changed physics (domain randomization)

Every policy above is trained and evaluated in one fixed simulator. To see how much each one depends on that exact physics,
`scripts/eval_physics.py` re-runs the held-out episodes with the simulator changed (`src/pusht_policies/physics.py`).
The parameters, and what they mean in this env:

| Parameter | Nominal | What it changes |
|---|---|---|
| `glide` | 0 | fraction of its velocity the T keeps per 0.1 s once the pusher lets go (pymunk `space.damping` = glide¹⁰). Nominal: it stops instantly (quasi-static pushing) |
| `friction` | 0 | pusher-T contact friction. The env sets `body.friction = 1`, but pymunk reads friction only from shapes, so it is actually 0 |
| `k_p`, `k_v` | 100, 20 | gains of the PD controller that drives the pusher towards the commanded point (stiffness, damping) |
| `inertia` | 1 | scale of the T's moment of inertia (its mass does not matter against a kinematic pusher) |
| `cog_dx`, `cog_dy` | 0 | shift of the T's centre of gravity, px |

**PPO + domain randomization** (`configs/ppo_dr.yaml`) is the same PPO, reward and budget as the fixed-reward run, but every
training episode draws new physics uniformly from a box (glide 0–0.8, friction 0–1, k_p 60–140, k_v 12–28, inertia 0.5–2×,
CoG ±10 px). Tests: **randomized** = 100 episodes drawn from that same box, **wider box** = 100 episodes from a box that is
partly outside it (glide ≤ 0.9, friction ≤ 1.5, k_p 40–160, k_v 8–32, inertia 0.33–3×, CoG ±15 px), plus a one-factor sweep
with 50 episodes per point. Physics depends only on the episode seed, so all policies meet the same worlds.

<p align="center"><img src="assets/physics_robustness.png" width="100%"></p>

| Success | Nominal | Randomized | Wider box |
|---|---|---|---|
| **PPO + domain randomization** | **100%** | **95%** | **71%** |
| PPO, fixed reward | 100% | 31% | 18% |
| Flow Matching (state) | 44% | 43% | 29% |
| Diffusion Policy (state) | 34% | 36% | 29% |
| BC-MLP | 0% | 1% | 0% |

1. **The fixed-reward PPO overfits its simulator.** 100% → 31% on randomized physics. It ignores inertia and centre of gravity
   but breaks on how the T slides (glide 0.6: 4%) and on the pusher's controller (k_v = 8: 2%, k_p = 40: 20%).
   Its 100/100 holds for the exact physics it was trained in, not for pushing in general.
2. **Domain randomization fixes this at no cost in the nominal world.** Same budget and network: 100/100 nominal,
   95% randomized (vs 31%, Barnard p < 1e-4), 71% on the wider box (vs 18%, p < 1e-4); glide 0.6: 100% (vs 4%).
3. **It does not extrapolate.** Outside the training box PPO-DR degrades like everything else: glide 0.9 0%, k_p 40 54%,
   and inertia 3× 44%, where the fixed-reward policy, never trained on varied inertia, still gets 100%.
4. **The imitation policies are less precise but barely notice the change.** DP and Flow Matching keep their nominal
   success on randomized physics (36% and 43%) and lose mainly at the extremes (glide 0.9, k_p 40, inertia 3×, a strongly
   damped pusher with k_v ≥ 26). Their receding-horizon
   re-planning every 8 steps corrects for a world that responds differently, though their demonstrations come from
   one physics only. A stiffer pusher (k_p 130–160) even helps them: 54–64% success vs 34–44% nominal.

Caveat: one training seed per policy, and the parameters are the simulator's, not a real robot's: a sim-to-real gap also
includes perception, latency and contact effects that pymunk does not model.

## Methods

BC-MLP, Diffusion Policy and Flow Matching are **imitation learning** (IL): they are trained to copy the 206 recorded expert
demonstrations. PPO is **reinforcement learning** (RL): it never sees those demonstrations and learns only from the reward,
by trial and error in the simulator.

All IL policies observe the last **2** frames, predict a chunk of **16** actions and execute **8** before re-planning
(receding horizon). Actions are absolute agent targets in [0, 512]², min-max normalised to [-1, 1].

### Architectures

<p align="center"><img src="assets/arch_bc_mlp.svg" width="95%" alt="BC-MLP architecture"></p>
<p align="center"><img src="assets/arch_unet_policies.svg" width="100%" alt="Diffusion Policy and Flow Matching architecture: shared observation encoder and conditional 1-D U-Net, different objective and sampler"></p>
<p align="center"><img src="assets/arch_ppo.svg" width="95%" alt="PPO actor-critic architecture and reward"></p>
<p align="center"><img src="assets/arch_pose_modular.svg" width="100%" alt="Modular vision pipeline: pose estimator feeding the state policy"></p>
<p align="center"><sub>Generated from the code's sizes by <code>scripts/make_arch_diagrams.py</code>.</sub></p>

### Details

| | |
|---|---|
| **BC-MLP** | 4 × 512 MLP (LayerNorm, Mish, dropout 0.1), MSE on the whole action chunk |
| **Diffusion Policy** | 1-D conditional U-Net (256-512-1024) with FiLM conditioning, cosine noise schedule (T = 100), ε-prediction, deterministic DDIM sampling with 16 steps and x₀ clipping |
| **Image encoder** | ResNet-18 with BatchNorm → GroupNorm, random 84×84 crops (centre crop at test), features concatenated with agent position |
| **Flow Matching** | same encoder and U-Net; linear interpolation path, velocity regression, Euler integration with 10 steps |
| **Training** | AdamW, 500-step warm-up + cosine decay, grad clip 1.0, EMA of weights (the EMA model is evaluated), fp16 autocast for images |
| **PPO** | actor-critic MLP 2 × 256 (tanh), GAE(λ = 0.95), γ = 0.99, clip 0.2, 176 parallel envs; relative actions (≤ 60 px, from the 95th percentile of expert steps); (env reward − 1) + potential-based shaping (Ng et al., 1999) + success bonus; entropy bonus annealed 0.01 → 0; time-limit bootstrapping |
| **Domain randomization** | PPO only: physics drawn per episode, uniform box (log-uniform for inertia), the policy is not told the parameters and must infer them from the state history it sees (current + previous state) |
| **Pose estimator** | ResNet-18 (BatchNorm → GroupNorm, from scratch) on the full 96×96 frame → x, y, sin θ, cos θ of the block; MSE, AdamW, one-cycle LR, fp16, 60 epochs, batch 128 |
| **Statistics** | Barnard exact test (success), Mann–Whitney U (score), Holm correction, CLD (Piepho, 2004), bootstrap and Wilson CIs |

## Dataset

The expert demonstrations come from the Diffusion Policy release:
**https://diffusion-policy.cs.columbia.edu/data/training/** (file `pusht.zip`, ~31 MB;
206 episodes, 25,650 frames with 96×96 images, 5-D states and 2-D actions).

The dataset is not stored in this repository. To get it, either

- run `python scripts/download_data.py`, which downloads and extracts it automatically, or
- download `pusht.zip` from the link above by hand and extract it into `data/`.

Either way you should end up with:

```
data/
└── pusht/
    └── pusht_cchi_v7_replay.zarr/
```

Any other location works too: pass `--data path/to/pusht_cchi_v7_replay.zarr` to `scripts/train.py` / `scripts/eval.py`.

## Quick start

```bash
git clone --recurse-submodules https://github.com/AndrewHrechyn/pusht-policies && cd pusht-policies
pip install -e ".[dev]"
python scripts/download_data.py                       # Push-T dataset -> data/ (see Dataset)

python scripts/train.py --config configs/dp_state.yaml --seed 0 --eval
python scripts/train_ppo.py --config configs/ppo.yaml # lower n_proc in the config on small machines
python scripts/eval.py --ppo checkpoints/ppo_fixed.pt --name ppo_fixed
python scripts/train_ppo.py --config configs/ppo_dr.yaml --ckpt checkpoints/ppo_dr.pt --log results/ppo_dr_log.csv
python scripts/eval_physics.py --ppo checkpoints/ppo_dr.pt --name ppo_dr   # robustness to changed physics
python scripts/eval.py --random --name random
python scripts/train_pose.py                          # pose estimator for the modular image pipeline
python scripts/train_pose.py --synthetic 100000 --epochs 30 --out checkpoints/pose_synth.pt --errors-key val_synth
python scripts/train.py --config configs/dp_state_noisy.yaml --out checkpoints/dp_state_noisy.pt
python scripts/eval.py --ckpt checkpoints/dp_state.pt --pose checkpoints/pose.pt --name dp_state_pose
python scripts/make_report.py                         # tables, tests, plots, GIF
pytest                                                # ~1 min on CPU
```

Pretrained checkpoints for every trained method in the results table are on the Hugging Face Hub:
**[huggingface.co/Hre4ka/pusht-policies](https://huggingface.co/Hre4ka/pusht-policies)** (~1.2 GB in total).

```bash
pip install -U huggingface_hub
hf download Hre4ka/pusht-policies --local-dir checkpoints
python scripts/eval.py --ppo checkpoints/ppo_fixed.pt --name ppo_fixed
python scripts/eval.py --ckpt checkpoints/dp_state.pt   # notebook checkpoints load as-is (needs the dataset)
```

Files: `bc_mlp.pt`, `dp_state.pt`, `dp_image.pt`, `fm_state.pt`, `pose.pt` (pose estimator, used with `dp_state.pt`), `pose_synth.pt` (estimator v2), `dp_state_noisy.pt` (DP-state trained on noisy poses), `ppo_original.pt` (original reward), `ppo_fixed.pt` (fixed reward), `ppo_dr.pt` (fixed reward + domain randomization).
Keep the IL file names: their config is read from `configs/<file name>.yaml`.

## Repository layout

```
configs/            one YAML per experiment (horizons, model, training, evaluation)
src/pusht_policies/
  data.py           zarr loading, normalisation, windowed dataset
  encoders.py       state / ResNet-18 image encoders
  nets.py           conditional 1-D U-Net
  policies/         bc_mlp.py, diffusion.py, flow_matching.py (+ registry)
  rl/ppo.py         PPO with a multiprocessing vector env
  training.py       shared IL training loop (EMA, AMP, cosine LR)
  evaluate.py       closed-loop evaluation protocol, videos
  pose.py           pose estimator for the modular image pipeline
  physics.py        physics perturbations for domain randomization and robustness tests
  stats.py          CIs, Barnard / Mann–Whitney, Holm, CLD, plots
scripts/            download_data, train, train_ppo, train_pose, eval, eval_physics, make_report, make_arch_diagrams
notebooks/          dataset exploration, results analysis (read-only)
results/            per-episode results.json, summary, pairwise tests, PPO training logs (original, fixed, domain rand.), pose errors,
                    physics/ (per-episode results under changed physics, one file per policy)
assets/             figures and GIFs used in this README
tests/              shapes, sampling, overfit checks, statistics, physics perturbations
third_party/        Push-T environment (git submodule)
```

## Roadmap

- [x] Flow Matching vs Diffusion Policy on state (`configs/fm_state.yaml`)
- [ ] Flow Matching on images (`configs/fm_image.yaml`)
- [ ] Inference-steps ablation: `scripts/eval.py --ckpt ... --infer-steps {1,2,4,8,16}`
- [x] Pose estimator trained on simulator renders of random states
- [x] DP-state trained on noisy poses: hurts at the tried noise level
- [ ] DP-state trained on the estimator's own (cross-validated) predictions; temporal filtering of the estimates
- [ ] Image DP with an ImageNet-pretrained encoder (`configs/dp_image_pretrained.yaml`) and a longer schedule
- [ ] 3 training seeds per method; image DP re-evaluated on 100 episodes
- [x] Robustness to changed physics; PPO with domain randomization
- [ ] PPO ablation: reward fix and entropy schedule separately
- [ ] Domain randomization for the IL policies (demonstrations or DAgger-style data under varied physics); a recurrent / history-conditioned PPO that can identify the physics online
- [ ] PPO fine-tuning of a BC / DP initialisation

## Acknowledgements

- Push-T environment and dataset: C. Chi et al., *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*, RSS 2023; environment wrapper from [push_t_lab](https://github.com/YaroslavHladun/push_t_lab).
- Y. Lipman et al., *Flow Matching for Generative Modeling*, ICLR 2023.
- J. Schulman et al., *Proximal Policy Optimization Algorithms*, 2017.
- A. Ng, D. Harada, S. Russell, *Policy invariance under reward transformations*, ICML 1999.
- H.-P. Piepho, *An algorithm for a letter-based representation of all-pairwise comparisons*, 2004.

Built as a lab project for an ML-for-robotics course, then extended.
