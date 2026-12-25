# Statistical comparison

Score = max coverage/0.95 per episode; success = coverage > 95%. Same held-out seeds (100000+) for every method.

| model | episodes | mean score [95% bootstrap CI] | CLD (score) | success [95% Wilson CI] | CLD (success) |
|---|---|---|---|---|---|
| random | 100 | 0.115 [0.087, 0.145] | h | 0.00 [0.00, 0.04] | f |
| bc_mlp | 100 | 0.430 [0.372, 0.489] | g | 0.00 [0.00, 0.04] | f |
| dp_state | 100 | 0.939 [0.898, 0.971] | b | 0.34 [0.25, 0.44] | bcd |
| dp_state_pose | 100 | 0.833 [0.769, 0.894] | bd | 0.39 [0.30, 0.49] | bc |
| dp_state_pose_synth | 100 | 0.934 [0.890, 0.969] | b | 0.37 [0.28, 0.47] | bc |
| dp_state_noisy | 100 | 0.890 [0.847, 0.926] | c | 0.15 [0.09, 0.23] | e |
| dp_state_noisy_pose | 100 | 0.813 [0.756, 0.867] | c | 0.20 [0.13, 0.29] | cde |
| dp_state_noisy_pose_synth | 100 | 0.890 [0.847, 0.929] | cd | 0.16 [0.10, 0.24] | de |
| dp_image | 50 | 0.733 [0.683, 0.783] | f | 0.06 [0.02, 0.16] | ef |
| fm_state | 100 | 0.909 [0.855, 0.956] | b | 0.44 [0.35, 0.54] | b |
| ppo | 100 | 0.886 [0.872, 0.897] | e | 0.01 [0.00, 0.05] | f |
| ppo_fixed | 100 | 1.000 [1.000, 1.000] | a | 1.00 [0.96, 1.00] | a |
| ppo_dr | 100 | 1.000 [1.000, 1.000] | a | 1.00 [0.96, 1.00] | a |

Methods sharing a letter are not significantly different (α = 0.05, Holm-corrected).

## Pairwise tests

| A | B | success A | success B | Barnard p | Barnard p (Holm) | score A | score B | Mann-Whitney p (Holm) |
|---|---|---|---|---|---|---|---|---|
| random | bc_mlp | 0.00 | 0.00 | 1.0000 | 1.0000 | 0.115 | 0.430 | <1e-4 |
| random | dp_state | 0.00 | 0.34 | <1e-4 | <1e-4 | 0.115 | 0.939 | <1e-4 |
| random | dp_state_pose | 0.00 | 0.39 | <1e-4 | <1e-4 | 0.115 | 0.833 | <1e-4 |
| random | dp_state_pose_synth | 0.00 | 0.37 | <1e-4 | <1e-4 | 0.115 | 0.934 | <1e-4 |
| random | dp_state_noisy | 0.00 | 0.15 | <1e-4 | 0.0017 | 0.115 | 0.890 | <1e-4 |
| random | dp_state_noisy_pose | 0.00 | 0.20 | <1e-4 | <1e-4 | 0.115 | 0.813 | <1e-4 |
| random | dp_state_noisy_pose_synth | 0.00 | 0.16 | <1e-4 | 0.0010 | 0.115 | 0.890 | <1e-4 |
| random | dp_image | 0.00 | 0.06 | 0.0137 | 0.2740 | 0.115 | 0.733 | <1e-4 |
| random | fm_state | 0.00 | 0.44 | <1e-4 | <1e-4 | 0.115 | 0.909 | <1e-4 |
| random | ppo | 0.00 | 0.01 | 0.5291 | 1.0000 | 0.115 | 0.886 | <1e-4 |
| random | ppo_fixed | 0.00 | 1.00 | <1e-4 | <1e-4 | 0.115 | 1.000 | <1e-4 |
| random | ppo_dr | 0.00 | 1.00 | <1e-4 | <1e-4 | 0.115 | 1.000 | <1e-4 |
| bc_mlp | dp_state | 0.00 | 0.34 | <1e-4 | <1e-4 | 0.430 | 0.939 | <1e-4 |
| bc_mlp | dp_state_pose | 0.00 | 0.39 | <1e-4 | <1e-4 | 0.430 | 0.833 | <1e-4 |
| bc_mlp | dp_state_pose_synth | 0.00 | 0.37 | <1e-4 | <1e-4 | 0.430 | 0.934 | <1e-4 |
| bc_mlp | dp_state_noisy | 0.00 | 0.15 | <1e-4 | 0.0017 | 0.430 | 0.890 | <1e-4 |
| bc_mlp | dp_state_noisy_pose | 0.00 | 0.20 | <1e-4 | <1e-4 | 0.430 | 0.813 | <1e-4 |
| bc_mlp | dp_state_noisy_pose_synth | 0.00 | 0.16 | <1e-4 | 0.0010 | 0.430 | 0.890 | <1e-4 |
| bc_mlp | dp_image | 0.00 | 0.06 | 0.0137 | 0.2740 | 0.430 | 0.733 | <1e-4 |
| bc_mlp | fm_state | 0.00 | 0.44 | <1e-4 | <1e-4 | 0.430 | 0.909 | <1e-4 |
| bc_mlp | ppo | 0.00 | 0.01 | 0.5291 | 1.0000 | 0.430 | 0.886 | <1e-4 |
| bc_mlp | ppo_fixed | 0.00 | 1.00 | <1e-4 | <1e-4 | 0.430 | 1.000 | <1e-4 |
| bc_mlp | ppo_dr | 0.00 | 1.00 | <1e-4 | <1e-4 | 0.430 | 1.000 | <1e-4 |
| dp_state | dp_state_pose | 0.34 | 0.39 | 0.5320 | 1.0000 | 0.939 | 0.833 | 1.0000 |
| dp_state | dp_state_pose_synth | 0.34 | 0.37 | 0.7524 | 1.0000 | 0.939 | 0.934 | 1.0000 |
| dp_state | dp_state_noisy | 0.34 | 0.15 | 0.0019 | 0.0448 | 0.939 | 0.890 | <1e-4 |
| dp_state | dp_state_noisy_pose | 0.34 | 0.20 | 0.0281 | 0.4781 | 0.939 | 0.813 | <1e-4 |
| dp_state | dp_state_noisy_pose_synth | 0.34 | 0.16 | 0.0036 | 0.0836 | 0.939 | 0.890 | 0.0002 |
| dp_state | dp_image | 0.34 | 0.06 | 0.0002 | 0.0051 | 0.939 | 0.733 | <1e-4 |
| dp_state | fm_state | 0.34 | 0.44 | 0.1554 | 1.0000 | 0.939 | 0.909 | 1.0000 |
| dp_state | ppo | 0.34 | 0.01 | <1e-4 | <1e-4 | 0.939 | 0.886 | <1e-4 |
| dp_state | ppo_fixed | 0.34 | 1.00 | <1e-4 | <1e-4 | 0.939 | 1.000 | <1e-4 |
| dp_state | ppo_dr | 0.34 | 1.00 | <1e-4 | <1e-4 | 0.939 | 1.000 | <1e-4 |
| dp_state_pose | dp_state_pose_synth | 0.39 | 0.37 | 0.8381 | 1.0000 | 0.833 | 0.934 | 1.0000 |
| dp_state_pose | dp_state_noisy | 0.39 | 0.15 | 0.0001 | 0.0045 | 0.833 | 0.890 | 0.0310 |
| dp_state_pose | dp_state_noisy_pose | 0.39 | 0.20 | 0.0036 | 0.0836 | 0.833 | 0.813 | 0.0155 |
| dp_state_pose | dp_state_noisy_pose_synth | 0.39 | 0.16 | 0.0003 | 0.0084 | 0.833 | 0.890 | 0.2123 |
| dp_state_pose | dp_image | 0.39 | 0.06 | <1e-4 | 0.0010 | 0.833 | 0.733 | <1e-4 |
| dp_state_pose | fm_state | 0.39 | 0.44 | 0.5321 | 1.0000 | 0.833 | 0.909 | 0.7458 |
| dp_state_pose | ppo | 0.39 | 0.01 | <1e-4 | <1e-4 | 0.833 | 0.886 | <1e-4 |
| dp_state_pose | ppo_fixed | 0.39 | 1.00 | <1e-4 | <1e-4 | 0.833 | 1.000 | <1e-4 |
| dp_state_pose | ppo_dr | 0.39 | 1.00 | <1e-4 | <1e-4 | 0.833 | 1.000 | <1e-4 |
| dp_state_pose_synth | dp_state_noisy | 0.37 | 0.15 | 0.0004 | 0.0104 | 0.934 | 0.890 | <1e-4 |
| dp_state_pose_synth | dp_state_noisy_pose | 0.37 | 0.20 | 0.0087 | 0.1832 | 0.934 | 0.813 | <1e-4 |
| dp_state_pose_synth | dp_state_noisy_pose_synth | 0.37 | 0.16 | 0.0008 | 0.0211 | 0.934 | 0.890 | 0.0001 |
| dp_state_pose_synth | dp_image | 0.37 | 0.06 | <1e-4 | 0.0017 | 0.934 | 0.733 | <1e-4 |
| dp_state_pose_synth | fm_state | 0.37 | 0.44 | 0.3741 | 1.0000 | 0.934 | 0.909 | 1.0000 |
| dp_state_pose_synth | ppo | 0.37 | 0.01 | <1e-4 | <1e-4 | 0.934 | 0.886 | <1e-4 |
| dp_state_pose_synth | ppo_fixed | 0.37 | 1.00 | <1e-4 | <1e-4 | 0.934 | 1.000 | <1e-4 |
| dp_state_pose_synth | ppo_dr | 0.37 | 1.00 | <1e-4 | <1e-4 | 0.934 | 1.000 | <1e-4 |
| dp_state_noisy | dp_state_noisy_pose | 0.15 | 0.20 | 0.5291 | 1.0000 | 0.890 | 0.813 | 1.0000 |
| dp_state_noisy | dp_state_noisy_pose_synth | 0.15 | 0.16 | 0.9076 | 1.0000 | 0.890 | 0.890 | 1.0000 |
| dp_state_noisy | dp_image | 0.15 | 0.06 | 0.1209 | 1.0000 | 0.890 | 0.733 | <1e-4 |
| dp_state_noisy | fm_state | 0.15 | 0.44 | <1e-4 | 0.0003 | 0.890 | 0.909 | <1e-4 |
| dp_state_noisy | ppo | 0.15 | 0.01 | 0.0003 | 0.0084 | 0.890 | 0.886 | <1e-4 |
| dp_state_noisy | ppo_fixed | 0.15 | 1.00 | <1e-4 | <1e-4 | 0.890 | 1.000 | <1e-4 |
| dp_state_noisy | ppo_dr | 0.15 | 1.00 | <1e-4 | <1e-4 | 0.890 | 1.000 | <1e-4 |
| dp_state_noisy_pose | dp_state_noisy_pose_synth | 0.20 | 0.16 | 0.5320 | 1.0000 | 0.813 | 0.890 | 0.7458 |
| dp_state_noisy_pose | dp_image | 0.20 | 0.06 | 0.0264 | 0.4761 | 0.813 | 0.733 | 0.0108 |
| dp_state_noisy_pose | fm_state | 0.20 | 0.44 | 0.0003 | 0.0084 | 0.813 | 0.909 | <1e-4 |
| dp_state_noisy_pose | ppo | 0.20 | 0.01 | <1e-4 | 0.0006 | 0.813 | 0.886 | 0.0121 |
| dp_state_noisy_pose | ppo_fixed | 0.20 | 1.00 | <1e-4 | <1e-4 | 0.813 | 1.000 | <1e-4 |
| dp_state_noisy_pose | ppo_dr | 0.20 | 1.00 | <1e-4 | <1e-4 | 0.813 | 1.000 | <1e-4 |
| dp_state_noisy_pose_synth | dp_image | 0.16 | 0.06 | 0.0975 | 1.0000 | 0.890 | 0.733 | <1e-4 |
| dp_state_noisy_pose_synth | fm_state | 0.16 | 0.44 | <1e-4 | 0.0006 | 0.890 | 0.909 | <1e-4 |
| dp_state_noisy_pose_synth | ppo | 0.16 | 0.01 | 0.0002 | 0.0051 | 0.890 | 0.886 | <1e-4 |
| dp_state_noisy_pose_synth | ppo_fixed | 0.16 | 1.00 | <1e-4 | <1e-4 | 0.890 | 1.000 | <1e-4 |
| dp_state_noisy_pose_synth | ppo_dr | 0.16 | 1.00 | <1e-4 | <1e-4 | 0.890 | 1.000 | <1e-4 |
| dp_image | fm_state | 0.06 | 0.44 | <1e-4 | 0.0001 | 0.733 | 0.909 | <1e-4 |
| dp_image | ppo | 0.06 | 0.01 | 0.0768 | 1.0000 | 0.733 | 0.886 | 0.0012 |
| dp_image | ppo_fixed | 0.06 | 1.00 | <1e-4 | <1e-4 | 0.733 | 1.000 | <1e-4 |
| dp_image | ppo_dr | 0.06 | 1.00 | <1e-4 | <1e-4 | 0.733 | 1.000 | <1e-4 |
| fm_state | ppo | 0.44 | 0.01 | <1e-4 | <1e-4 | 0.909 | 0.886 | <1e-4 |
| fm_state | ppo_fixed | 0.44 | 1.00 | <1e-4 | <1e-4 | 0.909 | 1.000 | <1e-4 |
| fm_state | ppo_dr | 0.44 | 1.00 | <1e-4 | <1e-4 | 0.909 | 1.000 | <1e-4 |
| ppo | ppo_fixed | 0.01 | 1.00 | <1e-4 | <1e-4 | 0.886 | 1.000 | <1e-4 |
| ppo | ppo_dr | 0.01 | 1.00 | <1e-4 | <1e-4 | 0.886 | 1.000 | <1e-4 |
| ppo_fixed | ppo_dr | 1.00 | 1.00 | 1.0000 | 1.0000 | 1.000 | 1.000 | 1.0000 |
