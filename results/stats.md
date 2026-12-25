# Statistical comparison

Score = max coverage/0.95 per episode; success = coverage > 95%. Same held-out seeds (100000+) for every method.

| model | episodes | mean score [95% bootstrap CI] | CLD (score) | success [95% Wilson CI] | CLD (success) |
|---|---|---|---|---|---|
| random | 100 | 0.115 [0.087, 0.145] | f | 0.00 [0.00, 0.04] | c |
| bc_mlp | 100 | 0.430 [0.372, 0.489] | e | 0.00 [0.00, 0.04] | c |
| dp_state | 100 | 0.939 [0.898, 0.971] | b | 0.34 [0.25, 0.44] | b |
| dp_state_pose | 100 | 0.833 [0.769, 0.894] | b | 0.39 [0.30, 0.49] | b |
| dp_image | 50 | 0.733 [0.683, 0.783] | d | 0.06 [0.02, 0.16] | c |
| fm_state | 100 | 0.909 [0.855, 0.956] | b | 0.44 [0.35, 0.54] | b |
| ppo | 100 | 0.886 [0.872, 0.897] | c | 0.01 [0.00, 0.05] | c |
| ppo_fixed | 100 | 1.000 [1.000, 1.000] | a | 1.00 [0.96, 1.00] | a |
| ppo_dr | 100 | 1.000 [1.000, 1.000] | a | 1.00 [0.96, 1.00] | a |

Methods sharing a letter are not significantly different (α = 0.05, Holm-corrected).

## Pairwise tests

| A | B | success A | success B | Barnard p | Barnard p (Holm) | score A | score B | Mann-Whitney p (Holm) |
|---|---|---|---|---|---|---|---|---|
| random | bc_mlp | 0.00 | 0.00 | 1.0000 | 1.0000 | 0.115 | 0.430 | <1e-4 |
| random | dp_state | 0.00 | 0.34 | <1e-4 | <1e-4 | 0.115 | 0.939 | <1e-4 |
| random | dp_state_pose | 0.00 | 0.39 | <1e-4 | <1e-4 | 0.115 | 0.833 | <1e-4 |
| random | dp_image | 0.00 | 0.06 | 0.0137 | 0.1370 | 0.115 | 0.733 | <1e-4 |
| random | fm_state | 0.00 | 0.44 | <1e-4 | <1e-4 | 0.115 | 0.909 | <1e-4 |
| random | ppo | 0.00 | 0.01 | 0.5291 | 1.0000 | 0.115 | 0.886 | <1e-4 |
| random | ppo_fixed | 0.00 | 1.00 | <1e-4 | <1e-4 | 0.115 | 1.000 | <1e-4 |
| random | ppo_dr | 0.00 | 1.00 | <1e-4 | <1e-4 | 0.115 | 1.000 | <1e-4 |
| bc_mlp | dp_state | 0.00 | 0.34 | <1e-4 | <1e-4 | 0.430 | 0.939 | <1e-4 |
| bc_mlp | dp_state_pose | 0.00 | 0.39 | <1e-4 | <1e-4 | 0.430 | 0.833 | <1e-4 |
| bc_mlp | dp_image | 0.00 | 0.06 | 0.0137 | 0.1370 | 0.430 | 0.733 | <1e-4 |
| bc_mlp | fm_state | 0.00 | 0.44 | <1e-4 | <1e-4 | 0.430 | 0.909 | <1e-4 |
| bc_mlp | ppo | 0.00 | 0.01 | 0.5291 | 1.0000 | 0.430 | 0.886 | <1e-4 |
| bc_mlp | ppo_fixed | 0.00 | 1.00 | <1e-4 | <1e-4 | 0.430 | 1.000 | <1e-4 |
| bc_mlp | ppo_dr | 0.00 | 1.00 | <1e-4 | <1e-4 | 0.430 | 1.000 | <1e-4 |
| dp_state | dp_state_pose | 0.34 | 0.39 | 0.5320 | 1.0000 | 0.939 | 0.833 | 0.7395 |
| dp_state | dp_image | 0.34 | 0.06 | 0.0002 | 0.0019 | 0.939 | 0.733 | <1e-4 |
| dp_state | fm_state | 0.34 | 0.44 | 0.1554 | 1.0000 | 0.939 | 0.909 | 0.7395 |
| dp_state | ppo | 0.34 | 0.01 | <1e-4 | <1e-4 | 0.939 | 0.886 | <1e-4 |
| dp_state | ppo_fixed | 0.34 | 1.00 | <1e-4 | <1e-4 | 0.939 | 1.000 | <1e-4 |
| dp_state | ppo_dr | 0.34 | 1.00 | <1e-4 | <1e-4 | 0.939 | 1.000 | <1e-4 |
| dp_state_pose | dp_image | 0.39 | 0.06 | <1e-4 | 0.0003 | 0.833 | 0.733 | <1e-4 |
| dp_state_pose | fm_state | 0.39 | 0.44 | 0.5321 | 1.0000 | 0.833 | 0.909 | 0.2983 |
| dp_state_pose | ppo | 0.39 | 0.01 | <1e-4 | <1e-4 | 0.833 | 0.886 | <1e-4 |
| dp_state_pose | ppo_fixed | 0.39 | 1.00 | <1e-4 | <1e-4 | 0.833 | 1.000 | <1e-4 |
| dp_state_pose | ppo_dr | 0.39 | 1.00 | <1e-4 | <1e-4 | 0.833 | 1.000 | <1e-4 |
| dp_image | fm_state | 0.06 | 0.44 | <1e-4 | <1e-4 | 0.733 | 0.909 | <1e-4 |
| dp_image | ppo | 0.06 | 0.01 | 0.0768 | 0.6146 | 0.733 | 0.886 | 0.0004 |
| dp_image | ppo_fixed | 0.06 | 1.00 | <1e-4 | <1e-4 | 0.733 | 1.000 | <1e-4 |
| dp_image | ppo_dr | 0.06 | 1.00 | <1e-4 | <1e-4 | 0.733 | 1.000 | <1e-4 |
| fm_state | ppo | 0.44 | 0.01 | <1e-4 | <1e-4 | 0.909 | 0.886 | <1e-4 |
| fm_state | ppo_fixed | 0.44 | 1.00 | <1e-4 | <1e-4 | 0.909 | 1.000 | <1e-4 |
| fm_state | ppo_dr | 0.44 | 1.00 | <1e-4 | <1e-4 | 0.909 | 1.000 | <1e-4 |
| ppo | ppo_fixed | 0.01 | 1.00 | <1e-4 | <1e-4 | 0.886 | 1.000 | <1e-4 |
| ppo | ppo_dr | 0.01 | 1.00 | <1e-4 | <1e-4 | 0.886 | 1.000 | <1e-4 |
| ppo_fixed | ppo_dr | 1.00 | 1.00 | 1.0000 | 1.0000 | 1.000 | 1.000 | 0.7395 |
