# D-053 Step 0.1: P7 shaping invariance check

Deterministic episodes in the exact P7 chain (v10.1 + position + swing potentials, gamma 0.998); discounted sums. Telescoping requires shaping sum = -Phi(s_0).

| run | pos_err_m | residual_deg | base return | shaping_x (tel.) | shaping_swing (tel.) | total |
|---|---|---|---|---|---|---|
| 20261205-144208_P7_ppo_z2_swing_s0 | -2.042 | 0.113 | -3.515 | 2.197225 (2.197225) | 0.000000 (0.000000) | -1.318 |
| 20261202-190738_P2-Z2_ppo_s1 | 0.002 | 0.394 | 3.071 | 2.197225 (2.197225) | -0.000000 (0.000000) | 5.268 |

Telescoping holds: True. Stall scores lower than success: True. Verdict: no bug.