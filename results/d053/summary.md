# D-053 summary (final training block)

See `energy_table.md`, `energy_pareto.png`, `r1_shaping.md`, `p7_trap.md`.

Start = source model; final = pre-registered (last checkpoint with primary success; NaN if none); plain = last model (truncated runs: last checkpoint). 1 deterministic + 100 stochastic nominal episodes each; E/E_ZV and residual from the deterministic episode.

| arm | start | final_step | truncated | start_E_ratio_zv | final_E_ratio_zv | plain_E_ratio_zv | start_residual_deg | final_residual_deg | plain_residual_deg | final_primary | final_sto_rate | plain_primary |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 | P2-S4_sac_s1 | 0 | yes | 0.965 | 0.965 | 0.384 | 0.048 | 0.048 | nan | yes | 0.000 | no |
| E1 | P2-SN_sac_s1 | 450000 | no | 0.944 | 0.949 | 0.948 | 0.062 | 0.053 | 0.051 | yes | 1.000 | yes |
| E1 | P2-SN_sac_s9 | 450000 | no | 1.010 | 1.015 | 1.015 | 0.035 | 0.050 | 0.050 | yes | 1.000 | yes |
| E1 | T3_sac_sn_swingshaping_s3 | 450000 | no | 0.920 | 0.952 | 0.954 | 0.419 | 0.339 | 0.337 | yes | 1.000 | yes |
| E1 | T3_sac_sn_swingshaping_s5 | 450000 | no | 1.091 | 1.077 | 1.077 | 0.043 | 0.110 | 0.110 | yes | 1.000 | yes |
| E1 | T3_sac_sn_swingshaping_s8 | 450000 | no | 1.173 | 1.143 | 1.142 | 0.099 | 0.088 | 0.089 | yes | 1.000 | yes |
| E2 | P2-S4_sac_s1 | 0 | yes | 0.965 | 0.965 | 0.326 | 0.048 | 0.048 | nan | yes | 0.000 | no |
| E2 | P2-SN_sac_s1 | 450000 | no | 0.944 | 0.933 | 0.932 | 0.062 | 0.060 | 0.063 | yes | 1.000 | yes |
| E2 | P2-SN_sac_s9 | 450000 | no | 1.010 | 1.011 | 1.011 | 0.035 | 0.049 | 0.050 | yes | 1.000 | yes |
| E2 | T3_sac_sn_swingshaping_s3 | 450000 | no | 0.920 | 0.948 | 0.949 | 0.419 | 0.229 | 0.233 | yes | 1.000 | yes |
| E2 | T3_sac_sn_swingshaping_s5 | 450000 | no | 1.091 | 1.095 | 1.094 | 0.043 | 0.063 | 0.062 | yes | 1.000 | yes |
| E2 | T3_sac_sn_swingshaping_s8 | 450000 | no | 1.173 | 1.133 | 1.133 | 0.099 | 0.024 | 0.022 | yes | 1.000 | yes |

## Pre-registered decision rules (Q-E)

| arm | n | median_start | median_final | wilcoxon_p | moves_toward_front | best_E_with_success | approaches (<=0.85) | reaches (<=0.76) |
|---|---|---|---|---|---|---|---|---|
| E1 | 6 | 0.987 | 0.990 | 1.000 | no | 0.949 | no | no |
| E2 | 6 | 0.987 | 0.988 | 1.000 | no | 0.933 | no | no |

E1 vs E2 (final E/E_ZV per starting checkpoint, descriptive):

| start | E1 | E2 |
|---|---|---|
| P2-S4_sac_s1 | 0.965 | 0.965 |
| P2-SN_sac_s1 | 0.949 | 0.933 |
| P2-SN_sac_s9 | 1.015 | 1.011 |
| T3_sac_sn_swingshaping_s3 | 0.952 | 0.948 |
| T3_sac_sn_swingshaping_s5 | 1.077 | 1.095 |
| T3_sac_sn_swingshaping_s8 | 1.143 | 1.133 |

| arm | seed | status | stop | e_x | v_b | residual_deg | E_ratio_zv | primary | zv_comparable | failed | sto_rate | truncated |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R1 | 0 | done |  | -0.0021 | -0.0041 | 2.3142 | 0.9570 | no | no | no | 0.0000 | nan |
| R1 | 1 | done |  | -0.0005 | -0.0041 | 2.3141 | 0.9572 | no | no | no | 0.0000 | nan |
| R1 | 2 | done |  | 0.0008 | -0.0032 | 2.3225 | 0.9570 | no | no | no | 0.0000 | nan |
| R1 | 3 | done |  | 0.0029 | -0.0025 | 2.3302 | 0.9574 | no | no | no | 0.0000 | nan |
| R1 | 4 | stopped | parked | nan | nan | nan | nan | no | nan | nan | nan | no |
| R1 | 5 | done |  | -0.0031 | -0.0042 | 2.3121 | 0.9568 | no | no | no | 0.0000 | nan |
| R1 | 6 | done |  | -0.0019 | -0.0018 | 2.3336 | 0.9554 | no | no | no | 0.0000 | nan |
| R1 | 7 | done |  | 0.0039 | -0.0020 | 2.3345 | 0.9569 | no | no | no | 0.0000 | nan |
| R1 | 8 | done |  | -0.0034 | -0.0048 | 2.3069 | 0.9573 | no | no | no | 0.0000 | nan |
| R1 | 9 | done |  | -0.0029 | -0.0042 | 2.3123 | 0.9569 | no | no | no | 0.0000 | nan |
| P7L | 0 | done |  | -1.9152 | 0.0015 | 0.0783 | 0.4274 | no | no | no | 0.0000 | nan |
| P7L | 1 | done |  | -3.0420 | 0.0060 | 0.0413 | 0.1638 | no | no | no | 0.0000 | nan |
| P7L | 2 | done |  | -2.4753 | 0.0022 | 0.0997 | 0.2915 | no | no | no | 0.0000 | nan |
| P7L | 3 | done |  | -1.2224 | 0.0346 | 0.2082 | 0.5205 | no | no | no | 0.0000 | nan |
| P7L | 4 | done |  | -3.1567 | 0.0052 | 0.0394 | 0.1431 | no | no | no | 0.0000 | nan |
| P7L | 5 | done |  | -1.7809 | 0.0032 | 0.0582 | 0.4639 | no | no | no | 0.0000 | nan |
| P7L | 6 | done |  | -0.5493 | 0.0154 | 0.1321 | 0.7408 | no | no | no | 0.0000 | nan |
| P7L | 7 | done |  | -2.5405 | 0.0036 | 0.0506 | 0.3044 | no | no | no | 0.0000 | nan |
| P7L | 8 | done |  | -2.9473 | 0.0140 | 0.1147 | 0.1837 | no | no | no | 0.0000 | nan |
| P7L | 9 | done |  | -2.9063 | 0.0053 | 0.0248 | 0.2028 | no | no | no | 0.0000 | nan |
| Z2L | 0 | done |  | -0.9264 | -0.0019 | 0.0930 | 0.7530 | no | no | no | 0.0000 | nan |
| Z2L | 1 | done |  | -2.8309 | 0.0055 | 0.0433 | 0.2092 | no | no | no | 0.0000 | nan |
| Z2L | 2 | done |  | -1.9846 | 0.0023 | 0.1001 | 0.4228 | no | no | no | 0.0000 | nan |
| Z2L | 3 | done |  | 0.3126 | 0.1114 | 0.5181 | 0.9277 | no | no | no | 0.0200 | nan |
| Z2L | 4 | done |  | -3.1726 | 0.0073 | 0.0466 | 0.1433 | no | no | no | 0.0000 | nan |
| R2 | 0 | done |  | -0.0026 | -0.0043 | 2.3116 | 0.9570 | no | no | no | 0.0000 | nan |
| R2 | 1 | done |  | -0.0007 | -0.0039 | 2.3160 | 0.9570 | no | no | no | 0.0000 | nan |
| R2 | 2 | done |  | 0.0009 | -0.0033 | 2.3221 | 0.9572 | no | no | no | 0.0000 | nan |
| R2 | 3 | done |  | 0.0024 | -0.0023 | 2.3312 | 0.9567 | no | no | no | 0.0000 | nan |
| R2 | 4 | done |  | -0.0044 | -0.0025 | 2.3269 | 0.9548 | no | no | no | 0.0000 | nan |

## Pre-registered decision rules

| arm | success | wilson95 | control | fisher_p | mannwhitney_p | mean_final_e_x | control_mean_e_x | stochastic_rate |
|---|---|---|---|---|---|---|---|---|
| R1 | 0/10 | 0.00-0.28 | P6c 0/10 | 1.000 | 0.000 | -0.001 | -3.824 | 0.000 |
| P7L | 0/10 | 0.00-0.28 | P7 0/10 | 1.000 | 0.121 | -2.254 | -2.013 | 0.000 |
| Z2L | 0/5 | 0.00-0.43 | P2-Z2 6/10 | 0.044 | 0.099 | -1.720 | -0.211 | 0.004 |
| R2 | 0/5 | 0.00-0.43 | R1 0/10 | 1.000 | 0.953 | -0.001 | -0.001 | 0.000 |

- R1 'residual RL overcomes parking' (>= 5/10): **not met**.
- P7L 'trap is a credit-horizon effect' (>= 5/10): **not met**.
