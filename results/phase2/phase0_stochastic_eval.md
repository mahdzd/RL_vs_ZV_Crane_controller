# Phase 2 / 2.1: stochastic vs deterministic evaluation

1 deterministic + 20 stochastic episodes (seeds 1000-1019), nominal env, final models. PPO stochastic actions are sampled here from the policy's Gaussian and clipped to [-1, 1] (as SB3 does); `frac_raw_outside` = share of steps whose raw sample was outside [-1, 1]. Primary success = D-034 (E <= 1.2 E_ZV).

| checkpoint | det_e_x | det_v_b | det_theta_res | det_E_ratio | det_primary | sto_e_x_signed | sto_v_b | sto_theta_res | sto_E_ratio | sto_primary_rate | sto_frac_raw_outside | sto_mean_clipped_a | sto_mean_mu |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v9 Y3 PPO s0 | 0.363 | 0.071 | 0.434 | 0.930 | no | -0.014 +- 0.106 | 0.061 +- 0.054 | 0.242 +- 0.131 | 1.753 +- 0.104 | 0.000 | 0.000 | 0.211 | 0.210 |
| v9 Y3 PPO s1 | 0.359 | 0.032 | 0.069 | 0.968 | no | -0.031 +- 0.090 | 0.080 +- 0.066 | 0.315 +- 0.195 | 2.105 +- 0.141 | 0.000 | 0.000 | 0.210 | 0.209 |
| v6 PPO s1 | 0.005 | 0.005 | 0.077 | 1.191 | yes | -0.006 +- 0.014 | 0.014 +- 0.011 | 0.059 +- 0.025 | 1.344 +- 0.027 | 0.000 | 0.000 | 0.211 | 0.211 |
| v6 PPO s2 | -2.249 | 0.011 | 0.165 | 0.300 | no | -2.359 +- 0.030 | 0.023 +- 0.019 | 0.140 +- 0.060 | 0.516 +- 0.025 | 0.000 | 0.000 | 0.092 | 0.092 |
| v6 SAC s3 | -0.008 | 0.008 | 0.357 | 1.097 | yes | -0.001 +- 0.004 | 0.011 +- 0.004 | 0.365 +- 0.014 | 1.237 +- 0.018 | 0.050 | nan | nan | nan |

**H-noise confirmed** for Y3 s1: stochastic mean e_x -0.031 m, deterministic +0.359 m (rule: |stoch| <= 0.05 m and |det| > 0.2 m).