# D-055 overnight follow-ups: results

## Decision rules

| arm | success | wilson95 | control | fisher_p | median_E | median_residual | stochastic_rate |
|---|---|---|---|---|---|---|---|
| A1 | 0/5 | 0.00-0.43 | T6 (time-only actor and critic) | 1.000 | 0.385 | 0.234 | 0.000 |
| A2 | 0/10 | 0.00-0.28 | P6c (time-only actor and critic) | 1.000 | 0.001 | 0.012 | 0.000 |
| ROC | 6/10 | 0.31-0.83 | OC open loop (succeeds at nominal) | nan | 0.768 | 0.231 | 0.544 |

References over L 0.7-1.3 x (worst residual): OC open loop 1.82 deg, OC+LQR 1.68 deg, ZV 1.60 deg, best SAC agents 0.30-0.43 deg.

## A1

| seed | status | stop | e_x | residual_deg | E_ratio_zv | primary | sto_rate |
|---|---|---|---|---|---|---|---|
| 0 | done |  | -2.632 | 0.234 | 0.189 | no | 0.000 |
| 1 | done |  | -1.450 | 0.573 | 0.537 | no | 0.000 |
| 2 | done |  | -2.324 | 0.037 | 0.236 | no | 0.000 |
| 3 | done |  | -1.579 | 0.418 | 0.385 | no | 0.000 |
| 4 | done |  | -0.786 | 0.097 | 0.657 | no | 0.000 |

## A2

| seed | status | stop | e_x | residual_deg | E_ratio_zv | primary | sto_rate |
|---|---|---|---|---|---|---|---|
| 0 | done |  | -4.006 | 0.009 | 0.001 | no | 0.000 |
| 1 | done |  | -3.992 | 0.012 | 0.000 | no | 0.000 |
| 2 | done |  | -3.994 | 0.022 | 0.001 | no | 0.000 |
| 3 | done |  | -3.965 | 0.045 | 0.005 | no | 0.000 |
| 4 | done |  | -3.996 | 0.013 | 0.000 | no | 0.000 |
| 5 | done |  | -4.012 | 0.022 | 0.002 | no | 0.000 |
| 6 | done |  | -4.007 | 0.006 | 0.000 | no | 0.000 |
| 7 | done |  | -4.004 | 0.012 | 0.000 | no | 0.000 |
| 8 | done |  | -3.935 | 0.228 | 0.014 | no | 0.000 |
| 9 | done |  | -3.997 | 0.003 | 0.000 | no | 0.000 |

## ROC

| seed | status | stop | e_x | residual_deg | E_ratio_zv | primary | sto_rate | worst_residual | res_L0.7 | res_L1.3 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | done |  | -0.018 | 0.134 | 0.795 | yes | 0.780 | 0.477 | 0.127 | 0.477 |
| 1 | done |  | -0.110 | 0.309 | 0.774 | no | 0.000 | 0.768 | 0.646 | 0.768 |
| 2 | done |  | 0.016 | 0.223 | 0.752 | yes | 0.750 | 0.832 | 0.832 | 0.374 |
| 3 | done |  | 0.007 | 0.085 | 0.788 | yes | 0.710 | 0.471 | 0.471 | 0.394 |
| 4 | done |  | 0.022 | 0.257 | 0.758 | no | 0.680 | 0.817 | 0.817 | 0.154 |
| 5 | done |  | -0.620 | 0.239 | 0.630 | no | 0.000 | 0.612 | 0.357 | 0.612 |
| 6 | done |  | -0.007 | 0.112 | 0.763 | yes | 0.770 | 0.713 | 0.713 | 0.179 |
| 7 | done |  | -0.007 | 0.349 | 0.890 | yes | 0.670 | 0.815 | 0.163 | 0.815 |
| 8 | done |  | 0.001 | 0.213 | 0.752 | yes | 0.700 | 0.920 | 0.920 | 0.493 |
| 9 | done |  | -0.023 | 0.254 | 0.794 | no | 0.380 | 0.897 | 0.897 | 0.657 |

## E3 (energy fine-tunes with automatic entropy)

Start = source model; final = pre-registered (last checkpoint with primary success; NaN if none); plain = last model (truncated runs: last checkpoint). 1 deterministic + 100 stochastic nominal episodes each; E/E_ZV and residual from the deterministic episode.

| arm | start | final_step | truncated | start_E_ratio_zv | final_E_ratio_zv | plain_E_ratio_zv | start_residual_deg | final_residual_deg | plain_residual_deg | final_primary | final_sto_rate | plain_primary |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E3 | P2-SN_sac_s1 | 425000 | no | 0.944 | 0.945 | 2.211 | 0.062 | 0.116 | 5.063 | yes | 0.990 | no |
| E3 | P2-SN_sac_s9 | 375000 | no | 1.010 | 0.987 | 2.107 | 0.035 | 0.160 | 0.397 | yes | 1.000 | no |
| E3 | T3_sac_sn_swingshaping_s3 | 200000 | no | 0.920 | 0.931 | 0.947 | 0.419 | 0.146 | 0.196 | yes | 1.000 | no |
| E3 | T3_sac_sn_swingshaping_s5 | 425000 | no | 1.091 | 1.056 | 7.672 | 0.043 | 0.075 | 20.716 | yes | 1.000 | no |
| E3 | T3_sac_sn_swingshaping_s8 | 450000 | no | 1.173 | 1.108 | 1.110 | 0.099 | 0.042 | 0.045 | yes | 0.000 | yes |

## Pre-registered decision rules (Q-E)

| arm | n | median_start | median_final | wilcoxon_p | moves_toward_front | best_E_with_success | approaches (<=0.85) | reaches (<=0.76) |
|---|---|---|---|---|---|---|---|---|
| E1 | 0 | nan | nan | nan | no | nan | no | no |
| E2 | 0 | nan | nan | nan | no | nan | no | no |
