# D-053 Block A: energy fine-tunes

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
