# D-053 Block A: energy fine-tunes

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
