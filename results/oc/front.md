# Phase 2.2 optimal-control front

Direct multiple shooting, N = 170 intervals of 50 ms (ZOH voltage), RK4 substeps of 5 ms, the env's own nonlinear model (tanh Coulomb friction is the env's model, not an extra smoothing), |V| <= 24 V, |i| <= 12 A, exact no-regen energy via slacks. Every solution is replayed in the env; **env columns are the reported numbers**.

E_ZV = 59.077 J (env, nominal).

| family | A_max_deg | E_max_frac | status | solver_E_ratio | solver_A_deg | env_residual_deg | env_pos_err_m | env_v_brake_mps | env_E_ratio_zv | env_success | env_zv_comparable |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a | 0.5000 | nan | solved | 0.7239 | 0.5000 | 0.4960 | -0.0000 | 0.0000 | 0.7223 | yes | no |
| a | 0.2000 | nan | solved | 0.7331 | 0.2001 | 0.1984 | -0.0000 | 0.0000 | 0.7314 | yes | no |
| a | 0.1000 | nan | solved | 0.7361 | 0.1002 | 0.0993 | 0.0000 | 0.0000 | 0.7344 | yes | yes |
| a | 0.0500 | nan | solved | 0.7377 | 0.0503 | 0.0499 | -0.0000 | -0.0000 | 0.7360 | yes | yes |
| a | 0.0200 | nan | solved | 0.7386 | 0.0208 | 0.0206 | -0.0000 | 0.0000 | 0.7369 | yes | yes |
| a | 0.0100 | nan | solved | 0.7389 | 0.0115 | 0.0114 | 0.0000 | 0.0000 | 0.7372 | yes | yes |
| b | nan | 0.7000 | solved | 0.7000 | 1.3302 | 1.3211 | 0.0000 | -0.0000 | 0.6986 | no | no |
| b | nan | 0.8000 | solved | 0.7396 | 0.0000 | 0.0000 | -0.0000 | 0.0000 | 0.7375 | yes | yes |
| b | nan | 0.9000 | solved | 0.8998 | 0.0000 | 0.0000 | -0.0000 | -0.0000 | 0.7549 | yes | yes |
| b | nan | 1.0000 | solved | 0.9983 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.7611 | yes | yes |
| b | nan | 1.1000 | solved | 1.0923 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.7652 | yes | yes |
| b | nan | 1.2000 | solved | 0.7396 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.7375 | yes | yes |
| b | nan | 1.3000 | solved | 1.0259 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.7624 | yes | yes |