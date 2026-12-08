# Phase 2 / 2.3: worst-arrival bound and R_fail

Stress policies run for the full 8.5 s on the nominal env (failures discarded for E_max).

| policy | failure | E_ratio | v_b | e_x | res |
|---|---|---|---|---|---|
| a: +-1 every step | nan | 10.435 | 0.126 | 3.934 | 0.007 |
| b: +-1 every 2 steps | nan | 10.508 | 0.256 | 3.773 | 0.083 |
| b: +-1 every 3 steps | nan | 10.580 | 0.163 | 3.577 | 0.352 |
| b: +-1 every 5 steps | nan | 10.987 | 0.546 | 3.090 | 0.713 |
| b: +-1 every 8 steps | nan | 12.501 | 0.682 | 2.232 | 0.760 |
| c: uniform random seed 0 | nan | 9.577 | 0.185 | 2.106 | 2.570 |
| c: uniform random seed 1 | nan | 8.558 | 0.026 | 3.672 | 0.414 |
| c: uniform random seed 2 | nan | 8.994 | 0.783 | 4.091 | 1.733 |
| c: uniform random seed 3 | nan | 8.427 | 0.089 | 3.355 | 1.712 |
| c: uniform random seed 4 | nan | 8.486 | 0.200 | 2.812 | 5.851 |
| c: uniform random seed 5 | nan | 8.350 | 0.110 | 3.882 | 2.978 |
| c: uniform random seed 6 | nan | 8.929 | 0.393 | 2.916 | 1.910 |
| c: uniform random seed 7 | nan | 8.460 | 0.327 | 3.893 | 1.525 |
| c: uniform random seed 8 | rail | 3.980 | nan | nan | nan |
| c: uniform random seed 9 | nan | 9.036 | 0.644 | 2.505 | 4.228 |
| c: uniform random seed 10 | nan | 9.499 | 0.384 | 4.995 | 5.095 |
| c: uniform random seed 11 | rail | 4.639 | nan | nan | nan |
| c: uniform random seed 12 | nan | 9.180 | 0.276 | 3.915 | 3.729 |
| c: uniform random seed 13 | nan | 8.559 | 0.347 | 2.965 | 3.997 |
| c: uniform random seed 14 | nan | 9.150 | 0.016 | 4.089 | 0.423 |
| c: uniform random seed 15 | nan | 8.837 | 0.087 | 3.107 | 3.435 |
| c: uniform random seed 16 | nan | 8.957 | 0.269 | 3.182 | 4.301 |
| c: uniform random seed 17 | nan | 7.974 | 0.601 | 4.509 | 1.766 |
| c: uniform random seed 18 | nan | 8.926 | 0.668 | 4.350 | 3.344 |
| c: uniform random seed 19 | nan | 8.960 | 0.335 | 4.031 | 3.050 |

- E_max = max E/E_ZV of non-failed episodes x 1.25 = 15.626
- v_b max (x 1.25, at least 1 m/s) = 1.000 m/s; |e_x| <= 5 m (rails); theta_res < 30 deg
- J_p,max = ln(1+5/0.02) + ln(1+v_b,max/0.05) + ln(1+30/0.5) = 12.681
- worst arrival = -J_p,max - 3 (E_max/1.1 - 1) = -52.298
- energy cap: none
- worst arrival used: -52.298
- **R_fail = -58**