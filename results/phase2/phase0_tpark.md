# Phase 2 / 2.8: parking threshold from the v6 R6 eval logs

progress = 1 - |e_x| / 4 m, deterministic periodic evals (every 50k).

| seed | first_progress_0.9 | last_step_progress_above_0.6 |
|---|---|---|
| 0 | 800000 | 2000000 |
| 1 | 600000 | 2000000 |
| 2 | nan | 150000 |

T_s1 = 600000; T_park = max(1.0M, 1.5 T_s1) rounded up to 100k = **1,000,000**