# Phase 2.1 representability of the ZV command

ZV's applied terminal voltage (5 ms samples of the baseline episode) averaged over windows of Delta and replayed open loop as ZOH in the env at control period Delta (move time fixed at 8.5 s).

| delta_ms | note | residual_deg | pos_err_m | E_ratio_zv |
|---|---|---|---|---|
| 0 | ZV baseline (PD tracker, 50 ms) | 0.0712 | -0.0020 | 1.0000 |
| 10 | ZV applied voltage, ZOH replay | 0.0712 | -0.0020 | 1.0031 |
| 20 | ZV applied voltage, ZOH replay | 0.0711 | -0.0020 | 1.0012 |
| 25 | ZV applied voltage, ZOH replay | 0.0712 | -0.0020 | 1.0025 |
| 50 | ZV applied voltage, ZOH replay | 0.0712 | -0.0020 | 1.0000 |
| 100 | ZV applied voltage, ZOH replay | 0.0694 | -0.0020 | 0.1266 |
| 250 | ZV applied voltage, ZOH replay | 0.0633 | -0.0027 | 0.0955 |

Largest Delta in {10, 20, 25, 50} ms with residual <= 0.1 deg and |pos err| <= 0.02 m: **50 ms**.