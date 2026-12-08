# Impulse analysis: T3 s5

L = 6.000 m, omega = 1.2787 rad/s, T_d = 4.9139 s, zeta = 0.005; signal = vel; T_move = 8.50 s, brake impulse -0.0002 m/s.

- Residual sway: sim (nonlinear, max |theta| in the hold) **0.043 deg**, linear phasor 0.040 deg (|P(T_end)| = 0.0056 m/s).
- theta_lin vs sim: max error 0.0060 deg (0.14 % of the peak 4.15 deg).

## Lumps

| # | sign | area [m/s] | centroid [s] | start-end [s] | width [T_d] | phase [deg] |
|---|---|---|---|---|---|---|
| 0 | + | +0.6656 | 0.169 | 0.00-0.54 | 0.109 | 12 |
| 1 | - | -0.2036 | 0.909 | 0.70-1.10 | 0.081 | 67 |
| 2 | + | +0.0622 | 1.715 | 1.60-1.82 | 0.045 | 126 |
| 3 | + | +0.1992 | 2.260 | 1.99-2.52 | 0.108 | 166 |
| 4 | - | -0.0662 | 3.849 | 3.71-3.98 | 0.054 | 282 |
| 5 | - | -0.1303 | 4.397 | 4.20-4.61 | 0.082 | 322 |
| 6 | - | -0.2686 | 5.410 | 5.03-5.83 | 0.165 | 36 |

Spacing in T_d (ZV: 0.5): consecutive 0.151, 0.164, 0.111, 0.323, 0.111, 0.206; accel 0.315, 0.111; decel 0.598, 0.111, 0.206.
|sum area exp(s t_c)| incl. brake = 0.0414 m/s vs |P(T_end)| = 0.0056 m/s.

## Equivalent shaper (NNLS deconvolution)

Reference: bang-coast-bang, D = 4.005 m, peak speed 1.131 m/s (move's peak 0.887 m/s), a_max = 4.018 m/s^2 (both chosen by the parsimony rule), T_ref = 3.83 s; raw gain sum c = 1.300.

| impulse | A_i | t_i [s] | t_i/T_d |
|---|---|---|---|
| 0 | 0.546 | 0.000 | 0.000 |
| 1 | 0.082 | 0.295 | 0.060 |
| 2 | 0.287 | 3.520 | 0.716 |
| 3 | 0.084 | 7.060 | 1.437 |

Fit R^2 = 0.775 (2 impulses with A >= 0.1, effective number 1/sum A^2 = 2.53). Fixed shapers on the same reference: ZV [0.5, 0.5] at [0, 0.5] T_d: R^2 = -0.724; ZVD [0.25, 0.5, 0.25] at [0, 0.5, 1] T_d: R^2 = -0.944.

## Insensitivity (L'/L range with residual <= 0.5 deg | <= 5 % of the unshaped peak = 0.669 deg)

| curve | range (fixed) | width | range (5 %) | width |
|---|---|---|---|---|
| RL / signal | 0.94-1.08 | 0.14 | 0.92-1.10 | 0.19 |
| unshaped ref | nan-nan | 0.00 | nan-nan | 0.00 |
| ZV-shaped ref | 0.96-1.05 | 0.09 | 0.94-1.06 | 0.13 |
| ZVD-shaped ref | 0.77-1.31 | 0.54 | 0.72-1.36 | 0.65 |
| closed loop (sim) | 0.50-1.50 | 1.00 | 0.50-1.50 | 1.00 |

Closed loop (policy in the sim at each L'): 0.5: 0.282, 0.6: 0.307, 0.7: 0.297, 0.8: 0.107, 0.9: 0.072, 1.0: 0.043, 1.1: 0.013, 1.2: 0.089, 1.3: 0.182, 1.4: 0.281, 1.5: 0.378 deg.

## Move duration

RL: T_move = 8.50 s (fixed by the task), last significant acceleration at 7.42 s. Matched unshaped reference 3.83 s; ZV-shaped 6.29 s; ZVD-shaped 8.74 s.
