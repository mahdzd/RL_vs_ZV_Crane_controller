# Impulse analysis: T3 s2

L = 6.000 m, omega = 1.2787 rad/s, T_d = 4.9139 s, zeta = 0.005; signal = vel; T_move = 8.50 s, brake impulse -0.0013 m/s.

- Residual sway: sim (nonlinear, max |theta| in the hold) **0.362 deg**, linear phasor 0.359 deg (|P(T_end)| = 0.0508 m/s).
- theta_lin vs sim: max error 0.0045 deg (0.12 % of the peak 3.77 deg).

## Lumps

| # | sign | area [m/s] | centroid [s] | start-end [s] | width [T_d] | phase [deg] |
|---|---|---|---|---|---|---|
| 0 | + | +0.5801 | 0.188 | 0.00-0.54 | 0.110 | 14 |
| 1 | - | -0.1311 | 1.009 | 0.81-1.25 | 0.091 | 74 |
| 2 | + | +0.3439 | 2.080 | 1.62-2.56 | 0.191 | 152 |
| 3 | - | -0.1911 | 4.718 | 4.50-4.98 | 0.098 | 346 |
| 4 | - | -0.1359 | 5.624 | 5.36-5.92 | 0.114 | 52 |
| 5 | - | -0.0344 | 6.228 | 6.13-6.32 | 0.038 | 96 |
| 6 | - | -0.0474 | 8.192 | 8.06-8.32 | 0.052 | 240 |

Spacing in T_d (ZV: 0.5): consecutive 0.167, 0.218, 0.537, 0.184, 0.123, 0.400; accel 0.385; decel 0.755, 0.184, 0.123, 0.400.
|sum area exp(s t_c)| incl. brake = 0.1239 m/s vs |P(T_end)| = 0.0508 m/s.

## Equivalent shaper (NNLS deconvolution)

Reference: bang-coast-bang, D = 3.999 m, peak speed 1.469 m/s (move's peak 0.816 m/s), a_max = 3.606 m/s^2 (both chosen by the parsimony rule), T_ref = 3.14 s; raw gain sum c = 1.103.

| impulse | A_i | t_i [s] | t_i/T_d |
|---|---|---|---|
| 0 | 0.548 | 0.000 | 0.000 |
| 1 | 0.367 | 2.705 | 0.551 |
| 2 | 0.086 | 5.451 | 1.109 |

Fit R^2 = 0.828 (2 impulses with A >= 0.1, effective number 1/sum A^2 = 2.26). Fixed shapers on the same reference: ZV [0.5, 0.5] at [0, 0.5] T_d: R^2 = -1.239; ZVD [0.25, 0.5, 0.25] at [0, 0.5, 1] T_d: R^2 = -0.945.

## Insensitivity (L'/L range with residual <= 0.5 deg | <= 5 % of the unshaped peak = 1.117 deg)

| curve | range (fixed) | width | range (5 %) | width |
|---|---|---|---|---|
| RL / signal | 0.89-1.06 | 0.17 | 0.78-1.25 | 0.47 |
| unshaped ref | nan-nan | 0.00 | nan-nan | 0.00 |
| ZV-shaped ref | 0.98-1.03 | 0.05 | 0.94-1.07 | 0.13 |
| ZVD-shaped ref | 0.83-1.24 | 0.41 | 0.77-1.42 | 0.65 |
| closed loop (sim) | 0.90-1.50 | 0.60 | 0.50-1.50 | 1.00 |

Closed loop (policy in the sim at each L'): 0.5: 0.816, 0.6: 0.792, 0.7: 0.648, 0.8: 0.534, 0.9: 0.432, 1.0: 0.362, 1.1: 0.303, 1.2: 0.268, 1.3: 0.263, 1.4: 0.294, 1.5: 0.377 deg.

## Move duration

RL: T_move = 8.50 s (fixed by the task), last significant acceleration at 8.46 s. Matched unshaped reference 3.14 s; ZV-shaped 5.59 s; ZVD-shaped 8.05 s.
