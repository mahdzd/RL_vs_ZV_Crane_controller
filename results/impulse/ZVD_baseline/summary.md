# Impulse analysis: ZVD compressed to 8.5 s (env baseline)

L = 6.000 m, omega = 1.2787 rad/s, T_d = 4.9139 s, zeta = 0.005; signal = vel; T_move = 8.50 s, brake impulse -0.0025 m/s.

- Residual sway: sim (nonlinear, max |theta| in the hold) **0.026 deg**, linear phasor 0.026 deg (|P(T_end)| = 0.0037 m/s).
- theta_lin vs sim: max error 0.0009 deg (0.03 % of the peak 2.79 deg).

## Lumps

| # | sign | area [m/s] | centroid [s] | start-end [s] | width [T_d] | phase [deg] |
|---|---|---|---|---|---|---|
| 0 | + | +0.4146 | 0.580 | 0.00-1.19 | 0.241 | 43 |
| 1 | - | -0.0162 | 1.224 | 1.21-1.25 | 0.008 | 90 |
| 2 | - | -0.0297 | 2.404 | 2.35-2.43 | 0.017 | 176 |
| 3 | + | +0.4613 | 3.068 | 2.44-3.65 | 0.245 | 225 |
| 4 | - | -0.0512 | 3.670 | 3.65-3.71 | 0.012 | 269 |
| 5 | - | -0.0703 | 4.860 | 4.79-4.94 | 0.030 | 356 |
| 6 | - | -0.3637 | 5.480 | 4.95-6.00 | 0.215 | 41 |
| 7 | + | +0.0493 | 6.074 | 6.03-6.10 | 0.015 | 85 |
| 8 | - | -0.0261 | 6.127 | 6.11-6.18 | 0.014 | 89 |
| 9 | - | -0.4063 | 7.886 | 7.26-8.50 | 0.252 | 218 |

Spacing in T_d (ZV: 0.5): consecutive 0.131, 0.240, 0.135, 0.122, 0.242, 0.126, 0.121, 0.011, 0.358; accel 0.506, 0.612; decel 0.240, 0.258, 0.242, 0.126, 0.132, 0.358.
|sum area exp(s t_c)| incl. brake = 0.0288 m/s vs |P(T_end)| = 0.0037 m/s.

## Equivalent shaper (NNLS deconvolution)

Reference: bang-coast-bang, D = 3.997 m, peak speed 1.671 m/s (move's peak 0.857 m/s), a_max = 1.308 m/s^2 (both chosen by the parsimony rule), T_ref = 3.68 s; raw gain sum c = 1.021.

| impulse | A_i | t_i [s] | t_i/T_d |
|---|---|---|---|
| 0 | 0.254 | 0.000 | 0.000 |
| 1 | 0.494 | 2.391 | 0.487 |
| 2 | 0.011 | 3.810 | 0.775 |
| 3 | 0.241 | 4.862 | 0.989 |

Fit R^2 = 0.987 (3 impulses with A >= 0.1, effective number 1/sum A^2 = 2.73). Fixed shapers on the same reference: ZV [0.5, 0.5] at [0, 0.5] T_d: R^2 = -0.058; ZVD [0.25, 0.5, 0.25] at [0, 0.5, 1] T_d: R^2 = 0.962.

## Insensitivity (L'/L range with residual <= 0.5 deg | <= 5 % of the unshaped peak = 1.210 deg)

| curve | range (fixed) | width | range (5 %) | width |
|---|---|---|---|---|
| RL / signal | 0.82-1.23 | 0.41 | 0.76-1.43 | 0.68 |
| unshaped ref | nan-nan | 0.00 | nan-nan | 0.00 |
| ZV-shaped ref | 0.98-1.03 | 0.05 | 0.94-1.08 | 0.14 |
| ZVD-shaped ref | 0.84-1.24 | 0.40 | 0.77-1.44 | 0.67 |
| closed loop (sim) | 0.90-1.20 | 0.30 | 0.80-1.40 | 0.60 |

Closed loop (policy in the sim at each L'): 0.5: 7.402, 0.6: 3.995, 0.7: 1.796, 0.8: 0.611, 0.9: 0.087, 1.0: 0.026, 1.1: 0.125, 1.2: 0.405, 1.3: 0.746, 1.4: 1.106, 1.5: 1.460 deg.

## Move duration

RL: T_move = 8.50 s (fixed by the task), last significant acceleration at 8.50 s. Matched unshaped reference 3.68 s; ZV-shaped 6.13 s; ZVD-shaped 8.59 s.
