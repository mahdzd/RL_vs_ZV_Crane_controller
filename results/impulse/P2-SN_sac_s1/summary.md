# Impulse analysis: SAC SN s1

L = 6.000 m, omega = 1.2787 rad/s, T_d = 4.9139 s, zeta = 0.005; signal = vel; T_move = 8.50 s, brake impulse +0.0058 m/s.

- Residual sway: sim (nonlinear, max |theta| in the hold) **0.062 deg**, linear phasor 0.057 deg (|P(T_end)| = 0.0081 m/s).
- theta_lin vs sim: max error 0.0058 deg (0.15 % of the peak 3.88 deg).

## Lumps

| # | sign | area [m/s] | centroid [s] | start-end [s] | width [T_d] | phase [deg] |
|---|---|---|---|---|---|---|
| 0 | + | +0.6036 | 0.194 | 0.00-0.57 | 0.115 | 14 |
| 1 | - | -0.2307 | 1.052 | 0.72-1.36 | 0.130 | 77 |
| 2 | + | +0.4606 | 2.239 | 1.65-2.86 | 0.246 | 164 |
| 3 | - | -0.0954 | 3.621 | 3.41-3.85 | 0.091 | 265 |
| 4 | - | -0.0609 | 4.467 | 4.33-4.60 | 0.054 | 327 |
| 5 | - | -0.0703 | 4.770 | 4.63-4.91 | 0.057 | 349 |
| 6 | - | -0.0732 | 5.523 | 5.38-5.67 | 0.061 | 45 |
| 7 | - | -0.0854 | 6.207 | 6.02-6.41 | 0.079 | 95 |
| 8 | - | -0.1161 | 6.962 | 6.74-7.20 | 0.094 | 150 |
| 9 | - | -0.0591 | 8.325 | 8.21-8.45 | 0.049 | 250 |

Spacing in T_d (ZV: 0.5): consecutive 0.175, 0.242, 0.281, 0.172, 0.062, 0.153, 0.139, 0.154, 0.277; accel 0.416; decel 0.523, 0.172, 0.062, 0.153, 0.139, 0.154, 0.277.
|sum area exp(s t_c)| incl. brake = 0.0657 m/s vs |P(T_end)| = 0.0081 m/s.

## Equivalent shaper (NNLS deconvolution)

Reference: bang-coast-bang, D = 3.998 m, peak speed 1.161 m/s (move's peak 0.893 m/s), a_max = 2.776 m/s^2 (both chosen by the parsimony rule), T_ref = 3.87 s; raw gain sum c = 1.284.

| impulse | A_i | t_i [s] | t_i/T_d |
|---|---|---|---|
| 0 | 0.562 | 0.000 | 0.000 |
| 1 | 0.017 | 0.390 | 0.079 |
| 2 | 0.328 | 3.427 | 0.697 |
| 3 | 0.093 | 6.869 | 1.398 |

Fit R^2 = 0.776 (2 impulses with A >= 0.1, effective number 1/sum A^2 = 2.32). Fixed shapers on the same reference: ZV [0.5, 0.5] at [0, 0.5] T_d: R^2 = -0.438; ZVD [0.25, 0.5, 0.25] at [0, 0.5, 1] T_d: R^2 = -0.584.

## Insensitivity (L'/L range with residual <= 0.5 deg | <= 5 % of the unshaped peak = 0.702 deg)

| curve | range (fixed) | width | range (5 %) | width |
|---|---|---|---|---|
| RL / signal | 0.88-1.10 | 0.23 | 0.83-1.15 | 0.31 |
| unshaped ref | nan-nan | 0.00 | nan-nan | 0.00 |
| ZV-shaped ref | 0.96-1.04 | 0.09 | 0.94-1.06 | 0.12 |
| ZVD-shaped ref | 0.78-1.29 | 0.51 | 0.73-1.36 | 0.63 |
| closed loop (sim) | 0.70-1.50 | 0.80 | 0.70-1.50 | 0.80 |

Closed loop (policy in the sim at each L'): 0.5: 0.888, 0.6: 1.645, 0.7: 0.427, 0.8: 0.281, 0.9: 0.170, 1.0: 0.062, 1.1: 0.041, 1.2: 0.146, 1.3: 0.254, 1.4: 0.366, 1.5: 0.490 deg.

## Move duration

RL: T_move = 8.50 s (fixed by the task), last significant acceleration at 8.50 s. Matched unshaped reference 3.87 s; ZV-shaped 6.33 s; ZVD-shaped 8.78 s.
