# Impulse analysis: T3 s8

L = 6.000 m, omega = 1.2787 rad/s, T_d = 4.9139 s, zeta = 0.005; signal = vel; T_move = 8.50 s, brake impulse -0.0026 m/s.

- Residual sway: sim (nonlinear, max |theta| in the hold) **0.099 deg**, linear phasor 0.109 deg (|P(T_end)| = 0.0154 m/s).
- theta_lin vs sim: max error 0.0099 deg (0.21 % of the peak 4.68 deg).

## Lumps

| # | sign | area [m/s] | centroid [s] | start-end [s] | width [T_d] | phase [deg] |
|---|---|---|---|---|---|---|
| 0 | + | +0.6969 | 0.165 | 0.00-0.48 | 0.097 | 12 |
| 1 | - | -0.2914 | 1.114 | 0.82-1.41 | 0.121 | 82 |
| 2 | + | +0.4887 | 2.111 | 1.53-2.79 | 0.255 | 155 |
| 3 | - | -0.1591 | 3.480 | 3.26-3.73 | 0.097 | 255 |
| 4 | - | -0.0802 | 4.570 | 4.42-4.73 | 0.063 | 335 |
| 5 | - | -0.1438 | 5.104 | 4.86-5.36 | 0.101 | 14 |
| 6 | - | -0.0626 | 5.995 | 5.88-6.11 | 0.047 | 79 |
| 7 | - | -0.0559 | 6.523 | 6.42-6.62 | 0.041 | 118 |

Spacing in T_d (ZV: 0.5): consecutive 0.193, 0.203, 0.279, 0.222, 0.109, 0.181, 0.107; accel 0.396; decel 0.482, 0.222, 0.109, 0.181, 0.107.
|sum area exp(s t_c)| incl. brake = 0.1154 m/s vs |P(T_end)| = 0.0154 m/s.

## Equivalent shaper (NNLS deconvolution)

Reference: bang-coast-bang, D = 3.997 m, peak speed 1.197 m/s (move's peak 0.958 m/s), a_max = 3.583 m/s^2 (both chosen by the parsimony rule), T_ref = 3.68 s; raw gain sum c = 1.345.

| impulse | A_i | t_i [s] | t_i/T_d |
|---|---|---|---|
| 0 | 0.537 | 0.000 | 0.000 |
| 1 | 0.043 | 0.347 | 0.071 |
| 2 | 0.035 | 1.430 | 0.291 |
| 3 | 0.283 | 3.329 | 0.677 |
| 4 | 0.102 | 6.654 | 1.354 |

Fit R^2 = 0.789 (3 impulses with A >= 0.1, effective number 1/sum A^2 = 2.62). Fixed shapers on the same reference: ZV [0.5, 0.5] at [0, 0.5] T_d: R^2 = -0.245; ZVD [0.25, 0.5, 0.25] at [0, 0.5, 1] T_d: R^2 = -0.533.

## Insensitivity (L'/L range with residual <= 0.5 deg | <= 5 % of the unshaped peak = 0.749 deg)

| curve | range (fixed) | width | range (5 %) | width |
|---|---|---|---|---|
| RL / signal | 0.96-1.07 | 0.11 | 0.93-1.10 | 0.17 |
| unshaped ref | nan-nan | 0.00 | nan-nan | 0.00 |
| ZV-shaped ref | 0.96-1.04 | 0.08 | 0.94-1.06 | 0.12 |
| ZVD-shaped ref | 0.79-1.29 | 0.50 | 0.74-1.37 | 0.63 |
| closed loop (sim) | 0.50-1.50 | 1.00 | 0.50-1.50 | 1.00 |

Closed loop (policy in the sim at each L'): 0.5: 0.211, 0.6: 0.130, 0.7: 0.169, 0.8: 0.123, 0.9: 0.107, 1.0: 0.099, 1.1: 0.150, 1.2: 0.240, 1.3: 0.319, 1.4: 0.347, 1.5: 0.360 deg.

## Move duration

RL: T_move = 8.50 s (fixed by the task), last significant acceleration at 7.10 s. Matched unshaped reference 3.68 s; ZV-shaped 6.14 s; ZVD-shaped 8.59 s.
