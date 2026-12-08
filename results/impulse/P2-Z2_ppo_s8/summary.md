# Impulse analysis: PPO Z2 s8 (best Z2 seed)

L = 6.000 m, omega = 1.2787 rad/s, T_d = 4.9139 s, zeta = 0.005; signal = vel; T_move = 8.50 s, brake impulse +0.0048 m/s.

- Residual sway: sim (nonlinear, max |theta| in the hold) **0.226 deg**, linear phasor 0.241 deg (|P(T_end)| = 0.0340 m/s).
- theta_lin vs sim: max error 0.0240 deg (0.45 % of the peak 5.37 deg).

## Lumps

| # | sign | area [m/s] | centroid [s] | start-end [s] | width [T_d] | phase [deg] |
|---|---|---|---|---|---|---|
| 0 | + | +0.8231 | 0.136 | 0.00-0.41 | 0.083 | 10 |
| 1 | - | -0.4791 | 1.167 | 0.76-1.54 | 0.159 | 85 |
| 2 | + | +0.5541 | 2.544 | 2.06-2.99 | 0.190 | 186 |
| 3 | - | -0.4186 | 4.321 | 3.92-4.71 | 0.160 | 317 |

Spacing in T_d (ZV: 0.5): consecutive 0.210, 0.280, 0.362; accel 0.490; decel 0.642.
|sum area exp(s t_c)| incl. brake = 0.1488 m/s vs |P(T_end)| = 0.0340 m/s.

## Equivalent shaper (NNLS deconvolution)

Reference: bang-coast-bang, D = 3.987 m, peak speed 1.898 m/s (move's peak 0.949 m/s), a_max = 5.992 m/s^2 (both chosen by the parsimony rule), T_ref = 2.43 s; raw gain sum c = 1.408.

| impulse | A_i | t_i [s] | t_i/T_d |
|---|---|---|---|
| 0 | 0.422 | 0.000 | 0.000 |
| 1 | 0.468 | 2.093 | 0.426 |
| 2 | 0.109 | 4.185 | 0.852 |

Fit R^2 = 0.715 (3 impulses with A >= 0.1, effective number 1/sum A^2 = 2.44). Fixed shapers on the same reference: ZV [0.5, 0.5] at [0, 0.5] T_d: R^2 = -1.200; ZVD [0.25, 0.5, 0.25] at [0, 0.5, 1] T_d: R^2 = -0.802.

## Insensitivity (L'/L range with residual <= 0.5 deg | <= 5 % of the unshaped peak = 1.851 deg)

| curve | range (fixed) | width | range (5 %) | width |
|---|---|---|---|---|
| RL / signal | 0.96-1.08 | 0.12 | 0.85-1.50 | 0.65 |
| unshaped ref | nan-nan | 0.00 | nan-nan | 0.00 |
| ZV-shaped ref | 0.98-1.02 | 0.04 | 0.93-1.09 | 0.17 |
| ZVD-shaped ref | 0.85-1.21 | 0.36 | 0.75-1.50 | 0.75 |
| closed loop (sim) | 1.00-1.00 | 0.00 | 0.80-1.50 | 0.70 |

Closed loop (policy in the sim at each L'): 0.5: 1.812, 0.6: 1.039, 0.7: 1.926, 0.8: 1.560, 0.9: 0.635, 1.0: 0.226, 1.1: 0.791, 1.2: 1.165, 1.3: 1.384, 1.4: 1.442, 1.5: 1.394 deg.

## Move duration

RL: T_move = 8.50 s (fixed by the task), last significant acceleration at 8.27 s. Matched unshaped reference 2.43 s; ZV-shaped 4.88 s; ZVD-shaped 7.34 s.
