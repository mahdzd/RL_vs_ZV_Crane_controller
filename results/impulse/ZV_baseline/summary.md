# Impulse analysis: ZV (PD-tracked, env baseline)

L = 6.000 m, omega = 1.2787 rad/s, T_d = 4.9139 s, zeta = 0.005; signal = vel; T_move = 8.50 s, brake impulse -0.0093 m/s.

- Residual sway: sim (nonlinear, max |theta| in the hold) **0.071 deg**, linear phasor 0.072 deg (|P(T_end)| = 0.0102 m/s).
- theta_lin vs sim: max error 0.0006 deg (0.02 % of the peak 2.81 deg).

## Lumps

| # | sign | area [m/s] | centroid [s] | start-end [s] | width [T_d] | phase [deg] |
|---|---|---|---|---|---|---|
| 0 | + | +0.4991 | 0.994 | 0.00-1.99 | 0.405 | 73 |
| 1 | - | -0.0166 | 2.023 | 2.00-2.05 | 0.010 | 148 |
| 2 | + | +0.3844 | 3.208 | 2.40-3.99 | 0.325 | 235 |
| 3 | - | -0.0161 | 4.021 | 4.00-4.05 | 0.011 | 295 |
| 4 | - | -0.3852 | 5.220 | 4.41-5.99 | 0.323 | 22 |
| 5 | + | +0.0166 | 6.023 | 6.00-6.05 | 0.010 | 81 |
| 6 | - | -0.4943 | 7.432 | 6.40-8.45 | 0.418 | 184 |

Spacing in T_d (ZV: 0.5): consecutive 0.210, 0.241, 0.165, 0.244, 0.163, 0.287; accel 0.451, 0.573; decel 0.407, 0.244, 0.450.
|sum area exp(s t_c)| incl. brake = 0.1154 m/s vs |P(T_end)| = 0.0102 m/s.

## Equivalent shaper (NNLS deconvolution)

Reference: bang-coast-bang, D = 3.998 m, peak speed 1.022 m/s (move's peak 0.889 m/s), a_max = 0.521 m/s^2 (both chosen by the parsimony rule), T_ref = 5.88 s; raw gain sum c = 1.016.

| impulse | A_i | t_i [s] | t_i/T_d |
|---|---|---|---|
| 0 | 0.533 | 0.000 | 0.000 |
| 1 | 0.456 | 2.440 | 0.497 |
| 2 | 0.012 | 6.060 | 1.233 |

Fit R^2 = 0.993 (2 impulses with A >= 0.1, effective number 1/sum A^2 = 2.04). Fixed shapers on the same reference: ZV [0.5, 0.5] at [0, 0.5] T_d: R^2 = 0.985; ZVD [0.25, 0.5, 0.25] at [0, 0.5, 1] T_d: R^2 = 0.633.

## Insensitivity (L'/L range with residual <= 0.5 deg | <= 5 % of the unshaped peak = 0.456 deg)

| curve | range (fixed) | width | range (5 %) | width |
|---|---|---|---|---|
| RL / signal | 0.84-1.08 | 0.24 | 0.86-1.08 | 0.21 |
| unshaped ref | nan-nan | 0.00 | nan-nan | 0.00 |
| ZV-shaped ref | 0.90-1.09 | 0.19 | 0.91-1.08 | 0.18 |
| ZVD-shaped ref | 0.57-1.39 | 0.82 | 0.57-1.37 | 0.80 |
| closed loop (sim) | 0.90-1.00 | 0.10 | 0.90-1.00 | 0.10 |

Closed loop (policy in the sim at each L'): 0.5: 2.469, 0.6: 0.532, 0.7: 0.391, 0.8: 0.575, 0.9: 0.358, 1.0: 0.071, 1.1: 0.574, 1.2: 1.096, 1.3: 1.595, 1.4: 2.054, 1.5: 2.465 deg.

## Move duration

RL: T_move = 8.50 s (fixed by the task), last significant acceleration at 8.50 s. Matched unshaped reference 5.88 s; ZV-shaped 8.34 s; ZVD-shaped 10.79 s.
