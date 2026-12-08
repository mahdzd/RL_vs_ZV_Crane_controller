# Impulse analysis: PPO residual on OC command s3 (best ROC seed)

L = 6.000 m, omega = 1.2787 rad/s, T_d = 4.9139 s, zeta = 0.005; signal = vel; T_move = 8.50 s, brake impulse +0.0080 m/s.

- Residual sway: sim (nonlinear, max |theta| in the hold) **0.085 deg**, linear phasor 0.086 deg (|P(T_end)| = 0.0122 m/s).
- theta_lin vs sim: max error 0.0016 deg (0.06 % of the peak 2.64 deg).

## Lumps

| # | sign | area [m/s] | centroid [s] | start-end [s] | width [T_d] | phase [deg] |
|---|---|---|---|---|---|---|
| 0 | + | +0.3597 | 0.247 | 0.00-0.64 | 0.129 | 18 |
| 1 | + | +0.2852 | 2.435 | 1.88-3.00 | 0.229 | 178 |
| 2 | - | -0.2352 | 5.671 | 5.16-6.20 | 0.212 | 55 |
| 3 | - | -0.2448 | 6.814 | 6.70-6.95 | 0.050 | 139 |
| 4 | + | +0.1050 | 7.344 | 7.08-7.61 | 0.107 | 178 |
| 5 | - | -0.3143 | 8.363 | 8.20-8.50 | 0.061 | 253 |

Spacing in T_d (ZV: 0.5): consecutive 0.445, 0.659, 0.233, 0.108, 0.207; accel 0.445, 0.999; decel 0.233, 0.315.
|sum area exp(s t_c)| incl. brake = 0.1152 m/s vs |P(T_end)| = 0.0122 m/s.

## Equivalent shaper (NNLS deconvolution)

Reference: bang-coast-bang, D = 4.007 m, peak speed 0.974 m/s (move's peak 0.735 m/s), a_max = 8.903 m/s^2 (both chosen by the parsimony rule), T_ref = 4.24 s; raw gain sum c = 1.396.

| impulse | A_i | t_i [s] | t_i/T_d |
|---|---|---|---|
| 0 | 0.272 | 0.131 | 0.027 |
| 1 | 0.381 | 2.239 | 0.456 |
| 2 | 0.306 | 4.185 | 0.852 |
| 3 | 0.008 | 6.436 | 1.310 |
| 4 | 0.013 | 6.986 | 1.422 |
| 5 | 0.019 | 7.370 | 1.500 |

Fit R^2 = 0.873 (3 impulses with A >= 0.1, effective number 1/sum A^2 = 3.18). Fixed shapers on the same reference: ZV [0.5, 0.5] at [0, 0.5] T_d: R^2 = -1.849; ZVD [0.25, 0.5, 0.25] at [0, 0.5, 1] T_d: R^2 = -1.472.

## Insensitivity (L'/L range with residual <= 0.5 deg | <= 5 % of the unshaped peak = 0.552 deg)

| curve | range (fixed) | width | range (5 %) | width |
|---|---|---|---|---|
| RL / signal | 0.90-1.33 | 0.43 | 0.89-1.34 | 0.46 |
| unshaped ref | nan-nan | 0.00 | nan-nan | 0.00 |
| ZV-shaped ref | 0.89-1.08 | 0.19 | 0.87-1.09 | 0.22 |
| ZVD-shaped ref | 0.63-1.38 | 0.74 | 0.62-1.40 | 0.77 |
| closed loop (sim) | 0.70-1.30 | 0.60 | 0.70-1.40 | 0.70 |

Closed loop (policy in the sim at each L'): 0.5: 1.281, 0.6: 0.831, 0.7: 0.471, 0.8: 0.213, 0.9: 0.063, 1.0: 0.085, 1.1: 0.165, 1.2: 0.267, 1.3: 0.394, 1.4: 0.538, 1.5: 0.692 deg.

## Move duration

RL: T_move = 8.50 s (fixed by the task), last significant acceleration at 8.50 s. Matched unshaped reference 4.24 s; ZV-shaped 6.69 s; ZVD-shaped 9.15 s.
