# Impulse analysis: SAC SN s9

L = 6.000 m, omega = 1.2787 rad/s, T_d = 4.9139 s, zeta = 0.005; signal = vel; T_move = 8.50 s, brake impulse -0.0049 m/s.

- Residual sway: sim (nonlinear, max |theta| in the hold) **0.035 deg**, linear phasor 0.028 deg (|P(T_end)| = 0.0040 m/s).
- theta_lin vs sim: max error 0.0091 deg (0.21 % of the peak 4.36 deg).

## Lumps

| # | sign | area [m/s] | centroid [s] | start-end [s] | width [T_d] | phase [deg] |
|---|---|---|---|---|---|---|
| 0 | + | +0.6951 | 0.206 | 0.00-0.56 | 0.113 | 15 |
| 1 | - | -0.3395 | 1.084 | 0.72-1.47 | 0.151 | 79 |
| 2 | + | +0.5229 | 2.159 | 1.59-2.75 | 0.236 | 158 |
| 3 | - | -0.1479 | 4.018 | 3.75-4.30 | 0.112 | 294 |
| 4 | - | -0.0907 | 4.904 | 4.78-5.04 | 0.053 | 359 |
| 5 | - | -0.1599 | 5.513 | 5.29-5.73 | 0.090 | 44 |
| 6 | + | +0.0549 | 5.952 | 5.86-6.04 | 0.039 | 76 |
| 7 | - | -0.2621 | 6.453 | 6.13-6.87 | 0.150 | 113 |
| 8 | - | -0.0923 | 8.056 | 7.94-8.18 | 0.050 | 230 |

Spacing in T_d (ZV: 0.5): consecutive 0.179, 0.219, 0.378, 0.180, 0.124, 0.089, 0.102, 0.326; accel 0.397, 0.772; decel 0.597, 0.180, 0.124, 0.191, 0.326.
|sum area exp(s t_c)| incl. brake = 0.0549 m/s vs |P(T_end)| = 0.0040 m/s.

## Equivalent shaper (NNLS deconvolution)

Reference: bang-coast-bang, D = 3.997 m, peak speed 1.277 m/s (move's peak 0.896 m/s), a_max = 2.734 m/s^2 (both chosen by the parsimony rule), T_ref = 3.60 s; raw gain sum c = 1.398.

| impulse | A_i | t_i [s] | t_i/T_d |
|---|---|---|---|
| 0 | 0.479 | 0.000 | 0.000 |
| 1 | 0.095 | 1.532 | 0.312 |
| 2 | 0.316 | 3.116 | 0.634 |
| 3 | 0.021 | 4.695 | 0.955 |
| 4 | 0.089 | 6.244 | 1.271 |

Fit R^2 = 0.759 (2 impulses with A >= 0.1, effective number 1/sum A^2 = 2.88). Fixed shapers on the same reference: ZV [0.5, 0.5] at [0, 0.5] T_d: R^2 = -0.529; ZVD [0.25, 0.5, 0.25] at [0, 0.5, 1] T_d: R^2 = -0.649.

## Insensitivity (L'/L range with residual <= 0.5 deg | <= 5 % of the unshaped peak = 0.844 deg)

| curve | range (fixed) | width | range (5 %) | width |
|---|---|---|---|---|
| RL / signal | 0.92-1.08 | 0.17 | 0.86-1.15 | 0.29 |
| unshaped ref | nan-nan | 0.00 | nan-nan | 0.00 |
| ZV-shaped ref | 0.97-1.04 | 0.07 | 0.94-1.06 | 0.12 |
| ZVD-shaped ref | 0.81-1.27 | 0.46 | 0.76-1.38 | 0.62 |
| closed loop (sim) | 0.80-1.50 | 0.70 | 0.80-1.50 | 0.70 |

Closed loop (policy in the sim at each L'): 0.5: inf, 0.6: 4.117, 0.7: 4.213, 0.8: 0.145, 0.9: 0.094, 1.0: 0.035, 1.1: 0.044, 1.2: 0.142, 1.3: 0.241, 1.4: 0.329, 1.5: 0.396 deg.

## Move duration

RL: T_move = 8.50 s (fixed by the task), last significant acceleration at 8.42 s. Matched unshaped reference 3.60 s; ZV-shaped 6.06 s; ZVD-shaped 8.52 s.
