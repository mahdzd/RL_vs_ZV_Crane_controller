# Impulse analysis: T3 (SN + swing PBRS) s1

L = 6.000 m, omega = 1.2787 rad/s, T_d = 4.9139 s, zeta = 0.005; signal = vel; T_move = 8.50 s, brake impulse +0.0048 m/s.

- Residual sway: sim (nonlinear, max |theta| in the hold) **0.425 deg**, linear phasor 0.432 deg (|P(T_end)| = 0.0610 m/s).
- theta_lin vs sim: max error 0.0039 deg (0.10 % of the peak 3.74 deg).

## Lumps

| # | sign | area [m/s] | centroid [s] | start-end [s] | width [T_d] | phase [deg] |
|---|---|---|---|---|---|---|
| 0 | + | +0.5336 | 0.168 | 0.00-0.51 | 0.103 | 12 |
| 1 | - | -0.0288 | 0.900 | 0.83-0.96 | 0.026 | 66 |
| 2 | - | -0.0739 | 1.274 | 1.16-1.39 | 0.046 | 93 |
| 3 | + | +0.0252 | 1.582 | 1.52-1.65 | 0.025 | 116 |
| 4 | + | +0.3052 | 2.368 | 1.92-2.88 | 0.196 | 173 |
| 5 | - | -0.1593 | 4.585 | 4.32-4.88 | 0.114 | 336 |
| 6 | - | -0.0185 | 5.419 | 5.40-5.44 | 0.008 | 37 |
| 7 | - | -0.0293 | 5.522 | 5.49-5.54 | 0.011 | 45 |
| 8 | - | -0.0347 | 5.623 | 5.60-5.65 | 0.010 | 52 |
| 9 | - | -0.0298 | 5.723 | 5.70-5.75 | 0.012 | 59 |
| 10 | - | -0.0271 | 5.823 | 5.79-5.86 | 0.012 | 67 |
| 11 | - | -0.1572 | 6.152 | 5.90-6.42 | 0.106 | 91 |
| 12 | - | -0.0239 | 7.822 | 7.77-7.88 | 0.023 | 213 |
| 13 | - | -0.0370 | 8.074 | 7.98-8.17 | 0.038 | 231 |

Spacing in T_d (ZV: 0.5): consecutive 0.149, 0.076, 0.063, 0.160, 0.451, 0.170, 0.021, 0.021, 0.020, 0.020, 0.067, 0.340, 0.051; accel 0.288, 0.160; decel 0.076, 0.674, 0.170, 0.021, 0.021, 0.020, 0.020, 0.067, 0.340, 0.051.
|sum area exp(s t_c)| incl. brake = 0.1001 m/s vs |P(T_end)| = 0.0610 m/s.

## Equivalent shaper (NNLS deconvolution)

Reference: bang-coast-bang, D = 3.991 m, peak speed 1.330 m/s (move's peak 0.819 m/s), a_max = 3.265 m/s^2 (both chosen by the parsimony rule), T_ref = 3.42 s; raw gain sum c = 1.111.

| impulse | A_i | t_i [s] | t_i/T_d |
|---|---|---|---|
| 0 | 0.537 | 0.000 | 0.000 |
| 1 | 0.017 | 0.470 | 0.096 |
| 2 | 0.108 | 1.418 | 0.289 |
| 3 | 0.327 | 2.989 | 0.608 |
| 4 | 0.011 | 6.000 | 1.221 |

Fit R^2 = 0.808 (3 impulses with A >= 0.1, effective number 1/sum A^2 = 2.46). Fixed shapers on the same reference: ZV [0.5, 0.5] at [0, 0.5] T_d: R^2 = -1.714; ZVD [0.25, 0.5, 0.25] at [0, 0.5, 1] T_d: R^2 = -1.437.

## Insensitivity (L'/L range with residual <= 0.5 deg | <= 5 % of the unshaped peak = 0.920 deg)

| curve | range (fixed) | width | range (5 %) | width |
|---|---|---|---|---|
| RL / signal | 0.98-1.18 | 0.20 | 0.89-1.28 | 0.40 |
| unshaped ref | nan-nan | 0.00 | nan-nan | 0.00 |
| ZV-shaped ref | 0.97-1.04 | 0.07 | 0.94-1.06 | 0.12 |
| ZVD-shaped ref | 0.82-1.26 | 0.44 | 0.77-1.39 | 0.63 |
| closed loop (sim) | 0.70-1.10 | 0.40 | 0.50-1.50 | 1.00 |

Closed loop (policy in the sim at each L'): 0.5: 0.628, 0.6: 0.516, 0.7: 0.377, 0.8: 0.391, 0.9: 0.412, 1.0: 0.425, 1.1: 0.456, 1.2: 0.502, 1.3: 0.549, 1.4: 0.601, 1.5: 0.697 deg.

## Move duration

RL: T_move = 8.50 s (fixed by the task), last significant acceleration at 8.39 s. Matched unshaped reference 3.42 s; ZV-shaped 5.87 s; ZVD-shaped 8.33 s.
