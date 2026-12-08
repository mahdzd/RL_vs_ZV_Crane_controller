# Impulse analysis: T1 trolley-only s2 (failing control)

L = 6.000 m, omega = 1.2787 rad/s, T_d = 4.9139 s, zeta = 0.005; signal = vel; T_move = 8.50 s, brake impulse +0.0013 m/s.

- Residual sway: sim (nonlinear, max |theta| in the hold) **2.614 deg**, linear phasor 2.618 deg (|P(T_end)| = 0.3702 m/s).
- theta_lin vs sim: max error 0.0031 deg (0.12 % of the peak 2.61 deg).

## Lumps

| # | sign | area [m/s] | centroid [s] | start-end [s] | width [T_d] | phase [deg] |
|---|---|---|---|---|---|---|
| 0 | + | +0.3986 | 0.612 | 0.00-1.58 | 0.322 | 45 |
| 1 | + | +0.2498 | 2.595 | 1.88-3.39 | 0.307 | 190 |
| 2 | + | +0.0489 | 4.744 | 4.47-5.00 | 0.108 | 348 |
| 3 | - | -0.5104 | 6.540 | 5.30-7.73 | 0.493 | 119 |
| 4 | - | -0.2409 | 8.207 | 7.81-8.50 | 0.141 | 241 |

Spacing in T_d (ZV: 0.5): consecutive 0.404, 0.437, 0.366, 0.339; accel 0.404, 0.437; decel 0.339.
|sum area exp(s t_c)| incl. brake = 0.4645 m/s vs |P(T_end)| = 0.3702 m/s.

## Equivalent shaper (NNLS deconvolution)

Reference: bang-coast-bang, D = 3.996 m, peak speed 1.475 m/s (move's peak 0.757 m/s), a_max = 3.482 m/s^2 (both chosen by the parsimony rule), T_ref = 3.14 s; raw gain sum c = 1.054.

| impulse | A_i | t_i [s] | t_i/T_d |
|---|---|---|---|
| 0 | 0.174 | 0.000 | 0.000 |
| 1 | 0.100 | 0.423 | 0.086 |
| 2 | 0.063 | 0.860 | 0.175 |
| 3 | 0.254 | 2.681 | 0.546 |
| 4 | 0.065 | 3.099 | 0.631 |
| 5 | 0.041 | 3.660 | 0.745 |
| 6 | 0.110 | 4.554 | 0.927 |
| 7 | 0.194 | 5.389 | 1.097 |

Fit R^2 = 0.985 (4 impulses with A >= 0.1, effective number 1/sum A^2 = 6.09). Fixed shapers on the same reference: ZV [0.5, 0.5] at [0, 0.5] T_d: R^2 = -5.946; ZVD [0.25, 0.5, 0.25] at [0, 0.5, 1] T_d: R^2 = -3.070.

## Insensitivity (L'/L range with residual <= 0.5 deg | <= 5 % of the unshaped peak = 1.126 deg)

| curve | range (fixed) | width | range (5 %) | width |
|---|---|---|---|---|
| RL / signal | nan-nan | 0.00 | nan-nan | 0.00 |
| unshaped ref | nan-nan | 0.00 | nan-nan | 0.00 |
| ZV-shaped ref | 0.98-1.03 | 0.05 | 0.94-1.07 | 0.13 |
| ZVD-shaped ref | 0.83-1.24 | 0.41 | 0.77-1.42 | 0.65 |
| closed loop (sim) | nan-nan | 0.00 | nan-nan | 0.00 |

Closed loop (policy in the sim at each L'): 0.5: 2.245, 0.6: 2.733, 0.7: 2.833, 0.8: 2.829, 0.9: 2.685, 1.0: 2.614, 1.1: 2.596, 1.2: 2.627, 1.3: 2.689, 1.4: 2.632, 1.5: 2.467 deg.

## Move duration

RL: T_move = 8.50 s (fixed by the task), last significant acceleration at 8.50 s. Matched unshaped reference 3.14 s; ZV-shaped 5.60 s; ZVD-shaped 8.05 s.
