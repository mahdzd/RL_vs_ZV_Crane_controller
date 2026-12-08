# Phase 1 summary (2026-12-01)

All numbers: final models, nominal env, from `scripts/phase1.py` (details in the files named).
**Primary success** = pos <= 0.02 m, brake speed <= 0.05 m/s, residual <= 0.5 deg **and**
E <= 1.2 E_ZV (D-034); `zv_comparable` additionally needs residual <= 0.142 deg.

## 1. Deterministic vs stochastic (`rescore_v6.md`, `rescore_openloop_v7.md`)

| Group | Deterministic success | zv_comparable | Stochastic success (20/seed) |
|---|---|---|---|
| PPO v6 (3 seeds) | 1/3 | 1/3 (s1: 0.077 deg, 1.19 E_ZV) | 0/60 |
| SAC v6 (5) | 1/5 (s3: 0.36 deg, 1.10 E_ZV) | 0/5 | 20/100 |
| TD3 v6 (5) | 0/5 | 0/5 | 0/100 |
| DDPG v6 (3) | 0/3 | 0/3 | 0/60 |
| SAC open loop v6 (3) | 0/3 | 0/3 | 0/60 |
| PPO v7 (3) / SAC v7 (3) | 0/3 / 0/3 | 0 | 0/60 / 0/60 |
| ZV / ZVD | yes / yes | yes / yes | - |

The energy condition matters: SAC's stochastic successes drop from 60/100 (loose) to 20/100,
because seeds 0 and 3 succeed at 1.24-1.65 x E_ZV.

## 2. Dither verdict (`dither_v6.md`, `dither_noise_sweep_v6.png`)

**Rejected.** The plant has no stiction (tanh Coulomb, audit A7), and switching Coulomb friction
off does not fix any deterministic miss (it makes PPO s1 worse: 0.005 -> 0.10 m). The near
misses are 2-5 cm **overshoots** (SAC s0, s1, PPO s0); mean-zero action noise shortens the travel
by 1-3 cm, which is why noisier policies succeed more often on the loose definition. The
improvement is a bias of the noisy average action, not dither through friction.

## 3. Shape vs damp, per agent (`shaping_v6.md`, `shaping_openloop.md`, `spectrum_v6.png`, `feedback_gains_v6.png`)

| Agent | Notch at omega_n, V(omega_n) (ZV 0.0095, ZVD 0.0009) | Mean \|du/dtheta\| [V/rad] | 2 deg initial swing: agent / own replay / ZV |
|---|---|---|---|
| PPO v6 s1 | **0.0021** (notch) | 77 | **0.09** / 0.44 / 1.77 deg |
| SAC v6 s3 | 0.0194 (notch) | 153 | 1.94 (drives 4.4 m short: out-of-distribution) / 0.70 / 1.77 |
| SAC v6 s2 | **0.0034** (notch) | 116 | **0.01** / 0.47 / 1.77 |
| SAC open loop s0 | 0.29 (**no notch**) | 0 (no state) | 9.4 / 9.4 / 1.77 |

**Closed-loop agents do both:** their nominal command has a ZV-like notch at omega_n *and* they
use strong swing feedback, which rejects disturbances that ZV/ZVD (and their own open-loop
replays) cannot. **The open-loop agent did not learn shaping** in 500k steps (8.8-28.8 deg
residual), so in this setup the notch emerges together with feedback, not as a pure
feedforward solution.

## 4. Robustness ranking (`sensitivity_v6.md`, `sensitivity_L_v6.png`; with OC+LQR in `../oc/`)

Worst residual over L / L_nom in 0.7-1.3 (deterministic):

| Controller | Worst residual | Primary successes (of 7) |
|---|---|---|
| SAC v6 s2 | **0.27 deg** | 0 (5 cm short everywhere) |
| PPO v6 s1 | 0.34 deg | 4 |
| SAC v6 s3 | 0.44 deg | 7 |
| SAC s3 / PPO s1 / SAC s2 open-loop replays | 0.66 / 0.97 / 1.21 deg | 5 / 4 / 0 |
| ZV | 1.60 deg | 3 |
| OC+LQR (Phase 2) | 1.68 deg | 5 |
| ZVD | 1.80 deg | 4 |

The replays show that most of the agents' robustness comes from feedback, not from the command.
Payload mass and Coulomb friction +-20 % barely matter for anyone: worst residuals PPO s1
0.11, SAC s2 0.12, SAC s3 0.37, ZV 0.09, ZVD 0.03, OC+LQR 0.026 deg. The cable length (i.e. the
frequency) is the parameter that separates feedback from feedforward.
