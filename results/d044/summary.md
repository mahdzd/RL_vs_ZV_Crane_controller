# D-044 results: what makes the learned command ZV-like? (2026-12-05)

Sources: `results/phase2/z_matrix_d044.md` (all 22 runs; deterministic + 20 stochastic episodes,
nominal plant, stopped seeds = failures), `results/d044/zvlike_d044.md` (ZV-likeness features),
`notch_d044_key.png`, `voltage_d044_key.png`, GIFs `figures/d044/T3_s*_vs_zv.gif`.
Exploratory (3 seeds per arm, 1 for PV11).

## Success (D-034 primary, final models)

| Arm | Change vs SN (v6 + target-entropy anneal) | Det. success | Stochastic | Stops |
|---|---|---|---|---|
| T3 | + potential-based swing shaping (A_ref 5 deg) | **2/3** (s1 0.9 cm / 0.42 deg / 0.93 x; s2 0.1 cm / 0.36 deg / 0.95 x) | **67 %** | s0 parked |
| T4 | v6 x transit-swing factor | 0/3 (s0 12 cm / 1.25 deg; s2 0.8 cm / 1.06 deg) | 0 % | s1 parked (manual) |
| T1 | trolley-only observation | 0/3 (on target, 2.6-5.0 deg) | 0 % | s1 parked |
| T2 | T1 + L uniform 4.8-7.2 m | 0/3 (on target, 3.6-4.6 deg) | 0 % | s2 parked |
| T2o | T2 + oracle omega_n | 0/3 (on target, 2.1-4.4 deg) | 0 % | s2 entropy collapse |
| T5 | T1 + smoothness factor | 0/3 | 0 % | all 3 (chatter 2, parked 1) |
| PPO P1 | Z2 + trolley-only | 0/3 (s0 7 cm / 1.6 deg; s1, s2 parked, completed) | 0 % | - |
| PPO PV11 | reward v11 (band excitation) | 0/1 (1.5 cm / 1.30 deg / 0.77 x) | 0 % | - |
| ref. SN (Phase 2) | - | 6/10 | 60 % | - |

## ZV-likeness (deterministic final models)

| Controller | Residual | corr(V, ZV) | X(omega_n) | 0.5 deg band | Peak transit swing | L 0.8 x: closed / replay |
|---|---|---|---|---|---|---|
| ZV | 0.071 | 1.00 | 0.021 | 0.105 | 2.8 deg | 0.58 / 0.42 |
| ZVD | 0.026 | 0.97 | 0.002 | 0.195 | 2.8 deg | 0.61 / 0.59 |
| T3 s1 | 0.425 | 0.76 | 0.075 | 0.095 | 3.7 deg | 0.39 / 0.34 |
| T3 s2 | 0.362 | 0.74 | 0.065 | 0.080 | 3.8 deg | 0.53 / 0.14 |
| SN s9 (Phase 2) | 0.035 | 0.65 | 0.009 | 0.085 | 4.4 deg | 0.15 / 0.15 |
| T1 s2 (trolley-only) | 2.61 | 0.92 | 0.44 | 0 | 2.5 deg | 2.83 / 2.54 |
| T4 s0 (transit) | 1.25 | 0.91 | 0.23 | 0 (notch at 0.83 omega_n) | 2.8 deg | 1.15 / 1.13 |
| PV11 (v11) | 1.30 | 0.81 | 0.22 | 0 (notch at 0.83 omega_n) | 3.4 deg | 1.35 / 1.04 |

## Findings

1. **Swing shaping is the only change that helped** (2/3, 67 % stochastic vs SN 60 %): a dense,
   policy-invariant signal on the swing energy during the move. Both successes place a real notch
   at omega_n (0.065-0.075, 0.5 deg band 0.08-0.095 x omega_n, close to ZV's 0.105), and their
   behaviour survives open-loop replay (replay residual equal or lower at L 0.8 x), so the
   swing cancellation is in the feedforward command, i.e. shaping, not feedback.
2. **Hiding the swing (trolley-only) does not make shaping emerge.** All trolley-only SAC/PPO
   agents learn the move (on target within 2 cm) and a smooth voltage that correlates *more* with
   ZV (0.88-0.92) than the successful agents do, but they never find the notch (X(omega_n)
   0.37-0.79): without theta the terminal reward alone gives too little signal about the swing.
   Randomizing L (T2) and giving omega_n (T2o) did not change that.
3. **Transit-swing factor (T4) and band-excitation reward (v11) produce a notch, but at the
   wrong frequency (~0.83 omega_n)**, leaving 1.0-1.3 deg. Both lower the transit peak to the ZV
   level (2.8-3.4 deg) and v11 is the cheapest (0.77 x E_ZV), so the agents trade swing during
   the move against residual; the notch is mistuned, not absent.
4. **Smoothness penalty (T5) failed** (all seeds chattered or parked): the penalty acts only at
   the terminal step, so it does not discourage switching during learning.
5. **Voltage shape:** every agent front-loads the command (a short pulse at t ~ 0.5 s, then a
   slow decay), unlike ZV's two-step ramp; a correlation of 0.7-0.9 with ZV comes from the
   overall accelerate-coast-brake shape, not from the impulse timing.

**Amendment 2026-12-05 (D-049):** finding 1's "feedforward shaping, not feedback" is withdrawn.
Open-loop replay at nominal is identical by construction (deterministic env); the mechanism
report shows T3 agents also use strong swing feedback (mean |du/dtheta| 148-397 V/rad), their
notch is shallow (predicted R(omega_n) 0.47-0.52 deg), and their 0.36-0.43 deg residual is
swing left at T_move, not the brake kick. See `results/final/mechanism.md`.
