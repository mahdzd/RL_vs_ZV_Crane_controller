# Phase 2 summary: which factor explains the v6 failures?

Status 2026-12-03, end of the pre-registered Phase 2 plan (D-042, D-043). All counts are
deterministic primary successes of the **final** models on the nominal env (D-034: |e_x| <=
0.02 m, |v_b| <= 0.05 m/s, residual <= 0.5 deg, **E <= 1.2 E_ZV**; 1.1 E_ZV is only the v10.1
training reference). Stopped seeds count as failures. Sources: `z_matrix_ppo_all10.md`,
`z_matrix_sac_all10.md`, `sensitivity_p2_*.md`, `intervention_log.md`.

## Main table

| Learner | Arm | Reward | Change | Seeds | Final det. success | Best ckpt | Stochastic | Watchdog stops |
|---|---|---|---|---|---|---|---|---|
| PPO 2M | Z4 | v6 | control | 10 | 1/10 | 2/10 | 2 % | - |
| PPO | Z3 | v6 | + position shaping | 5 | 0/5 | 0/5 | 0 % | 5 chatter (arm failed) |
| PPO | Z1 | v10.1 | log-space reward | 5 | 0/5 | 0/5 | 9 % | - |
| PPO | **Z2** | v10.1 | **+ position shaping** | 10 | **6/10** | 6/10 | 25 % | - |
| PPO | N | v6 | + log_std anneal | 5 | 1/5 | 1/5 | 0 % | 1 parked |
| SAC 1M | S4 | v6 | control | 10 | 3/10 | 7/10 | 21 % | 2 parked |
| SAC | S3 | v6 | + position shaping | 5 | 3/5 | 4/5 | 40 % | - |
| SAC | S1 | v10.1 | log-space reward | 5 | 0/5 | 0/5 | 0 % | 3 parked |
| SAC | **SN** | v6 | **+ target-entropy anneal** | 10 | **6/10** | **9/10** | **60 %** | - |
| ref. | ZV | - | - | - | 0.071 deg, 1.00 x | | | |
| ref. | ZVD | - | - | - | 0.026 deg, 0.92 x | | | |

ZV-comparable finals (residual <= 0.142 deg): SAC S4 s0 (0.075 deg), S4 s1 (0.048 deg, 0.97 x),
S3 s1, SN s0 (0.057 deg), SN s1 (0.062 deg, 0.94 x), SN s7 (0.079 deg), SN s9 (0.035 deg,
1.01 x). SN's other non-successes are near misses: s2, s5, s8 stop 2.8-2.9 cm short (tolerance
2 cm) with 0.07-0.23 deg. SAC training length: 500k checkpoints S4 4/10, SN 5/10 vs 1M SN 6/10
(best checkpoints 9/10).

## Comparisons (counts; 1-2 seeds "suggestive", >= 3 "clear")

- **Reward alone (v10.1):** no effect or worse under both learners (PPO Z1 vs Z4: 0 vs 0/5;
  SAC S1 vs S4: 0 vs 2/5 on seeds 0-4, with 3 S1 seeds parked).
- **Shaping alone (v6 + Phi_x):** harmful for PPO (all 5 Z3 seeds chattered), neutral to
  positive for SAC (S3 3/5 vs S4 2/5 on seeds 0-4, suggestive).
- **Reward + shaping (PPO Z2):** clear improvement, 6/10 vs 1/10 for the control.
- **Exploration annealing:** suggestive for PPO (N 1/5 vs Z4 0/5 on seeds 0-4), clear for SAC on
  10 seeds (SN 6/10 vs S4 3/10; best checkpoints 9/10 vs 7/10; stochastic 60 % vs 21 %).

## Robustness to cable length (L 0.7-1.3 x, deterministic)

ZV worst residual 1.60 deg, ZVD 1.80, OC+LQR 1.68. Successful agents: PPO Z4 s6 0.37 deg (all
L), Z2 seeds 0.42-1.93 deg; SAC S4 s1, SN s1, SN s3 0.32-0.43 deg with success at all 7 lengths;
most other SAC seeds stay below 0.5 deg for L >= 0.8 x but break at L = 0.7 x (e.g. SN s0
31.8 deg, S4 s7 rail failure). The robustness comes mostly from feedback (open-loop replays of
the same commands are worse).

## Paragraph for the report

The v6 failures were not caused by the reward's shape. A log-space terminal reward (v10.1)
alone did not help either learner (PPO 0/5, SAC 0/5, with parking), and dense position shaping
alone made all five PPO seeds chatter. What mattered was **how the agent explores and settles**:
lowering the exploration noise late in training turned SAC from 3/10 into 6/10 deterministic
successes (9/10 for the best checkpoints, 60 % of stochastic test episodes), and for PPO the
combination of the log-space reward with position shaping raised the success count from 1/10
to 6/10. The best agents (SAC SN s1, S4 s1, SN s9) reach the target within a few millimetres
with 0.035-0.062 deg residual swing (ZV: 0.071 deg) at 0.94-1.01 x the ZV energy, and some of
them keep the swing below 0.5 deg over a +-30 % cable-length error where ZV reaches 1.6 deg.
Seed-to-seed variance remains large (parking or 3 cm near misses in the remaining seeds), and
every agent still uses ~30 % more energy than the optimal-control front (~0.74 x E_ZV).
