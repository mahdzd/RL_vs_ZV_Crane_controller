# Checkpoints

Final (and best-by-eval) models of reported runs, with the resolved env + reward config, train
config, meta.json and evaluation logs. Added by `scripts/save_checkpoint.py`; one row per
checkpoint below and in `results/checkpoint_log.csv`. Load with
`crane_rl.training.algos.load_model("checkpoints/<run-id>")` (the algorithm is read from
`meta.json`), or pass the folder to `evaluate.py`, `test_policies.py` or `animate.py` like a run
dir. `det_*` = deterministic final evaluation; `test` = stochastic test episodes.

| saved | run | algo | steps | reward | det. success / residual / E/E_ZV / pos err | test successes / failures | note |
|---|---|---|---|---|---|---|---|
| 2026-11-28 | `20261128-230907_ppo_v2w_1m_s0` | ppo | 1,007,616 | `configs/reward/shared_v2.yaml` (step_energy=0.5 action_rate=0.01 sway=0.001 saturation=0.01 pos=1 vel=1 residual=3 residual_log=0.5 success=10 fail=500 lambda=1 budget=1.2) | False / 0.195 deg / 1.47 / 0.151 m | 2/20 / 0 | first v2 policy that reaches the target without failures; 2/20 test successes, stops 0.15 m short (deterministic) |
| 2026-11-28 | `20261128-231940_ppo_v3_2m_s0` | ppo | 2,007,040 | `configs/reward/shared_v3.yaml` (step_energy=0.5 action_rate=0.01 sway=0.001 saturation=0.01 pos=3 vel=1 residual=3 residual_log=0.5 success=10 fail=800 lambda=1 budget=1.2) | False / 0.083 deg / 1.00 / 0.455 m | 5/20 / 0 | shared_v3, 2M: deterministic residual 0.083 deg at 1.005x ZV energy but stops 0.45 m short; 5/20 stochastic test successes, 0 failures |
| 2026-11-29 | `20261129-004740_R6_ppo_full_v6_s0` | ppo | 2,007,040 | `configs/reward/shared_v6.yaml` (closeness=10 fail=1 lambda=0 budget=1.2) | False / 0.146 deg / 1.14 / 0.045 m | 11/20 / 0 | shared_v6 (closeness), R6 seed 0 of 0-2 |
| 2026-11-29 | `20261129-004740_R6_ppo_full_v6_s1` | ppo | 2,007,040 | `configs/reward/shared_v6.yaml` (closeness=10 fail=1 lambda=0 budget=1.2) | True / 0.077 deg / 1.19 / 0.005 m | 12/20 / 0 | shared_v6 (closeness), R6 seed 1 of 0-2 |
| 2026-11-29 | `20261129-004740_R6_ppo_full_v6_s2` | ppo | 2,007,040 | `configs/reward/shared_v6.yaml` (closeness=10 fail=1 lambda=0 budget=1.2) | False / 0.165 deg / 0.30 / 2.249 m | 0/20 / 0 | shared_v6 (closeness), R6 seed 2 of 0-2 |
| 2026-12-07 | `20261202-191341_P2-SN_sac_s1` | sac | 1,000,000 | `configs/reward/shared_v6.yaml` (closeness=10 fail=1 lambda=0 budget=1.2) | True / 0.062 deg / 0.94 / 0.002 m | - | demo agent (run_agent_demo.py) |
| 2026-12-07 | `20261203-135911_P2-SN_sac_s9` | sac | 1,000,000 | `configs/reward/shared_v6.yaml` (closeness=10 fail=1 lambda=0 budget=1.2) | True / 0.035 deg / 1.01 / 0.003 m | - | demo agent (run_agent_demo.py) |
| 2026-12-07 | `20261205-135752_T3_sac_sn_swingshaping_s5` | sac | 1,000,000 | `configs/reward/shared_v6.yaml` (closeness=10 fail=1 lambda=0 budget=1.2) | True / 0.043 deg / 1.09 / 0.005 m | - | demo agent (run_agent_demo.py) |
| 2026-12-07 | `20261205-135752_T3_sac_sn_swingshaping_s8` | sac | 1,000,000 | `configs/reward/shared_v6.yaml` (closeness=10 fail=1 lambda=0 budget=1.2) | True / 0.099 deg / 1.17 / 0.003 m | - | demo agent (run_agent_demo.py) |
| 2026-12-07 | `20261203-074400_P2-Z2_ppo_s8` | ppo | 2,007,040 | `configs/reward/shared_v10_1.yaml` (fail=1 lambda=0 budget=1.2) | True / 0.226 deg / 0.96 / 0.013 m | - | demo agent (run_agent_demo.py) |
| 2026-12-07 | `20261207-033610_ROC_ppo_residual_oc_randl_s3` | ppo | 2,007,040 | `configs/reward/shared_v10_1.yaml` (fail=1 lambda=0 budget=1.2) | True / 0.090 deg / 0.79 / 0.007 m | - | demo agent (run_agent_demo.py) |
| 2026-12-07 | `20261204-204518_T1_sac_sn_trolley_s2` | sac | 1,000,000 | `configs/reward/shared_v6.yaml` (closeness=10 fail=1 lambda=0 budget=1.2) | False / 2.614 deg / 0.78 / 0.004 m | - | demo agent (run_agent_demo.py) |

The seven "demo agent" folders (2026-12-07) keep only `final_model.zip` (no `best_model.zip`) to stay small; they are the agents `scripts/run_agent_demo.py` loads.
