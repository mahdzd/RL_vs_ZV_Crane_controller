# Phase 0 audit (2026-12-01)

Read-only audit of the code as it is at commit `785571d` (plus result commits). Paths are
relative to the repo root. Nominal config: `configs/env/crane_nominal.yaml`; reward used by
the v6 runs: `configs/reward/shared_v6.yaml`.

## Flags against the stated assumptions

| Assumption | Holds? | Evidence |
|---|---|---|
| Control period = 5 ms | **NO.** The agent acts every **50 ms** (10 physics substeps of 5 ms, zero-order hold); 170 decisions per episode. This is frozen protocol P-3 (D-003). | `configs/env/crane_nominal.yaml:23-24`, `src/crane_rl/config.py:103-104`, `src/crane_rl/envs/crane_env.py:213` |
| Time-to-go and energy used are in the observation | **Yes** (`tau_rem` = time-to-go / T, `energy_frac` = E_used / E_budget). Not normalized by VecNormalize: the env scales with fixed constants. | `src/crane_rl/envs/observations.py:72, 84`; `src/crane_rl/training/factory.py:3` |
| End at 8.5 s returns `terminated` | **Yes**: `terminated=True`, `truncated` is always False; a crash also returns `terminated=True`. | `src/crane_rl/envs/crane_env.py:231-232, 264` |

## A1-A10

| # | Answer | Where |
|---|---|---|
| A1 | dt_phys = 5 ms (RK4). **Control period 50 ms**, ZOH over 10 substeps. T_move = ceil_50ms(T_base 6.0 + T_d/2 2.457) = **8.50 s -> 170 decisions per episode**. After the last decision the 10 s hold is simulated inside the same `step`. | `configs/env/crane_nominal.yaml:23-24`; `src/crane_rl/config.py:618-630`; `src/crane_rl/envs/crane_env.py:203-264` |
| A2 | **PPO**: gamma 0.998, GAE lambda 0.95, n_envs 8 (subproc), n_steps 1024 (8,192 per update), batch 512, 10 epochs, lr 3e-4 linear to 0, clip 0.2, target_kl 0.03, ent_coef 0, log_std_init -1, 64x64 tanh, ortho init. **SAC**: gamma 0.998, n_envs 1, lr 3e-4, buffer 1e6, learning_starts 10k, batch 256, tau 0.005, train_freq 1, gradient_steps 1, ent_coef auto, target_entropy auto (= -1), use_sde false, 256x256 ReLU. **TD3**: gamma 0.998, lr 1e-3, batch 256, policy_delay 2, target noise 0.2 (clip 0.5), action noise N(0, 0.1^2), 256x256. **DDPG**: gamma 0.998, lr 1e-3, batch 256, N(0, 0.1^2), 256x256. All: reward `shared_v6`. | `configs/train/ppo_baseline.yaml:8-32`; `configs/train/sac_baseline.yaml:12-27`; `configs/train/td3_baseline.yaml:13-25`; `configs/train/ddpg_baseline.yaml:12-22` |
| A3 | Full mode, 8 values, float32, clipped to +-10: `[x/4, xdot/1, theta/0.1, thetadot/0.15, (x_target - x)/D, tau_rem, E_used/E_budget, u_prev]` (scales in m, m/s, rad, rad/s). Time-to-go: yes (`tau_rem`). Energy used: yes. **No VecNormalize** (obs or reward; `normalize_reward` exists, default false). Open-loop mode: `[tau_elapsed]` only. | `src/crane_rl/envs/observations.py:72-90`; `configs/env/crane_nominal.yaml:39-44`; `src/crane_rl/training/factory.py:3-4, 74` |
| A4 | Episode end (k = 170): `terminated=True`, `truncated=False`. Rail crash / swing > 30 deg / NaN: `terminated=True` immediately (early), `truncated=False`. Off-policy replay buffers therefore store done = 1 at both (tested). | `src/crane_rl/envs/crane_env.py:228-232, 264` |
| A5 | Residual = **max \|theta\| over the 10 s hold** (not a fit); trolley locked instantly (`brake_transition`: thetadot += xdot cos(theta)/l), then fixed-pivot pendulum simulated at 5 ms. RMS and a linear-amplitude fit are also computed but not used for success. **Hold energy = 0**: V = i = 0 during the hold; E is the move-phase energy only. | `src/crane_rl/envs/crane_env.py:289-302`; `src/crane_rl/evaluation/metrics.py:30-32, 69-72`; `src/crane_rl/dynamics/plant.py:88-96` |
| A6 | v6: r_T = 10 c(e_x) c(v_b) c(theta_res) exp(-1 * max(0, E/E_budget - 1)), with c(e) = 0.5 exp(-\|e\|/tol) + 0.5 exp(-\|e\|/(far tol)), tol = 0.02 m / 0.05 m/s / 0.5 deg, far = 50 / 10 / 10. c > 0 always (never exactly 0; first term underflows to ~0 far away). **c(pos) at 2.25 m = 0.5 e^-112.5 + 0.5 e^-2.25 = 0.053.** Example: PPO R6 s2 (stuck 2.25 m short, 0.011 m/s, 0.165 deg) gets r_T ~ 10 x 0.053 x 0.890 x 0.843 = 0.40 vs ~8 for ZV. Failure: -1. No per-step terms. | `src/crane_rl/envs/rewards.py:209-226`; `configs/reward/shared_v6.yaml` |
| A7 | Viscous b = 5 N s/m + Coulomb F_c = 5 N smoothed as F_c tanh(xdot / 0.01 m/s). **No stiction / breakaway force**: friction is 0 at zero speed, so any non-zero motor force moves the trolley. Near zero speed the tanh acts as a very stiff viscous term (F_c/eps = 500 N s/m). Evaluated inside the RK4 right-hand side at every 5 ms substep (no event handling). | `src/crane_rl/dynamics/plant.py:28-33, 57`; `src/crane_rl/dynamics/integrators.py:87-98` |
| A8 | `test_policies.py`: per policy **1 deterministic episode** + 20 stochastic episodes (seeds 30000-30019; PPO/SAC sample from the policy, TD3/DDPG add N(0, 0.1^2)). The nominal env is deterministic: fixed initial state [0, 0, 0, 0], randomization and sensor noise off, so every deterministic episode is identical. Noise sweep: sigma 0 / 0.05 / 0.1 absolute (10 episodes each). | `scripts/test_policies.py:53-76, 121-130`; `src/crane_rl/envs/crane_env.py:166-167` |
| A9 | l = 6.0 m, omega_n = 1.2787 rad/s, zeta = 0.005, T_n = 4.9138 s, T_d = 4.9139 s; motor inductance neglected (**electrical time constant 0**, quasi-static current); V_max 24 V, i_max 12 A (F_max = k_F i_max = 120 N, k_F = 10 N/A); move distance D = 4 m (x0 0 -> x_target 4); rails [-1, 5] m. | `configs/env/crane_nominal.yaml:3-20, 26-27, 49-52`; `src/crane_rl/dynamics/motor.py:3-6` |
| A10 | `torch.set_num_threads(1)` in the trainer (`--threads` default 1) and in every SubprocVecEnv worker. PPO: ~2,100-3,600 env steps/s (8 envs, one run alone; e.g. 3,594 steps/s for ppo_v3_2m). SAC: ~50-70 steps/s alone after warm-up, ~30 steps/s with 13-19 runs sharing the CPU (5.4 h for 500k). TD3/DDPG ~45 steps/s shared (3.6-4.0 h for 500k). CPU only (torch 2.15+cpu; no CUDA build installed in the venv). | `src/crane_rl/training/train_agent.py:75`; `src/crane_rl/training/factory.py:25`; the run log (2026-11-28/29 and 2026-12-01 entries) |

## Other notes for later phases

- Changing the control period (Phase 2.1 / 3.1) changes frozen protocol P-3; it will be
  recorded as a new D-xxx and done behind a flag so 50 ms runs still reproduce.
- The venv has torch **CPU-only**, so the Phase 3.3 cuda-vs-cpu benchmark needs a CUDA torch
  install first (a new download, ~2.5 GB); I will ask before installing.
- The success definition in the code is `success_loose` (no energy condition). The new
  primary `success` (with E <= 1.2 E_ZV = 70.92 J) will be computed in the Phase 1 metrics
  module without changing the env's own flag.
- The full v6 evaluation finished at 16:33 (`runs/20261201-163329_eval_v6_algos`); open-loop
  SAC v6 and SAC v7 are still training and are not touched.
