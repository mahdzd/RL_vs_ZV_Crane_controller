# Train configs

All hyperparameters are **untuned starting points** (literature defaults adapted to this env).
Every algorithm uses `configs/reward/shared_v1.yaml` and gamma = 0.998.

| File | Algo | Key hyperparameters | Steps | Notes |
|---|---|---|---|---|
| `ppo_baseline.yaml` | PPO | lr 3e-4 linear decay, n_steps 1024 x 8 envs, batch 512, 10 epochs, clip 0.2, target_kl 0.03, log_std_init -1, 64x64 tanh | 2M | main PPO setting (E1-E6, A1, C1) |
| `sac_baseline.yaml` | SAC | lr 3e-4, buffer 1M, learning_starts 10k, batch 256, tau 0.005, auto entropy, 256x256 ReLU | 500k | 1 env per run |
| `td3_baseline.yaml` | TD3 | lr 1e-3, policy_delay 2, target noise 0.2 (clip 0.5), action noise N(0, 0.1^2), 256x256 ReLU | 500k | 1 env per run |
| `ddpg_baseline.yaml` | DDPG | lr 1e-3, single critic, action noise N(0, 0.1^2), 256x256 ReLU | 500k | 1 env per run |
| `ppo_default.yaml` | - | old placeholder from the env phase | - | not used; kept for history |
| `experiments.yaml` | - | run matrix (E1-E6, A1, O1-O5, C1) for `scripts/run_matrix.py` | - | |

Format: top-level run settings (`algo`, `policy`, `env_config`, `reward_config`,
`env_overrides`, `n_envs`, `vec`, `total_timesteps`, `seed`, `device`), exactly one algorithm
block named after `algo` (passed to the SB3 constructor; PPO also takes `lr_schedule`),
`policy_kwargs` (`activation_fn` as a string), `eval: {every_steps, n_episodes,
eval_seed_base}`, `checkpoint_every_steps`, `log` (stdout / csv / tensorboard), and optionally
`action_noise: {type: normal|ou, sigma, theta}` (TD3/DDPG only), `normalize_reward`,
`curriculum: {type: budget, factors: [...], switch_at: [...]}`.

`--set` routing in `scripts/train.py`: keys starting with `plant.`, `motor.`, `sim.`, `task.`,
`obs.`, `action.`, `reward.`, `failure.`, `randomization.` go to the env/reward config; all
other keys (`ppo.ent_coef=0.005`, `n_envs=2`, `eval.every_steps=10000`, ...) to the train config.
Validation rejects unknown keys, `n_steps * n_envs` not divisible by `batch_size` (PPO),
`learning_starts >= total_timesteps`, action noise for PPO/SAC, and `reward.gamma != gamma` when
the potential-based progress term is on.
