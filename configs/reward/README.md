# Reward configs

The reward is implemented in **one file**, `src/crane_rl/envs/rewards.py`, and configured by the
YAML files in this folder. No other file does reward arithmetic.

| File | Use |
|---|---|
| `env_default.yaml` | the env spec's default reward (regression test; gamma 0.99, no clip) |
| `shared_v1.yaml` | **the reward used by every algorithm (PPO, SAC, TD3, DDPG)**; identical to `ppo_v1.yaml` |
| `shared_v1_tight.yaml` | shared_v1 with energy budget 1.0 x E_ZV |
| `ppo_v1.yaml` | original name of shared_v1 (kept so older run dirs stay valid) |
| `ppo_v1_loose.yaml` / `ppo_v1_tight.yaml` | budget factor 2.0 / 1.0 |
| `ppo_v1_sway.yaml` | + in-motion sway penalty (ablation only) |

Changing `shared_v1.yaml` changes the objective of **all** algorithms: retrain all of them before
comparing. Every run stores `reward_hash` in `meta.json`; results tables group by it, so two
reward versions never end up in one row. Never tune the reward for one algorithm only.

## How to edit the reward
- **Change weights / budget / clip / residual metric:** copy `shared_v1.yaml` to a new name
  (e.g. `shared_v2.yaml`), edit numbers, train with
  `--reward-config configs/reward/shared_v2.yaml`. No code change. Quick one-off:
  `--set reward.weights.residual=2.0`.
- **Change what a term computes:** edit the term's function in `src/crane_rl/envs/rewards.py`
  (each term is one decorated function, e.g. `@terminal_term("residual") def _residual(ctx, rf)`).
- **Add a new term:** add one decorated function in `rewards.py`, add its key with weight 0 to
  every YAML in this folder (the loader requires every registered term to have an explicit
  weight, so nothing changes silently), add a unit test in `tests/test_rewards.py`.
- **Add a different reward form:** subclass `RewardFunction` in `rewards.py`, register it with
  `@reward_form("my_form")`, set `form: my_form` in a reward YAML.

## Format
```yaml
form: terminal_hinge
residual_metric: max          # max | rms | amp_lin (hold-phase residual used by residual terms)
residual_floor_deg: 0.01      # residual_log = -log10(1 + theta_res / floor)
sway_scale_deg: 5.0           # sway = -(theta / scale)^2 * dt / T_move
weights: {pos, vel, residual, residual_log, success, fail, energy_linear,      # terminal
          step_energy, action_rate, sway, saturation, progress}            # per step
clip: {pos: 200.0, vel: 20.0, residual: 20.0}   # bound on |unweighted term|; missing = no clip
energy_budget: {mode: relative_to_zv, factor: 1.2, lambda: 10.0}   # hinge weight = lambda
gamma: 0.998                  # must equal the algorithm's gamma when progress != 0
```
Precedence: env YAML `reward:` block -> `--reward-config` file (replaces the block) -> `--set
reward.…=…`. Unknown keys raise `ValueError`. A file may start with `base: other.yaml`.
