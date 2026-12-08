# Crane RL: energy-aware rest-to-rest crane motion vs. ZV input shaping

Can a PPO agent, given only a task reward and an energy budget, learn a rest-to-rest trolley
motion for an overhead crane whose **residual payload swing and energy use are comparable to a
classical ZV input shaper**, under the **same motor model, the same move duration and the same
energy definition**? Robustness to unknown cable length is the second question.

This repository contains the simulation environment (Gymnasium), the DC-motor and energy model,
the classical unshaped / ZV / ZVD baselines run through the same environment, evaluation metrics
and plotting, and a training / evaluation pipeline that compares **PPO, SAC, TD3 and DDPG**
(Stable-Baselines3) against the unshaped / ZV / ZVD baselines under one shared reward, discount,
energy budget, move duration, evaluation seeds and metric set. The IEEE-format report is in
`report/`.

## Quick start

```bash
python -m venv .venv
# PowerShell:  .venv\Scripts\Activate.ps1
# bash (Linux/macOS):  source .venv/bin/activate
# Git Bash (Windows):  source .venv/Scripts/activate
pip install -r requirements.txt      # runtime + training deps (SB3, torch); or requirements-lock.txt for exact versions
pip install -e .
pytest                                # ~1 min, 233 tests
python scripts/run_agent_demo.py --agent sac_sn_s9   # demo: best agent vs ZV, writes outputs/sac_sn_s9.gif
```

## Repository layout

```
configs/env/        environment configs (nominal, ZVD-matched, randomized)
configs/reward/     reward configs (shared_v1 = the reward of every algorithm); README inside
configs/train/      train configs per algorithm + experiments.yaml (run matrix); README inside
configs/eval/       evaluation protocols (ppo_eval.yaml: seeds, settings, verdict thresholds)
src/crane_rl/       package: config, dynamics, envs (rewards.py = THE reward), baselines,
                    evaluation (rl_eval, aggregate, verdict), training (config, algos,
                    callbacks, train_agent), viz (plots, rl_plots), utils
scripts/            command-line entry points
tests/              pytest suite (slow tests marked `slow`)
results/            results.csv (append-only) + generated summaries (*_summary.md, *_failures.md)
figures/            report figures; figures/ppo/ and figures/algos/ for the RL comparison
checkpoints/        final models of the reported runs (+ configs, meta.json); README inside
report/             IEEE conference report (main.tex, refs.bib, main.pdf)
docs/               results schema
runs/               per-run outputs (gitignored)
```

## Commands

All commands run from the repository root and work the same in PowerShell and bash.

| Command | What it does |
|---|---|
| `pytest` | Fast test suite (about 40 s). |
| `pytest -m slow` | SB3 smoke tests: PPO / RecurrentPPO learn 512 steps, shared rollout interface. |
| `ruff check .` | Lint. |
| `python scripts/show_params.py --config configs/env/crane_nominal.yaml` | Print derived quantities and the actuator feasibility check (PASS/WARN). |
| `python scripts/check_env.py` | Gymnasium env checker + random rollout for every obs mode, with and without oracle. |
| `python scripts/benchmark_env.py` | Env steps per second (random actions, 20 episodes); add `--action-scale 0.1` for full-length episodes. |
| `python scripts/run_baselines.py --config configs/env/crane_nominal.yaml --seeds 0 1 2` | Unshaped / ZV / ZVD through the env: run dir, results rows, comparison figures, Markdown table. |
| `python scripts/sensitivity.py --config configs/env/crane_zvd_matched.yaml --eval-config configs/eval/sensitivity.yaml` | Residual vs omega/omega_design (0.6-1.4) with analytical overlay. |
| `python scripts/build_references.py --config configs/env/crane_randomized.yaml` | Build the E_ZV(l) energy-budget reference table. |
| `python scripts/animate.py --config configs/env/crane_nominal.yaml --compare unshaped zv zvd --out figures/compare.gif` | Side-by-side GIF (about 1.5 min). `--controller zv` for one, `--trajectory <file.npz>` to replay a saved run. |
| `python scripts/train.py --config configs/train/ppo_baseline.yaml --seed 0 --run-name my_ppo` | Train one agent (see "Training and evaluation" below). |

### Baseline results (nominal parameters, `results/results.csv`)

| Setting (T_move) | Controller | Residual max [deg] | E_noregen [J] | Peak current [A] | Success |
|---|---|---|---|---|---|
| ZV-matched (8.50 s) | unshaped | 5.89 | 132.8 | 6.05 | no |
| | ZV | 0.071 | 59.1 | 4.10 | yes |
| | ZVD (base profile compressed x1.67) | 0.026 | 54.2 | 5.88 | yes |
| ZVD-matched (10.95 s) | unshaped | 5.75 | 142.0 | 6.05 | no |
| | ZV | 0.081 | 59.1 | 4.10 | yes |
| | ZVD | 0.016 | 43.9 | 3.08 | yes |

Figures: `figures/compare.gif`, `figures/baselines_*_comparison.png/.pdf`,
`figures/sensitivity_*.png/.pdf`. In the ZV-matched setting ZVD is time-compressed to the ZV move
duration so both shapers use the same T_move.

### Nominal parameters

| Group | Symbol | Value | Unit |
|---|---|---|---|
| Plant | m_c / m_p / l | 20 / 40 / 6.0 | kg / kg / m |
| | zeta, b, F_c, eps | 0.005, 5, 5, 0.01 | -, N s/m, N, m/s |
| Motor | R, K_t = K_e, N, r | 0.5, 0.05, 10, 0.05 | ohm, N m/A, -, m |
| | J_m, V_max, i_max, eta_r | 1e-4, 24, 12, 0.6 | kg m^2, V, A, - |
| Sim | dt_phys / dt_ctrl | 0.005 / 0.05 | s |
| Task | D, base profile | 4.0, trapezoid v_max 1.0, a_max 0.5 | m, m/s, m/s^2 |
| | T_base / T_move(ZV) / T_move(ZVD) / T_hold | 6.0 / 8.50 / 10.95 / 10.0 | s |
| | tol_pos / tol_vel / theta_tol | 0.02 / 0.05 / 0.5 | m, m/s, deg |
| Derived | k_F, F_max, m_eff | 10, 120, 24 | N/A, N, kg |
| | omega_n, T_n, T_d/2 | 1.2787, 4.914, 2.457 | rad/s, s, s |
| Baseline | K_p, K_d | 200, 30 | V/m, V s/m |

## Training and evaluation

Train one agent (PowerShell and bash alike; run from the repo root):

```bash
python scripts/train.py --config configs/train/ppo_baseline.yaml --seed 0 --run-name e1_full_b12
python scripts/train.py --config configs/train/sac_baseline.yaml --seed 0 --run-name sac_full
python scripts/train.py --config configs/train/td3_baseline.yaml --seed 0
python scripts/train.py --config configs/train/ddpg_baseline.yaml --seed 0
# options: --reward-config configs/reward/shared_v1_tight.yaml  --total-timesteps 300000
#          --set ppo.ent_coef=0.005 obs.mode=open_loop reward.weights.residual=2.0
#          --vec dummy  --n-envs 2  --threads 1
```

**Where to set training parameters.** `configs/train/<algo>_baseline.yaml` holds everything
about a run: algorithm block (`ppo:` / `sac:` / `td3:` / `ddpg:` with learning rate, batch,
gamma, ...), `policy_kwargs` (network), `n_envs`, `total_timesteps`, `eval` schedule,
checkpoints, optional `action_noise` (TD3/DDPG) and budget `curriculum` (PPO). Copy the file to
change several values, or override one-off with `--set`: keys starting with an env group
(`plant.`, `obs.`, `task.`, `action.`, `reward.` ...) go to the env/reward config, all others
(`ppo.`, `sac.`, `eval.`, `n_envs`, `policy_kwargs.` ...) to the train config. See
`configs/train/README.md`.

Each run writes `runs/<timestamp>_<run-name>_s<seed>/` with `train_config.yaml`,
`env_config.yaml` (resolved, incl. the reward), `meta.json` (algo, git commit + dirty flag,
config / reward hashes, versions, CPU, wall clock, steps/s, status), `progress.csv`, `tb/`
(TensorBoard: `tensorboard --logdir runs`), `eval/eval_log.csv`, `checkpoints/`,
`final_model.zip`, `best_model.zip` and `final_eval.json`. A crashed run still gets `meta.json`
with `status: crashed` and `error.txt`.

Run the experiment matrix, evaluate, aggregate and plot:

```bash
python scripts/run_matrix.py --ids E1 E2 --parallel 3          # configs/train/experiments.yaml
python scripts/evaluate.py --runs "runs/*_E1_*" "runs/*_E2_*" --name eval_ppo
python scripts/aggregate.py --eval-dirs "runs/*_eval_ppo" --out results/ppo_summary --matrix "runs/matrix_*.json"
python scripts/make_figures.py --eval-dirs "runs/*_eval_ppo" --out figures/ppo
python scripts/animate.py --config runs/<run>/env_config.yaml --compare unshaped zv runs/<run>/final_model.zip --out figures/ppo/compare_unshaped_zv_ppo.gif
```

Quote glob patterns (PowerShell does not expand them; the scripts do). `evaluate.py` runs every
model **and** the baselines in the run's own env + reward config with the eval seeds of
`configs/eval/ppo_eval.yaml` (nominal deterministic, stochastic policy, off-nominal cable
lengths) and appends rows to `results/results.csv`. `aggregate.py` writes the main table (mean
± std over seeds, 95% bootstrap CIs), per-seed table (every launched seed, crashed ones too),
stochastic and off-nominal tables, the pre-registered verdict and `*_failures.md`.

### Where to edit the reward

All reward arithmetic is in `src/crane_rl/envs/rewards.py`; all reward settings are in
`configs/reward/`. Change weights by copying `configs/reward/shared_v1.yaml` and passing
`--reward-config`; change a term by editing its decorated function in `rewards.py`; add a term
with a new `@step_term` / `@terminal_term` function plus a weight-0 entry in every reward YAML.
Details: `configs/reward/README.md`.

### Comparing RL algorithms

| Algo | Config | Steps / seed | Network | Colour in figures |
|---|---|---|---|---|
| PPO | `configs/train/ppo_baseline.yaml` | 2M (8 envs) | 64x64 tanh | orange |
| SAC | `configs/train/sac_baseline.yaml` | 500k (1 env) | 256x256 ReLU | purple |
| TD3 | `configs/train/td3_baseline.yaml` | 500k (1 env) | 256x256 ReLU | red |
| DDPG | `configs/train/ddpg_baseline.yaml` | 500k (1 env) | 256x256 ReLU | brown |

All four use `configs/reward/shared_v1.yaml` and gamma = 0.998 (untuned literature defaults).
Off-policy methods get fewer env steps because they are typically more sample-efficient and
each step costs a gradient update; results are reported both at the end of each budget and as
learning curves against env steps and wall-clock. Measured throughput on the development laptop
(i7-13700HX, CPU only): PPO about 2,100 steps/s alone (about 2,400 each with 3 runs in
parallel, i.e. ~15 min per 2M-step seed); SAC / TD3 / DDPG 30-80 steps/s while sharing the CPU
with PPO runs (single env, one gradient step per env step), i.e. several hours per 500k-step
seed.

```bash
python scripts/run_matrix.py --ids O1 O2 --parallel 10
python scripts/evaluate.py --runs "runs/*_O1_*" "runs/*_O2_*" --name eval_offpolicy
python scripts/aggregate.py --eval-dirs "runs/*_eval_ppo" "runs/*_eval_offpolicy" --out results/algo_comparison --reference E1_ppo_full_b12
python scripts/make_figures.py --eval-dirs "runs/*_eval_ppo" "runs/*_eval_offpolicy" --out figures/algos --compare-algos
```

### Reproduce the results from checkpoints (no retraining)

`checkpoints/<run-id>/` holds `final_model.zip`, `best_model.zip`, `env_config.yaml`,
`train_config.yaml`, `meta.json` and `eval/eval_log.csv` of every reported run. `evaluate.py`,
`aggregate.py` and `make_figures.py` accept these folders like run dirs:

```bash
python scripts/evaluate.py --runs "checkpoints/*_E1_*" "checkpoints/*_E2_*" --name eval_ckpt_ppo --no-results
python scripts/aggregate.py --eval-dirs "runs/*_eval_ckpt_ppo" --out results/ppo_summary_from_ckpt
```

### Run one agent and watch it (`scripts/run_agent_demo.py`)

One deterministic episode of a chosen agent on the nominal crane, printed metrics, and a GIF
(agent beside ZV, swing angle and motor voltage) in `outputs/<agent>.gif`. The models it loads
are committed in `checkpoints/`, so it works from a fresh clone. Pick the agent by editing
`AGENT = "..."` at the top of the script or with `--agent`:

```bash
python scripts/run_agent_demo.py --list                 # names: zv zvd sac_sn_s9 sac_sn_s1 t3_s5 t3_s8 ppo_z2_s8 roc_s3 fail_trolley_only
python scripts/run_agent_demo.py --agent sac_sn_s9      # best agent, 0.035 deg
python scripts/run_agent_demo.py --agent roc_s3 --no-compare --out roc.gif
```

### Keeping heavy files out of OneDrive and GitHub

- **GitHub:** `.gitignore` already excludes `runs/` (TensorBoard logs, checkpoints, models),
  model zips outside `checkpoints/`, LaTeX build files and exploratory GIFs
  (`figures/**/*.gif`, except the two demo GIFs). Committed models live only in
  `checkpoints/` (about 150 kB each).
- **OneDrive:** git cannot stop OneDrive from syncing a folder, so put the run outputs outside
  OneDrive. Every script writes runs to `$CRANE_RL_RUNS_DIR` if it is set, else to `runs/`:

```powershell
# once (PowerShell); then restart VS Code / open a new terminal so it sees the variable
setx CRANE_RL_RUNS_DIR "$env:USERPROFILE\crane-rl-runs"
# move existing runs there (optional; the old ones keep working from either place)
robocopy runs "$env:USERPROFILE\crane-rl-runs" /E /MOVE
tensorboard --logdir "$env:USERPROFILE\crane-rl-runs"
```

  On Linux/macOS: `export CRANE_RL_RUNS_DIR=~/crane-rl-runs`. Pass that folder (instead of
  `runs/`) to `--runs`, `--eval-dirs` and `--logdir`.

### Impulse / input-shaping analysis of a policy

Is the learned trolley acceleration impulse-like, which shaper (ZV, ZVD, other) does it act like,
and how sensitive is it to cable length? Maths in `src/crane_rl/analysis/impulse.py`
(numpy/scipy only), validated on synthetic ZV / ZVD / unshaped moves in `tests/test_impulse.py`;
env-side extraction and outputs in `scripts/impulse_analysis.py`. The analysed signal is the **simulated trolley
acceleration** (the action is a motor voltage), plus the brake impulse at T_move.

```bash
python scripts/impulse_analysis.py --policy runs/<run_dir> --out results/impulse/<name>   # one policy
python scripts/impulse_analysis.py --baseline zv --out results/impulse/ZV_baseline        # positive control
python scripts/impulse_analysis.py --csv results/impulse/<name>/rollout.csv --out <dir>   # offline
python scripts/impulse_analysis.py --preset --out results/impulse                         # all + summary.md
```

Flags: `--which final|best`, `--L`, `--zeta`, `--signal vel|acc|pos`, `--amax`, `--thr-deg`,
`--no-closed-loop`. Per policy: `rollout.csv/.json`, `impulse.png` (2x2), `summary.md/.json`;
combined table and verdicts in `results/impulse/summary.md`.

Reading the phasor plot (`P(t) = int a(tau) exp((zeta w - j w_d) tau) dtau`, panel 2): an
impulse (short acceleration lump) is a **jump** of the curve; a stretch of constant acceleration
is an **arc** (a circle traced at the pendulum frequency); coasting (a = 0) leaves the point
still. The residual sway is the distance of the **end point from the origin**
(`A = |P(T_end)| / (L w_d)`): a curve that returns to the origin is a zero-vibration move. ZV is
two jumps of equal length half a turn apart; ZVD three (1:2:1).

## Configuration

All physical and task parameters live in YAML files under `configs/` and are loaded into frozen,
validated dataclasses (`crane_rl.config`). SI units everywhere except keys ending in `_deg`.

- `configs/env/crane_nominal.yaml`: nominal crane (parameter table below).
- `configs/env/crane_zvd_matched.yaml`: same, move duration matched to ZVD (`base:` include).
- `configs/env/crane_randomized.yaml`: same, domain randomization on.

A file may start with `base: other.yaml` to inherit and override. Every script accepts dotted
overrides, parsed as YAML values:

```bash
python scripts/show_params.py --config configs/env/crane_nominal.yaml --set plant.l=8 obs.mode=trolley_only
```

Derived quantities (omega_n, T_move, ...) are computed, never stored. `config_hash` (10 hex
chars of SHA-256 of the resolved config) is written to every results row.

## Reproducibility

- **Seeds.** All env randomness comes from `reset(seed=...)` (`self.np_random`); the same seed
  and action sequence give bit-identical episodes. Scripts take `--seeds`.
- **Environment.** `requirements-lock.txt` pins the exact versions used (`pip freeze`).
- **Runs.** Each script creates `runs/<timestamp>_<name>/` with the resolved `config.yaml`,
  `meta.json` (git commit, config hash, command line, package versions), `metrics.csv`,
  trajectories (`.npz` + `.json`) and figures. `runs/` is gitignored.
- **Results.** `results/results.csv` is append-only (schema in `docs/results_schema.md`); every row
  carries `git_commit` and `config_hash`.
- **Energy references.** `configs/references/zv_reference_<hash>.csv` holds E_ZV(l) (oracle ZV
  energy at the nominal T_move). The hash covers plant, motor, sim, task and tracking gains, so
  one table serves every obs/reward variant. Rebuild it (and delete `runs/references/`) after
  changing dynamics or baseline code.

## Status

All experiments are finished; results are summarised in `results/` (master table of all 296 runs:
`results/master/all_runs.md`) and in the report (`report/main.pdf`).

## References

- J. Schulman et al., "Proximal Policy Optimization Algorithms," arXiv:1707.06347, 2017.
- T. Haarnoja et al., "Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL with a Stochastic
  Actor," ICML 2018, arXiv:1801.01290; "Soft Actor-Critic Algorithms and Applications,"
  arXiv:1812.05905 (automatic entropy tuning).
- S. Fujimoto, H. van Hoof, D. Meger, "Addressing Function Approximation Error in Actor-Critic
  Methods" (TD3), ICML 2018, arXiv:1802.09477.
- T. P. Lillicrap et al., "Continuous control with deep reinforcement learning" (DDPG), ICLR
  2016, arXiv:1509.02971.
- A. Raffin et al., "Stable-Baselines3: Reliable Reinforcement Learning Implementations," JMLR
  22(268), 2021.
- N. C. Singer, W. P. Seering, "Preshaping Command Inputs to Reduce System Vibration," J. Dyn.
  Syst. Meas. Control 112(1), 1990.
- Full bibliography: `report/refs.bib`.

## Acknowledgements

Built on Gymnasium, Stable-Baselines3 / sb3-contrib, PyTorch, NumPy, SciPy and Matplotlib.
AI-assisted development tools were used for parts of the implementation, as stated in the
report's contribution statement; all results were verified by the author.
