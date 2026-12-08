# `results/results.csv` schema (append-only)

Columns (env spec Appendix C, unchanged): `run_id, timestamp, git_commit, config_hash,
controller, variant, seed, train_seed, l_m, mp_kg, omega_ratio, T_move_s, success,
residual_max_deg, residual_rms_deg, residual_amp_lin_deg, peak_swing_deg, pos_err_m,
v_brake_mps, E_noregen_J, E_fullregen_J, E_partial_J, Q_cu_J, W_fric_J, E_ratio_zv,
peak_current_A, peak_voltage_V, peak_force_N, sat_frac_i, sat_frac_v, settling_time_s,
zv_excitation, zvness, pulse_split_s, episode_return, notes`.

- `controller`: `unshaped | zv | zvd | zero | random` (baselines) or `ppo | sac | td3 | ddpg`.
- `variant`: env config stem for baseline-script rows (`nominal`, `zvd_matched`); obs mode
  (`full`, `trolley_only`, `open_loop`, `+oracle`) for rows written by `scripts/evaluate.py`.
- `seed`: evaluation seed; `train_seed`: training seed of the RL run (empty for baselines).
- `run_id`: the run dir (baseline script) or the eval dir (`evaluate.py`).
- `notes` for `evaluate.py` rows: `<run_name>|<final|best>|reward_hash=<hash>|setting=<nominal|
  stochastic|stochastic(noise=0.1)|off_nominal>`; baseline rows from evaluate.py:
  `baseline|reward_hash=...|setting=...`.

The off-policy spec asked for new columns (`algo`, `env_steps`, `wall_clock_h`,
`steps_to_first_success`). They are **not** added to `results.csv`, because adding columns to an
append-only CSV with an existing header would misalign the old rows (DECISIONS D-024). They live
in each eval dir's `metrics.csv` (`algo`, `env_steps`, `wall_clock_h`, `setting`, `which`,
`reward_hash`, `residual_ratio_zv`, `pulse_split_err_s`, `deterministic`) and in the
`aggregate.py` outputs (`steps_to_first_success`).
