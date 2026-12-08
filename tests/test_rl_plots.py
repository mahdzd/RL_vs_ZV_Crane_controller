"""Smoke tests of the RL figure functions on synthetic data (PNG + PDF written)."""

import numpy as np
import pandas as pd

from crane_rl.baselines.policies import make_baseline
from crane_rl.envs.crane_env import CraneEnv
from crane_rl.evaluation.rollout import rollout
from crane_rl.viz import rl_plots
from crane_rl.viz.style import save_figure

from .conftest import NOMINAL_CFG_PATH


def _log(seed):
    rng = np.random.default_rng(seed)
    t = np.arange(1, 6) * 50_000.0
    return pd.DataFrame({"timesteps": t, "wall_clock_s": t / 2000, "wall_clock_h": t / 7.2e6,
                         "residual_max_deg": np.exp(-t / 1e5) + 0.05 * rng.random(5),
                         "success": np.linspace(0, 1, 5), "E_ratio_zv": np.linspace(2, 1, 5),
                         "ep_return": np.linspace(-100, 0, 5), "q_init": np.linspace(-50, 5, 5),
                         "return_init": np.linspace(-60, 0, 5)})


def _seeds():
    return pd.DataFrame({"run_name": ["E1_ppo"] * 3 + ["O1_sac"] * 2, "status": ["done"] * 5,
                         "residual_max_deg": [0.1, 0.2, 0.3, 0.5, 0.4],
                         "E_ratio_zv": [1.1, 1.2, 1.0, 1.5, 1.4]})


def _base():
    return pd.DataFrame({"controller": ["unshaped", "zv", "zvd"],
                         "residual_max_deg": [5.9, 0.07, 0.026], "E_ratio_zv": [2.25, 1.0, 0.92]})


def _check(fig, tmp_path, name):
    paths = save_figure(fig, tmp_path / name)
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)


def test_curves_and_tables(tmp_path):
    logs = {"E1_ppo": [_log(0), _log(1)], "O1_sac": [_log(2)]}
    _check(rl_plots.plot_learning_curves(logs, refs={"residual_max_deg": 0.07}), tmp_path, "lc")
    _check(rl_plots.plot_learning_curves(logs, x="wall_clock_h", logx=True), tmp_path, "lcw")
    _check(rl_plots.plot_q_diagnostics(logs), tmp_path, "q")
    _check(rl_plots.plot_energy_residual_seeds(_seeds(), _base()), tmp_path, "er")
    _check(rl_plots.plot_summary_bars(_seeds(), _base()), tmp_path, "bars")
    off = pd.DataFrame({"group": ["E1_ppo"] * 3 + ["zv"] * 3, "omega_ratio": [0.9, 1.0, 1.1] * 2,
                        "mean": [0.5, 0.1, 0.4, 1.2, 0.07, 0.5], "std": [0.1] * 3 + [np.nan] * 3})
    _check(rl_plots.plot_offnominal(off), tmp_path, "off")


def test_failure_gallery(tmp_path):
    env = CraneEnv(NOMINAL_CFG_PATH)
    tr = rollout(env, make_baseline("unshaped", env.cfg), 0, label="unshaped")
    _check(rl_plots.plot_failure_gallery([tr, tr], ["arrives_swinging", "creep"]), tmp_path,
           "gal")
