"""Phase 6: plotting, animation and env rendering."""

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from crane_rl.envs.crane_env import CraneEnv
from crane_rl.evaluation.trajectory import Trajectory
from crane_rl.viz import plots
from crane_rl.viz.animation import animate_comparison, animate_episode
from crane_rl.viz.style import save_figure

from .conftest import NOMINAL_CFG_PATH


def synthetic_trajectory(label: str = "zv", T_move: float = 1.5, T_hold: float = 0.5,
                         dt: float = 0.005) -> Trajectory:
    n_m, n_h = int(round(T_move / dt)), int(round(T_hold / dt)) + 1
    t = np.concatenate((np.arange(n_m) * dt, T_move + np.arange(n_h) * dt))
    s = np.clip(t / T_move, 0, 1)
    x = 4.0 * (3 * s**2 - 2 * s**3)
    xdot = np.gradient(x, t)
    theta = math.radians(1.0) * np.sin(1.28 * t)
    phase = (t >= T_move - 1e-12).astype(np.int8)
    zeros = np.zeros_like(t)
    params = {"l": 6.0, "omega_n": 1.2787, "zeta": 0.005, "dt_phys": dt, "x_target": 4.0,
              "tol_residual_deg": 0.5, "E_budget": 70.0, "rail_min": -1.0, "rail_max": 5.0}
    return Trajectory(t=t, x=x, xdot=xdot, theta=theta, thetadot=np.gradient(theta, t),
                      V=5 * xdot, i=xdot, P_el=5 * xdot**2, E_noregen=np.cumsum(5 * xdot**2) * dt,
                      xddot=np.gradient(xdot, t), phase=phase, t_ctrl=np.arange(30) * 0.05,
                      u=zeros[:30], reward=zeros[:30], sat_i=np.zeros(30, np.int8),
                      sat_v=np.zeros(30, np.int8), params=params,
                      metrics={"residual_max_deg": 1.0, "E_noregen_J": 50.0}, label=label)


def _check_saved(fig, tmp_path, name):
    paths = save_figure(fig, tmp_path / name)
    plt.close(fig)
    for p in paths:
        assert p.exists() and p.stat().st_size > 1000, p


@pytest.fixture
def trajs():
    return [synthetic_trajectory("unshaped"), synthetic_trajectory("zv"),
            synthetic_trajectory("zvd")]


def test_plot_functions(tmp_path, trajs):
    _check_saved(plots.plot_episode(trajs[1]), tmp_path, "episode")
    _check_saved(plots.plot_comparison(trajs), tmp_path, "comparison")
    _check_saved(plots.plot_velocity_profiles(trajs, T_d=4.914), tmp_path, "velocity")
    _check_saved(plots.plot_excitation_spectrum(trajs), tmp_path, "spectrum")
    df = pd.DataFrame({"controller": ["unshaped", "zv", "zvd"] * 3,
                       "omega_ratio": np.repeat([0.8, 1.0, 1.2], 3),
                       "residual_max_deg": [8, 2.6, 0.8, 6, 0.08, 0.02, 1.1, 0.3, 0.1],
                       "E_noregen_J": [130, 59, 44] * 3})
    _check_saved(plots.plot_sensitivity(df, {"zv": (np.array([0.8, 1.2]), np.array([2, .3]))},
                                        theta_tol_deg=0.5), tmp_path, "sensitivity")
    _check_saved(plots.plot_energy_residual(df, budget=70.0), tmp_path, "energy_residual")


def test_animate_episode_gif(tmp_path):
    traj = synthetic_trajectory(T_move=1.5, T_hold=0.5)
    out = animate_episode(traj, tmp_path / "ep.gif", fps=10)
    assert out.suffix == ".gif"
    assert out.stat().st_size > 10_000


def test_animate_comparison_gif(tmp_path, trajs):
    out = animate_comparison(trajs, tmp_path / "cmp.gif", fps=5, speed=2.0)
    assert out.stat().st_size > 10_000


def test_env_render():
    env = CraneEnv(NOMINAL_CFG_PATH, render_mode="rgb_array")
    env.reset(seed=0)
    env.step(np.full(1, 0.3, dtype=np.float32))
    frame = env.render()
    assert frame.ndim == 3 and frame.shape[2] == 3
    assert frame.dtype == np.uint8
    assert frame.std() > 0
    assert CraneEnv(NOMINAL_CFG_PATH).render() is None


def test_animate_comparison_action_strip(tmp_path, trajs):
    out = animate_comparison(trajs[:2], tmp_path / "cmp_action.gif", fps=5, speed=4.0, action=True)
    assert out.exists() and out.stat().st_size > 0
