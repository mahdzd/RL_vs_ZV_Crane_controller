"""Phase 1 analysis metrics and tools."""

from __future__ import annotations

import math

import numpy as np
import pytest

from crane_rl.analysis.metrics import control_effort, episode_metrics
from crane_rl.analysis.tools import ReplayPolicy, excitation_spectrum_normalized, rollout_obs
from crane_rl.baselines.policies import make_baseline
from crane_rl.config import load_env_config
from crane_rl.envs.crane_env import CraneEnv

CFG = "configs/env/crane_nominal.yaml"


@pytest.fixture(scope="module")
def cfg():
    return load_env_config(CFG, reward_config="configs/reward/shared_v6.yaml")


def _run(cfg, policy, options=None, kick=None):
    env = CraneEnv(cfg, record=True)
    return rollout_obs(env, policy, 0, options, True, kick)


def test_control_effort():
    J_u, J_du = control_effort(np.array([1.0, 1.0, 0.0]), 0.05)
    assert J_u == pytest.approx(0.1)
    # du = [1, 0, -1] -> (du/dt)^2 dt = 2 * (1/0.05)^2 * 0.05
    assert J_du == pytest.approx(2 * 400 * 0.05)


def test_success_flags(cfg):
    zv, _ = _run(cfg, make_baseline("zv", cfg))
    m = episode_metrics(zv, cfg.sim.dt_ctrl)
    assert m["success_loose"] and m["success"] and m["zv_comparable"]
    assert m["E_ratio_budget"] == pytest.approx(1.0 / 1.2, abs=0.01)
    un, _ = _run(cfg, make_baseline("unshaped", cfg))
    mu = episode_metrics(un, cfg.sim.dt_ctrl)
    assert not mu["success"] and not mu["zv_comparable"]


def test_success_requires_budget(cfg):
    zv, _ = _run(cfg, make_baseline("zv", cfg))
    zv.params["E_budget"] = 0.5 * zv.metrics["E_noregen_J"]
    m = episode_metrics(zv, cfg.sim.dt_ctrl)
    assert m["success_loose"] and not m["success"]


def test_replay_reproduces_episode(cfg):
    zv, _ = _run(cfg, make_baseline("zv", cfg))
    rp, _ = _run(cfg, ReplayPolicy(zv.u))
    assert np.max(np.abs(rp.x - zv.x)) < 1e-9
    assert rp.metrics["residual_max_deg"] == pytest.approx(zv.metrics["residual_max_deg"])


def test_kick_changes_swing(cfg):
    zv, _ = _run(cfg, ReplayPolicy(_run(cfg, make_baseline("zv", cfg))[0].u))
    kicked, _ = _run(cfg, ReplayPolicy(zv.u), kick=(80, math.radians(2.0) * 1.2787))
    assert kicked.metrics["residual_max_deg"] > 0.5 > zv.metrics["residual_max_deg"]


def test_spectrum_notch(cfg):
    zv, _ = _run(cfg, make_baseline("zv", cfg))
    un, _ = _run(cfg, make_baseline("unshaped", cfg))
    w = np.array([zv.params["omega_n"]])
    v_zv = excitation_spectrum_normalized(zv.xddot[zv.move_mask], 0.005, w, cfg.plant.zeta)[0]
    v_un = excitation_spectrum_normalized(un.xddot[un.move_mask], 0.005, w, cfg.plant.zeta)[0]
    assert v_zv < 0.1 * v_un
