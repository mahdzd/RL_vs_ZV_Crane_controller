"""D-053: success-gated energy bonus (E2), runtime reward energy reference (E1) and the base-command
residual wrapper (R1)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from crane_rl.config import load_env_config
from crane_rl.envs.crane_env import CraneEnv
from crane_rl.envs.rewards import TerminalContext, make_reward
from crane_rl.envs.wrappers import BaseCommandResidualWrapper

NOM = "configs/env/crane_nominal.yaml"


def _ctx(**kw):
    base = dict(pos_err_m=0.0, v_brake_mps=0.0, residual_max_deg=0.1, residual_rms_deg=0.05,
                residual_amp_lin_deg=0.1, E_noregen_J=59.0 * 0.8, E_budget_J=70.8, E_ref_J=59.0,
                success=True, failure=None)
    base.update(kw)
    return TerminalContext(**base)


def test_gated_energy_bonus():
    cfg = load_env_config(NOM, reward_config="configs/reward/shared_v6_gated.yaml")
    rf = make_reward(cfg.reward, cfg.task, 59.0)
    _, terms, _ = rf.terminal(_ctx())
    assert terms["gated_energy"] == pytest.approx(5.0 * (1.0 - 0.8) / 0.3)
    assert rf.terminal(_ctx(E_noregen_J=59.0 * 1.05))[1]["gated_energy"] == 0.0
    assert rf.terminal(_ctx(E_noregen_J=59.0 * 0.6))[1]["gated_energy"] == pytest.approx(5.0)
    assert rf.terminal(_ctx(pos_err_m=0.03))[1]["gated_energy"] == 0.0  # gate: task first
    old = load_env_config(NOM, reward_config="configs/reward/shared_v6.yaml")
    assert "gated_energy" not in old.to_dict()["reward"]


def test_reward_energy_ref_changes_reward_not_obs():
    cfg = load_env_config(NOM, reward_config="configs/reward/shared_v6.yaml")
    out = []
    for f in (None, 0.8):
        env = CraneEnv(cfg)
        env.set_reward_energy_ref(f)
        obs, _ = env.reset(seed=0)
        done, total, obs_hist = False, 0.0, [obs]
        while not done:
            obs, r, done, _, _ = env.step(np.array([0.35], np.float32))
            total += r
            obs_hist.append(obs)
        out.append((total, np.array(obs_hist)))
    assert np.allclose(out[0][1], out[1][1])
    assert out[1][0] <= out[0][0]


def test_base_command_wrapper_and_open_loop_purity():
    cfg = load_env_config(NOM, reward_config="configs/reward/shared_v10_1.yaml")
    cfg = dataclasses.replace(cfg, obs=dataclasses.replace(cfg.obs, mode="open_loop"))
    u_base = np.linspace(0.5, -0.5, 170)
    env = BaseCommandResidualWrapper(CraneEnv(cfg, record=True), u_base, 0.25)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (1,)
    acts = [1.0, -1.0, 0.0, 0.5]
    for a in acts:
        obs, *_ = env.step(np.array([a], np.float32))
        assert obs.shape == (1,)
    done = False
    while not done:
        _, _, done, _, _ = env.step(np.array([0.0], np.float32))
    u = env.unwrapped.get_trajectory().u
    exp = np.clip(u_base[:4] + 0.25 * np.array(acts), -1, 1)
    assert np.allclose(u[:4], exp, atol=1e-6)
    assert np.allclose(u[4:20], u_base[4:20], atol=1e-6)
