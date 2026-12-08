"""D-044: reward v11 (band excitation), v6 product factors (transit swing, smoothness), and the
potential-based swing shaping wrapper."""

from __future__ import annotations

import math

import numpy as np
import pytest

from crane_rl.baselines.policies import make_baseline
from crane_rl.config import load_env_config
from crane_rl.envs.crane_env import CraneEnv
from crane_rl.envs.rewards import TerminalContext, make_reward
from crane_rl.envs.wrappers import SwingShapingWrapper
from crane_rl.evaluation.rollout import rollout

NOM = "configs/env/crane_nominal.yaml"


def _returns(rc):
    cfg = load_env_config(NOM, reward_config=f"configs/reward/{rc}.yaml")
    return {n: rollout(CraneEnv(cfg), make_baseline(n, cfg), 0).metrics["episode_return"]
            for n in ("zero", "unshaped", "zv")}


def test_v11_order_and_crash_bound():
    r = _returns("shared_v11")
    assert r["zv"] > r["zero"] > r["unshaped"] > -58.0
    cfg = load_env_config(NOM, reward_config="configs/reward/shared_v11.yaml")
    for k in (1, 3, 8):  # bang-bang chattering arrivals stay above the crash value
        env = CraneEnv(cfg)
        env.reset(seed=0)
        done, i, total = False, 0, 0.0
        while not done:
            _, rew, done, _, info = env.step(np.array([(-1.0) ** (i // k)], np.float32))
            total += rew
            i += 1
        assert info["failure"] is None and total > -58.0


def test_v11_success_is_maximum():
    cfg = load_env_config(NOM, reward_config="configs/reward/shared_v11.yaml")
    rf = make_reward(cfg.reward, cfg.task, 59.0)
    base = dict(pos_err_m=0.0, v_brake_mps=0.0, residual_max_deg=0.0, residual_rms_deg=0.0,
                residual_amp_lin_deg=0.0, E_noregen_J=59.0, E_budget_J=70.8, E_ref_J=59.0,
                success=True, failure=None, band_excitation=0.0)
    best = rf.terminal(TerminalContext(**base))[0]
    assert best == pytest.approx(5.0)
    worse = rf.terminal(TerminalContext(**dict(base, band_excitation=0.085, success=True)))[0]
    assert worse == pytest.approx(5.0 - math.log(2.0))
    crash = rf.terminal(TerminalContext(**dict(base, failure="rail", success=False)))[0]
    assert crash == pytest.approx(-58.0)


def test_v6_factors_and_old_hash():
    r = _returns("shared_v6_transit")
    r6 = _returns("shared_v6")
    assert r["zv"] == pytest.approx(r6["zv"] * math.exp(-1.0), rel=0.02)
    rs = _returns("shared_v6_smooth")
    assert rs["zv"] == pytest.approx(r6["zv"], rel=1e-3)  # ZV's own switching is not penalized
    old = load_env_config(NOM, reward_config="configs/reward/shared_v6.yaml")
    assert "factors" not in old.to_dict()["reward"] and "v11" not in old.to_dict()["reward"]


def test_swing_shaping_telescopes():
    cfg = load_env_config(NOM, reward_config="configs/reward/shared_v6.yaml")
    env = SwingShapingWrapper(CraneEnv(cfg), 1.0, 5.0, 0.998)
    obs, _ = env.reset(seed=0, options={"initial_state": [0.0, 0.0, math.radians(2.0), 0.0]})
    phi0 = env.phi()
    pol = make_baseline("zv", cfg)
    pol.reset(env)
    total, k, done = 0.0, 0, False
    while not done:
        obs, _, done, _, info = env.step(pol.predict(obs)[0])
        total += 0.998 ** k * info["reward_terms"]["shaping_swing"]
        k += 1
    assert total == pytest.approx(-phi0, abs=1e-6)
    assert -phi0 == pytest.approx((2.0 / 5.0) ** 2, rel=1e-6)
