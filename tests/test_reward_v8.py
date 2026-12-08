"""Reward v8 (D-036), the full_v8 observation and the Phase 1 info logged by the env."""

from __future__ import annotations

import math

import numpy as np
import pytest

from crane_rl.baselines.policies import make_baseline
from crane_rl.config import load_env_config
from crane_rl.envs.crane_env import CraneEnv
from crane_rl.envs.rewards import TerminalContext, closeness_v8, make_reward
from crane_rl.evaluation.rollout import rollout

NOM = "configs/env/crane_nominal.yaml"
V8 = "configs/reward/v8.yaml"


def _cfg(ov=None):
    return load_env_config(NOM, ["obs.mode=full_v8"] + list(ov or []), reward_config=V8)


def _tctx(**kw):
    base = dict(pos_err_m=0.0, v_brake_mps=0.0, residual_max_deg=0.0, residual_rms_deg=0.0,
                residual_amp_lin_deg=0.0, E_noregen_J=60.0, E_budget_J=72.0, E_ref_J=60.0,
                success=True, failure=None)
    base.update(kw)
    return TerminalContext(**base)


def _rf():
    cfg = _cfg()
    return make_reward(cfg.reward, cfg.task, 60.0)


def test_closeness_shape():
    s = (1.0, 10.0, 100.0)
    assert closeness_v8(0.0, s) == pytest.approx(1.0)
    assert closeness_v8(1.0, s) < closeness_v8(0.5, s)
    assert closeness_v8(200.0, s) > 0.05  # gradient remains far away (~4 m)
    assert closeness_v8(1e6, s) > 0.0


def test_shaping_telescopes_with_gamma_one():
    cfg = _cfg(["reward.gamma=1.0"])
    env = CraneEnv(cfg)
    obs, _ = env.reset(seed=0)
    pol = make_baseline("zv", cfg)
    pol.reset(env)
    total, done = 0.0, False
    while not done:
        a, _ = pol.predict(obs)
        obs, _, done, _, info = env.step(a)
        total += info["reward_terms"]["shaping_v8"]
    # Phi(s0) = -[(4/4)^2 + 0 + 0] = -1, Phi(terminal) = 0  ->  sum = -Phi(s0) = 1
    assert total == pytest.approx(1.0, abs=1e-9)


def test_any_arrival_beats_crash():
    rf = _rf()
    worst = rf.terminal(_tctx(pos_err_m=-5.0, v_brake_mps=3.0, residual_max_deg=29.0,
                              E_noregen_J=1e6, success=False))[0]
    crash = rf.terminal(_tctx(failure="rail", success=False))[0]
    assert crash == pytest.approx(-1.0)
    assert worst >= -0.5 > crash


def test_terminal_maximal_only_at_success():
    rf = _rf()
    best = rf.terminal(_tctx())[0]
    assert best == pytest.approx(20.0)
    near_miss = [rf.terminal(_tctx(**kw))[0] for kw in (
        {"pos_err_m": 0.0201}, {"v_brake_mps": 0.0501}, {"residual_max_deg": 0.501},
        {"E_noregen_J": 72.01})]
    assert all(r < 10.0 + 1e-9 for r in near_miss)
    inside = rf.terminal(_tctx(pos_err_m=0.019, v_brake_mps=0.04, residual_max_deg=0.45))[0]
    assert inside > 10.0 > max(near_miss) - 1e-9


def test_baseline_order_and_old_hash_unchanged():
    cfg = _cfg()
    env = CraneEnv(cfg)
    ret = {n: rollout(env, make_baseline(n, cfg), 0, label=n).metrics["episode_return"]
           for n in ("zero", "unshaped", "zv")}
    assert ret["zv"] > ret["unshaped"] > ret["zero"]
    old = load_env_config(NOM, reward_config="configs/reward/shared_v6.yaml")
    assert "v8" not in old.to_dict()["reward"]


def test_full_v8_observation_and_phase1_info():
    cfg = _cfg()
    env = CraneEnv(cfg)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.shape == (8,)
    assert np.allclose(obs, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0])
    obs, _, _, _, _ = env.step(np.array([0.5], dtype=np.float32))
    assert 0.0 < obs[5] <= 1.0  # current fraction after a positive voltage step
    pol = make_baseline("zv", cfg)
    pol.reset(env)
    env.reset(seed=0)
    pol.reset(env)
    done, info = False, {}
    o = env._observe()
    while not done:
        a, _ = pol.predict(o)
        o, _, done, _, info = env.step(a)
    p1 = info["phase1_metrics"]
    assert p1["success"] and p1["zv_comparable"] and math.isfinite(p1["J_u_s"])


def test_v8_1_energy_term_never_flat():
    from crane_rl.envs.rewards import energy_penalty_v8

    lin = [energy_penalty_v8(x, 0.5, 5.0, "linear_cap") for x in (0.2, 1.0, 10.0)]
    assert lin[0] == lin[1] == lin[2] == 0.5  # v8: flat beyond 10 % excess
    rat = [energy_penalty_v8(x, 0.5, 1.0, "rational") for x in (0.0, 0.2, 1.0, 10.0, 100.0)]
    assert rat[0] == 0.0 and all(a < b for a, b in zip(rat, rat[1:], strict=False))
    assert rat[-1] < 0.5
    cfg = load_env_config(NOM, ["obs.mode=full_v8"], reward_config="configs/reward/v8_1.yaml")
    rf = make_reward(cfg.reward, cfg.task, 60.0)
    hi = rf.terminal(_tctx(E_noregen_J=720.0))[0]
    lo = rf.terminal(_tctx(E_noregen_J=360.0))[0]
    assert lo > hi > -0.5 + 10.0  # gradient at 5-10x budget; arrival terms still dominate
    v8 = load_env_config(NOM, ["obs.mode=full_v8"], reward_config=V8)
    assert "hinge_shape" not in v8.to_dict()["reward"]["v8"]  # v8 hash unchanged


def _rf9():
    cfg = load_env_config(NOM, ["obs.mode=full_v8"], reward_config="configs/reward/v9.yaml")
    return make_reward(cfg.reward, cfg.task, 60.0)


def test_v9_product_and_energy_factor():
    rf = _rf9()
    assert rf.terminal(_tctx())[0] == pytest.approx(20.0)  # max only at success
    crash = rf.terminal(_tctx(failure="rail", success=False))[0]
    worst = rf.terminal(_tctx(pos_err_m=-5.0, v_brake_mps=3.0, residual_max_deg=29.0,
                              E_noregen_J=1e6, success=False))[0]
    assert crash == pytest.approx(-1.0) and worst >= 0.0 > crash
    parked = rf.terminal(_tctx(pos_err_m=-4.0, success=False))[0]
    assert parked < 1.0  # v8 gave standing still ~6.9 (mean of closeness)
    chatter = rf.terminal(_tctx(E_noregen_J=12 * 60.0, success=False))[0]
    assert chatter < 0.01  # arriving at 12 x E_ZV is worth almost nothing (exp(-9))
    v8 = load_env_config(NOM, ["obs.mode=full_v8"], reward_config=V8)
    assert "combine" not in v8.to_dict()["reward"]["v8"]  # v8 hash unchanged


def test_v9_baseline_order():
    cfg = load_env_config(NOM, ["obs.mode=full_v8"], reward_config="configs/reward/v9.yaml")
    env = CraneEnv(cfg)
    ret = {n: rollout(env, make_baseline(n, cfg), 0, label=n).metrics["episode_return"]
           for n in ("zero", "unshaped", "zv", "zvd")}
    assert ret["zvd"] > 15.0 and ret["zv"] > 15.0 > ret["unshaped"] and ret["zero"] < 3.0
