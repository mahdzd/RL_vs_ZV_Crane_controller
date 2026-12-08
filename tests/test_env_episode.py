"""Phase 3: episode logic, determinism, failures, randomization overrides, recording."""

import math

import numpy as np
import pytest

from crane_rl.envs.crane_env import CraneEnv

from .conftest import NOMINAL_CFG_PATH, RANDOMIZED_CFG_PATH


def test_zero_action_episode():
    env = CraneEnv(NOMINAL_CFG_PATH)
    env.reset(seed=0)
    n = 0
    while True:
        _, r, term, trunc, info = env.step(np.zeros(1, dtype=np.float32))
        n += 1
        if term or trunc:
            break
    assert n == 170
    assert term and not trunc
    m = info["episode_metrics"]
    assert m["success"] is False
    assert info["failure"] is None
    assert info["reward_terms"]["pos"] == pytest.approx(-4.0 / 0.02)
    assert r < -100


def _run(env, seed, actions):
    obs, _ = env.reset(seed=seed)
    out = [obs]
    rewards, infos = [], []
    for a in actions:
        obs, r, term, _, info = env.step(a)
        out.append(obs)
        rewards.append(r)
        infos.append({k: v for k, v in info.items() if k not in ("episode_metrics",)})
        if term:
            break
    return np.array(out), np.array(rewards), infos


def test_determinism(rng):
    actions = rng.uniform(-1, 1, (170, 1)).astype(np.float32)
    env1 = CraneEnv(RANDOMIZED_CFG_PATH)
    env2 = CraneEnv(RANDOMIZED_CFG_PATH)
    o1, r1, i1 = _run(env1, 123, actions)
    o2, r2, i2 = _run(env2, 123, actions)
    np.testing.assert_array_equal(o1, o2)
    np.testing.assert_array_equal(r1, r2)
    assert i1 == i2


def test_rail_failure():
    env = CraneEnv(NOMINAL_CFG_PATH)
    env.reset(seed=0)
    n = 0
    term = False
    while not term:
        _, r, term, _, info = env.step(np.ones(1, dtype=np.float32) * 5.0)
        n += 1
    assert n < 170
    assert info["failure"] == "rail"
    assert info["reward_terms"]["failure"] == -10.0
    assert "pos" not in info["reward_terms"]
    assert info["action_clipped"]


def test_params_override_with_randomization():
    env = CraneEnv(RANDOMIZED_CFG_PATH)
    _, info = env.reset(seed=3, options={"params": {"l": 7.0}})
    assert env.params.plant.l == 7.0
    assert info["params"]["l"] == 7.0
    env.reset(seed=3)
    assert env.params.plant.l != 7.0


def test_energy_monotonic(rng):
    env = CraneEnv(NOMINAL_CFG_PATH)
    env.reset(seed=0)
    last = 0.0
    for _ in range(170):
        _, _, term, _, info = env.step(rng.uniform(-0.3, 0.3, 1).astype(np.float32))
        assert info["E_noregen"] >= last
        last = info["E_noregen"]
        if term:
            break


def test_record_lengths():
    env = CraneEnv(NOMINAL_CFG_PATH, record=True)
    env.reset(seed=0)
    term = False
    while not term:
        _, _, term, _, _ = env.step(np.full(1, 0.05, dtype=np.float32))
    traj = env.get_trajectory()
    n_hold = int(round(env.cfg.task.T_hold / env.cfg.sim.dt_phys)) + 1
    assert len(traj.t) == 170 * 10 + n_hold
    assert int(np.sum(traj.phase == 0)) == 1700
    assert len(traj.u) == 170
    assert traj.t[1700] == pytest.approx(8.5)
    assert np.all(np.diff(traj.t) > 0)
    assert math.isfinite(traj.metrics["residual_max_deg"])


def test_step_after_done_raises():
    env = CraneEnv(NOMINAL_CFG_PATH)
    env.reset(seed=0)
    for _ in range(170):
        env.step(np.zeros(1, dtype=np.float32))
    with pytest.raises(RuntimeError):
        env.step(np.zeros(1, dtype=np.float32))
