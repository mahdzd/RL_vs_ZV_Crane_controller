"""D-045 pre-flight checks (final-review plan, Section 4.0): open-loop observation purity, shaping
from the true simulator state in every obs mode, PBRS gamma and terminal handling."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from crane_rl.config import load_env_config
from crane_rl.envs.crane_env import CraneEnv
from crane_rl.envs.wrappers import PositionShapingWrapper, SwingShapingWrapper
from crane_rl.training.factory import make_env

NOM = "configs/env/crane_nominal.yaml"
RC = "configs/reward/shared_v6.yaml"


def _cfg(mode: str):
    cfg = load_env_config(NOM, reward_config=RC)
    return dataclasses.replace(cfg, obs=dataclasses.replace(cfg.obs, mode=mode))


def test_open_loop_obs_is_time_only():
    env = CraneEnv(_cfg("open_loop"))
    obs, _ = env.reset(seed=0)
    assert obs.shape == (1,)
    seen = [float(obs[0])]
    rng = np.random.default_rng(0)
    done = False
    while not done:
        obs, _, done, _, _ = env.step(np.array([rng.uniform(-1, 1)], np.float32))
        seen.append(float(obs[0]))
    # depends on time only: identical for any other action sequence
    env2 = CraneEnv(_cfg("open_loop"))
    obs2, _ = env2.reset(seed=1)
    seen2, done = [float(obs2[0])], False
    while not done:
        obs2, _, done, _, _ = env2.step(np.array([-0.3], np.float32))
        seen2.append(float(obs2[0]))
    n = min(len(seen), len(seen2))  # an episode may end early on failure
    assert np.allclose(seen[:n], seen2[:n])
    assert np.all(np.diff(seen) >= 0)


def _shaping_trace(mode: str, actions: np.ndarray) -> tuple[list[float], list[float]]:
    env = make_env(_cfg(mode), shaping={"eta": 1.0, "scale_m": 0.5}, gamma=0.998,
                   shaping_swing={"eta": 1.0, "a_ref_deg": 5.0})()
    env.reset(seed=0)
    sx, ss, done, k = [], [], False, 0
    while not done:
        _, _, done, trunc, info = env.step(actions[k])
        assert not trunc  # the episode end is a true terminal
        sx.append(info["reward_terms"]["shaping_x"])
        ss.append(info["reward_terms"]["shaping_swing"])
        k += 1
    return sx, ss


def test_shaping_uses_true_state_in_every_mode():
    rng = np.random.default_rng(3)
    actions = rng.uniform(-0.6, 0.9, size=(170, 1)).astype(np.float32)
    ref = _shaping_trace("full", actions)
    assert any(abs(v) > 1e-6 for v in ref[1])  # swing shaping is active
    for mode in ("open_loop", "trolley_only"):
        got = _shaping_trace(mode, actions)
        assert np.allclose(got[0], ref[0]) and np.allclose(got[1], ref[1])


@pytest.mark.parametrize("wrapper", ["x", "swing"])
def test_pbrs_terminal_and_gamma(wrapper):
    cfg = _cfg("open_loop")
    base = CraneEnv(cfg)
    env = (PositionShapingWrapper(base, 1.0, 0.5, 0.998) if wrapper == "x"
           else SwingShapingWrapper(base, 1.0, 5.0, 0.998))
    env.reset(seed=0, options={"initial_state": [0.3, 0.0, math.radians(1.5), 0.0]})
    phi0 = env.phi()
    key = "shaping_x" if wrapper == "x" else "shaping_swing"
    total, k, done = 0.0, 0, False
    while not done:
        _, _, done, trunc, info = env.step(np.array([0.4], np.float32))
        total += 0.998 ** k * info["reward_terms"][key]
        k += 1
    assert done and not trunc
    assert total == pytest.approx(-phi0, abs=1e-6)  # Phi(terminal) = 0, F = gamma Phi' - Phi
