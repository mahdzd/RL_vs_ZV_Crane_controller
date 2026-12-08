"""Phase 3: Gymnasium API compliance."""

import gymnasium
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import crane_rl  # noqa: F401  (registers the env)
from crane_rl.envs.crane_env import CraneEnv
from crane_rl.envs.observations import observation_names

from .conftest import NOMINAL_CFG_PATH

MODES = ["full", "trolley_only", "open_loop"]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("oracle", [False, True])
def test_check_env(mode, oracle):
    env = CraneEnv(NOMINAL_CFG_PATH, [f"obs.mode={mode}", f"obs.oracle={oracle}"])
    check_env(env.unwrapped, skip_render_check=True)


def test_gym_make():
    env = gymnasium.make("CraneZV-v0", config=str(NOMINAL_CFG_PATH))
    obs, info = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    assert info["T_move"] == pytest.approx(8.5)
    env.close()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("oracle", [False, True])
def test_observation_shapes(mode, oracle, rng):
    env = CraneEnv(NOMINAL_CFG_PATH, [f"obs.mode={mode}", f"obs.oracle={oracle}"])
    names = observation_names(env.cfg)
    obs, _ = env.reset(seed=1)
    assert obs.shape == (len(names),)
    for _ in range(20):
        obs, *_ = env.step(rng.uniform(-1, 1, 1).astype(np.float32))
        assert obs.dtype == np.float32
        assert env.observation_space.contains(obs)
    expected_len = {"full": 8, "trolley_only": 6, "open_loop": 1}[mode] + int(oracle)
    assert len(names) == expected_len


def test_open_loop_no_leakage(rng):
    env = CraneEnv(NOMINAL_CFG_PATH, ["obs.mode=open_loop"])
    actions = rng.uniform(-1, 1, (30, 1)).astype(np.float32)
    seqs = []
    for l in (5.0, 7.5):  # noqa: E741
        obs, _ = env.reset(seed=0, options={"params": {"l": l, "mp": 30.0 if l < 6 else 50.0}})
        seq = [obs]
        for a in actions:
            obs, *_ = env.step(a)
            seq.append(obs)
        seqs.append(np.array(seq))
    np.testing.assert_array_equal(seqs[0], seqs[1])
