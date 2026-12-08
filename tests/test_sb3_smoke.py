"""Phase 7: SB3 smoke tests (slow). Run with ``pytest -m slow``."""

import importlib.util
import math

import pytest

from .conftest import NOMINAL_CFG_PATH

pytestmark = pytest.mark.slow

sb3 = pytest.importorskip("stable_baselines3")


@pytest.mark.parametrize("mode", ["full", "open_loop"])
def test_ppo_learns_briefly(mode):
    from stable_baselines3 import PPO

    from crane_rl.training.callbacks import EpisodeMetricsCallback
    from crane_rl.training.factory import make_vec_env

    venv = make_vec_env(NOMINAL_CFG_PATH, n_envs=2, seed=0, vec="dummy",
                        overrides=[f"obs.mode={mode}"])
    model = PPO("MlpPolicy", venv, n_steps=256, batch_size=64, seed=0, verbose=0, device="cpu")
    cb = EpisodeMetricsCallback()
    model.learn(512, callback=cb)
    assert cb.n_episodes >= 1
    venv.close()


@pytest.mark.skipif(importlib.util.find_spec("sb3_contrib") is None,
                    reason="sb3_contrib not installed")
def test_recurrent_ppo_learns_briefly():
    from sb3_contrib import RecurrentPPO

    from crane_rl.training.factory import make_vec_env

    venv = make_vec_env(NOMINAL_CFG_PATH, n_envs=2, seed=0, vec="dummy")
    model = RecurrentPPO("MlpLstmPolicy", venv, n_steps=256, batch_size=64, seed=0, verbose=0,
                         device="cpu")
    model.learn(512)
    venv.close()


def test_same_rollout_interface_for_baseline_and_ppo():
    from stable_baselines3 import PPO

    from crane_rl.baselines.policies import ShaperPolicy
    from crane_rl.envs.crane_env import CraneEnv
    from crane_rl.evaluation.rollout import rollout
    from crane_rl.training.factory import make_vec_env

    venv = make_vec_env(NOMINAL_CFG_PATH, n_envs=2, seed=0, vec="dummy")
    ppo = PPO("MlpPolicy", venv, n_steps=256, batch_size=64, seed=0, device="cpu").learn(512)
    env = CraneEnv(NOMINAL_CFG_PATH)
    policies = [(ShaperPolicy(env.cfg, "zv"), "zv"), (ppo, "ppo")]
    if importlib.util.find_spec("sb3_contrib") is not None:  # recurrent: LSTM state passthrough
        from sb3_contrib import RecurrentPPO

        lstm = RecurrentPPO("MlpLstmPolicy", venv, n_steps=128, batch_size=64, seed=0,
                            device="cpu").learn(256)
        policies.append((lstm, "ppo_lstm"))
    venv.close()
    for policy, label in policies:
        traj = rollout(env, policy, seed=0, label=label)
        assert len(traj.u) >= 1
        assert "residual_max_deg" in traj.metrics or traj.metrics.get("failure")
        assert math.isfinite(traj.metrics["E_noregen_J"])
