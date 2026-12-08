"""D-055: asymmetric actor-critic policies (time-only actor, full-state critic)."""

from __future__ import annotations

import numpy as np
import pytest
import torch as th
from stable_baselines3 import PPO, SAC

from crane_rl.config import load_env_config
from crane_rl.envs.crane_env import CraneEnv
from crane_rl.training.asym import TIME_INDEX, AsymActorCriticPolicy, AsymSACPolicy
from crane_rl.envs.observations import observation_names


@pytest.mark.parametrize("cls,pol,kw", [(SAC, AsymSACPolicy, {"learning_starts": 10}),
                                        (PPO, AsymActorCriticPolicy,
                                         {"n_steps": 64, "batch_size": 32})])
def test_actor_sees_time_only(cls, pol, kw):
    cfg = load_env_config("configs/env/crane_nominal.yaml",
                          reward_config="configs/reward/shared_v6.yaml")
    assert observation_names(cfg)[TIME_INDEX] == "tau_rem"
    env = CraneEnv(cfg)
    m = cls(pol, env, seed=0, device="cpu", **kw)
    m.learn(200)
    o = env.observation_space.sample()[None].astype(np.float32)
    o2 = o.copy()
    o2[0, [i for i in range(o.shape[1]) if i != TIME_INDEX]] += 3.0
    a1 = m.predict(o, deterministic=True)[0]
    a2 = m.predict(o2, deterministic=True)[0]
    assert np.allclose(a1, a2)  # state does not reach the actor
    if cls is PPO:  # the critic does see the state
        d = (m.policy.predict_values(th.tensor(o)) - m.policy.predict_values(th.tensor(o2)))
        assert float(d.abs().max()) > 0
