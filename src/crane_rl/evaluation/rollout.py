"""Run any policy (SB3 model or baseline) in the env and collect a :class:`Trajectory`."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from crane_rl.config import EnvConfig
from crane_rl.evaluation.trajectory import Trajectory

__all__ = ["Trajectory", "evaluate", "rollout"]


def rollout(env: Any, policy: Any, seed: int, options: dict[str, Any] | None = None,
            label: str = "", deterministic: bool = True) -> Trajectory:
    """Run one episode and return its trajectory (metrics in ``traj.metrics``).

    ``policy`` is anything with ``predict(obs, state, episode_start, deterministic)``. Baselines
    (:class:`~crane_rl.baselines.policies.BaselinePolicy`) are reset with the env after
    ``env.reset``. Recurrent policy state is passed through generically. ``deterministic``
    is forwarded to ``predict`` (False samples from a stochastic policy).
    """
    from crane_rl.baselines.policies import BaselinePolicy

    base = env.unwrapped
    base.record = True
    obs, _ = env.reset(seed=seed, options=options)
    if isinstance(policy, BaselinePolicy):
        policy.reset(env)
    state = None
    episode_start = np.ones((1,), dtype=bool)
    done = False
    while not done:
        action, state = policy.predict(obs, state=state, episode_start=episode_start,
                                       deterministic=deterministic)
        obs, _, terminated, truncated, _ = env.step(action)
        episode_start = np.zeros((1,), dtype=bool)
        done = terminated or truncated
    traj = base.get_trajectory()
    traj.label = label
    return traj


def evaluate(env_cfg: EnvConfig, policy_factory: Callable[[EnvConfig], Any], seeds: list[int],
             params_list: list[dict[str, Any] | None] | None = None,
             label: str = "") -> pd.DataFrame:
    """Evaluate a policy over seeds x parameter sets; one row of metrics per episode.

    ``policy_factory(env_cfg)`` returns a fresh policy. ``params_list`` entries go to
    ``reset(options={"params": ...})`` (``None`` = sampled/nominal parameters).
    """
    from crane_rl.envs.crane_env import CraneEnv

    env = CraneEnv(env_cfg, record=True)
    rows = []
    for params in params_list or [None]:
        for seed in seeds:
            policy = policy_factory(env_cfg)
            options = {"params": {k: v for k, v in params.items() if k != "omega_ratio"}} \
                if params else None
            traj = rollout(env, policy, seed, options, label)
            row = {"controller": label, "seed": seed}
            row.update({k: v for k, v in traj.metrics.items() if k != "params"})
            row["l_m"] = traj.params["l"]
            row["mp_kg"] = traj.params["mp"]
            row["omega_ratio"] = traj.params["omega_ratio"]
            rows.append(row)
    return pd.DataFrame(rows)
