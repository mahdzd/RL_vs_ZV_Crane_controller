"""Env factories for Stable-Baselines3 (interfaces only; no training here).

Observation normalization (``VecNormalize``) is **not** applied: the env already normalizes its
observations. Reward normalization is available behind ``normalize_reward`` (default off).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import gymnasium as gym
from gymnasium.wrappers import RecordEpisodeStatistics

from crane_rl.config import EnvConfig
from crane_rl.envs.crane_env import CraneEnv


def _single_thread_torch() -> None:
    """One torch thread per env worker (small MLPs; avoids oversubscription)."""
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass


def make_env(config_path: str | Path | EnvConfig, overrides: list[str] | None = None,
             seed: int = 0, rank: int = 0, record: bool = False,
             env_seed: int | None = None, shaping: dict[str, Any] | None = None,
             gamma: float = 0.99, shaping_swing: dict[str, Any] | None = None,
             base_command: dict[str, Any] | None = None) -> Callable[[], gym.Env]:
    """Thunk that builds a ``CraneEnv`` (+ optional ``PositionShapingWrapper``, D-042) wrapped
    in ``RecordEpisodeStatistics``, seeded with ``env_seed`` if given, else ``seed + rank``."""

    def _init() -> gym.Env:
        _single_thread_torch()
        s = env_seed if env_seed is not None else seed + rank
        base = CraneEnv(config_path, overrides, record=record)
        if base_command:
            import numpy as np

            from crane_rl.envs.wrappers import BaseCommandResidualWrapper

            base = BaseCommandResidualWrapper(base, np.load(base_command["path"]),
                                              float(base_command.get("scale", 0.25)))
        if shaping:
            from crane_rl.envs.wrappers import PositionShapingWrapper

            base = PositionShapingWrapper(base, float(shaping.get("eta", 1.0)),
                                          float(shaping.get("scale_m", 0.5)), gamma)
        if shaping_swing:
            from crane_rl.envs.wrappers import SwingShapingWrapper

            base = SwingShapingWrapper(base, float(shaping_swing.get("eta", 1.0)),
                                       float(shaping_swing.get("a_ref_deg", 5.0)), gamma)
        env = RecordEpisodeStatistics(base)
        env.reset(seed=s)
        env.action_space.seed(s)
        return env

    return _init


def make_vec_env(config_path: str | Path | EnvConfig, n_envs: int = 8, seed: int = 0,
                 vec: Literal["subproc", "dummy"] = "subproc",
                 overrides: list[str] | None = None, normalize_reward: bool = False,
                 gamma: float = 0.99, seeds: list[int] | None = None,
                 normalize_obs: bool = False, shaping: dict[str, Any] | None = None,
                 shaping_swing: dict[str, Any] | None = None,
                 base_command: dict[str, Any] | None = None) -> Any:
    """SB3 ``SubprocVecEnv`` / ``DummyVecEnv`` of ``n_envs`` crane envs, wrapped in ``VecMonitor``
    (and ``VecNormalize(norm_obs=False, norm_reward=True)`` if ``normalize_reward``).
    ``seeds``: one env seed per worker (e.g. from ``seed_sequence``); default ``seed + rank``.

    On Windows, ``subproc`` needs the calling script to be guarded by
    ``if __name__ == "__main__":`` (spawn start method).
    """
    from stable_baselines3.common.vec_env import (
        DummyVecEnv,
        SubprocVecEnv,
        VecMonitor,
        VecNormalize,
    )

    thunks = [make_env(config_path, overrides, seed, rank,
                       env_seed=None if seeds is None else seeds[rank], shaping=shaping,
                       gamma=gamma, shaping_swing=shaping_swing,
                       base_command=base_command) for rank in range(n_envs)]
    if vec == "subproc":
        venv = SubprocVecEnv(thunks)
    elif vec == "dummy":
        venv = DummyVecEnv(thunks)
    else:
        raise ValueError(f"vec must be 'subproc' or 'dummy', got {vec!r}")
    venv = VecMonitor(venv)
    if normalize_reward or normalize_obs:
        venv = VecNormalize(venv, norm_obs=normalize_obs, norm_reward=normalize_reward,
                            gamma=gamma)
    return venv
