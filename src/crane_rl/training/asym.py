"""Asymmetric actor-critic policies (D-055): the actor sees only the remaining-time entry of the
full observation (an open-loop, feedforward policy), the critic sees the full state.

Implemented as a policy architecture on top of the stock SB3 algorithms (no algorithm change):
the actor's features extractor multiplies the observation by a 0/1 mask, so the input size is
unchanged and every other part of SB3 works as usual. Only ``tau_rem`` (index 5 of the ``full``
observation) passes the mask; energy used and the previous action are masked too, since they
depend on the plant state.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import torch as th
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.sac.policies import Actor, SACPolicy

TIME_INDEX = 5  # tau_rem in the 'full' observation (crane_rl.envs.observations)


class MaskExtractor(BaseFeaturesExtractor):
    """Flatten and keep only the masked-in entries (others set to 0)."""

    def __init__(self, observation_space: gym.spaces.Box, keep: tuple[int, ...] = (TIME_INDEX,)
                 ) -> None:
        n = int(np.prod(observation_space.shape))
        super().__init__(observation_space, n)
        mask = th.zeros(n)
        mask[list(keep)] = 1.0
        self.register_buffer("mask", mask)

    def forward(self, observations: th.Tensor) -> th.Tensor:
        """Masked, flattened observation."""
        return th.flatten(observations, start_dim=1) * self.mask


class AsymSACPolicy(SACPolicy):
    """SAC policy whose actor sees only time; critics see the full observation."""

    def make_actor(self, features_extractor: Any = None) -> Actor:
        """Actor with a time-only mask extractor."""
        kwargs = self._update_features_extractor(self.actor_kwargs,
                                                 MaskExtractor(self.observation_space))
        return Actor(**kwargs).to(self.device)


class AsymActorCriticPolicy(ActorCriticPolicy):
    """PPO policy whose actor (pi) sees only time; the value function sees the full observation."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["share_features_extractor"] = False
        super().__init__(*args, **kwargs)
        self.pi_features_extractor = MaskExtractor(self.observation_space)


ASYM_POLICIES = {"sac": AsymSACPolicy, "ppo": AsymActorCriticPolicy}
