"""crane_rl: overhead crane Gymnasium environment with DC motor and input-shaping baselines."""

import gymnasium

__version__ = "0.1.0"

ENV_ID = "CraneZV-v0"

if ENV_ID not in gymnasium.registry:
    gymnasium.register(id=ENV_ID, entry_point="crane_rl.envs.crane_env:CraneEnv")

__all__ = ["ENV_ID", "__version__"]
