"""Backward-compatible shim: PPO training is the algorithm-agnostic :mod:`train_agent`."""

from crane_rl.training.train_agent import train

__all__ = ["train"]
