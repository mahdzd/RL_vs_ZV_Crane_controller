"""Seeding helpers for scripts (the env itself only uses ``self.np_random``)."""

from __future__ import annotations

import numpy as np


def set_global_seeds(seed: int) -> None:
    """Seed NumPy's legacy global RNG and torch (if installed). For scripts only."""
    np.random.seed(seed)  # noqa: NPY002  (legacy global seeding is the point here)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def seed_sequence(base_seed: int, n: int) -> list[int]:
    """``n`` independent 32-bit seeds derived from ``base_seed`` (for vector envs)."""
    ss = np.random.SeedSequence(base_seed)
    return [int(s.generate_state(1)[0]) for s in ss.spawn(n)]
