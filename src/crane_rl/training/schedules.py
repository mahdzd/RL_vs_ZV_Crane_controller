"""Learning-rate schedules (SB3 convention: argument = remaining progress, 1 -> 0)."""

from __future__ import annotations

from collections.abc import Callable


def linear_schedule(initial: float) -> Callable[[float], float]:
    """Linear decay from ``initial`` to 0 over training."""

    def f(progress_remaining: float) -> float:
        return progress_remaining * initial

    return f


def constant_schedule(value: float) -> Callable[[float], float]:
    """Constant value."""

    def f(progress_remaining: float) -> float:
        return value

    return f


def make_schedule(kind: str, value: float) -> Callable[[float], float]:
    """``linear`` | ``constant``."""
    if kind == "linear":
        return linear_schedule(value)
    if kind == "constant":
        return constant_schedule(value)
    raise ValueError(f"unknown schedule {kind!r}")
