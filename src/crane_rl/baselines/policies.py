"""Env-facing baseline "agents" with an SB3-compatible ``predict`` signature."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np

from crane_rl.baselines.profiles import Reference, make_reference
from crane_rl.baselines.shapers import make_shaper
from crane_rl.baselines.tracking import (
    FeedforwardTable,
    TrackingGains,
    build_feedforward,
    load_tracking_gains,
    tracking_action,
)
from crane_rl.config import EnvConfig, compute_derived


class BaselinePolicy:
    """Base class: ``reset(env)`` at episode start, then ``predict`` each step."""

    name = "baseline"

    def reset(self, env: Any) -> None:
        """Bind to the (possibly wrapped) env at the start of an episode."""
        self.env = env.unwrapped

    def predict(self, obs: np.ndarray, state: Any = None, episode_start: Any = None,
                deterministic: bool = True) -> tuple[np.ndarray, None]:
        """Return ``(action, None)`` like an SB3 policy."""
        raise NotImplementedError


class ShaperPolicy(BaselinePolicy):
    """Unshaped / ZV / ZVD reference tracked by the PD + feedforward voltage controller.

    The controller reads the true trolley state from ``env.unwrapped`` (a real trolley servo
    measures its own position and velocity); it never uses theta. The shaper is designed at
    ``design_omega`` [rad/s] (default: nominal omega_n of ``env_cfg``) with the nominal zeta, and
    the feedforward uses nominal parameters even if the episode plant is randomized.
    """

    def __init__(self, env_cfg: EnvConfig, shaper_name: Literal["unshaped", "zv", "zvd"],
                 gains: TrackingGains | None = None, design_omega: float | None = None,
                 fit_to_horizon: bool = True) -> None:
        self.cfg = env_cfg
        self.name = shaper_name
        self.gains = gains if gains is not None else load_tracking_gains()
        d = compute_derived(env_cfg)
        self.design_omega = d.omega_n_nominal if design_omega is None else float(design_omega)
        self.shaper = make_shaper(shaper_name, self.design_omega, env_cfg.plant.zeta)
        self.fit_to_horizon = fit_to_horizon
        self.reference: Reference | None = None
        self.ff: FeedforwardTable | None = None

    def reset(self, env: Any) -> None:
        """Build the reference for this episode's horizon and bind the env for state access."""
        super().reset(env)
        T_move = self.env.T_move
        self.reference = make_reference(self.cfg, self.shaper, T_move, self.fit_to_horizon)
        n_steps = int(round(T_move / self.cfg.sim.dt_ctrl))
        self.ff = build_feedforward(self.cfg, self.reference, n_steps)

    def predict(self, obs: np.ndarray, state: Any = None, episode_start: Any = None,
                deterministic: bool = True) -> tuple[np.ndarray, None]:
        """Tracking action for the env's current step."""
        if self.ff is None:
            raise RuntimeError("call reset(env) before predict()")
        x, xd = float(self.env.state[0]), float(self.env.state[1])
        u = tracking_action(self.env.step_index, x, xd, self.ff, self.gains,
                            self.cfg.motor.V_max)
        return np.array([u], dtype=np.float32), None


class ZeroPolicy(BaselinePolicy):
    """Always outputs zero voltage."""

    name = "zero"

    def predict(self, obs: np.ndarray, state: Any = None, episode_start: Any = None,
                deterministic: bool = True) -> tuple[np.ndarray, None]:
        """Zero action."""
        return np.zeros(1, dtype=np.float32), None


class RandomPolicy(BaselinePolicy):
    """Uniform random actions in [-1, 1] from its own seeded generator."""

    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def predict(self, obs: np.ndarray, state: Any = None, episode_start: Any = None,
                deterministic: bool = True) -> tuple[np.ndarray, None]:
        """Random action."""
        return self.rng.uniform(-1.0, 1.0, size=1).astype(np.float32), None


def oracle_omega(l: float, g: float) -> float:  # noqa: E741
    """Natural frequency [rad/s] of a pendulum of length ``l`` [m]."""
    return math.sqrt(g / l)


def make_baseline(name: str, env_cfg: EnvConfig, gains: TrackingGains | None = None,
                  design_omega: float | None = None, seed: int = 0) -> BaselinePolicy:
    """Baseline by name: ``unshaped`` | ``zv`` | ``zvd`` | ``zero`` | ``random``."""
    if name in ("unshaped", "zv", "zvd"):
        return ShaperPolicy(env_cfg, name, gains, design_omega)  # type: ignore[arg-type]
    if name == "zero":
        return ZeroPolicy()
    if name == "random":
        return RandomPolicy(seed)
    raise ValueError(f"unknown baseline {name!r}")
