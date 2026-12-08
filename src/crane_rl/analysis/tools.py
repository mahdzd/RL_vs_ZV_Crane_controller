"""Phase 1 tools: replay and noisy policies, disturbed rollouts, policy noise scale, feedback
gains of a trained actor, and the normalized excitation spectrum V(omega). SI units."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from crane_rl.baselines.policies import BaselinePolicy
from crane_rl.config import EnvConfig
from crane_rl.evaluation.trajectory import Trajectory


class ReplayPolicy(BaselinePolicy):
    """Open-loop replay of a recorded normalized action sequence (one value per control step).

    The env applies the same rate limit / filter / delay as during recording, so replaying the
    *applied* actions of an episode with the same plant reproduces it exactly.
    """

    name = "replay"

    def __init__(self, u: np.ndarray) -> None:
        self.u = np.asarray(u, dtype=np.float32).reshape(-1)

    def predict(self, obs: np.ndarray, state: Any = None, episode_start: Any = None,
                deterministic: bool = True) -> tuple[np.ndarray, None]:
        """Recorded action of the env's current step (0 after the end of the record)."""
        k = int(self.env.step_index)
        u = float(self.u[k]) if k < self.u.size else 0.0
        return np.array([u], dtype=np.float32), None


class NoisyPolicy(BaselinePolicy):
    """Deterministic action of ``model`` plus zero-mean Gaussian noise of std ``sigma`` [-].

    Noise comes from its own seeded generator (``reseed`` per episode).
    """

    name = "noisy"

    def __init__(self, model: Any, sigma: float, seed: int = 0) -> None:
        self.model = model
        self.sigma = float(sigma)
        self.rng = np.random.default_rng(seed)

    def reseed(self, seed: int) -> None:
        """Restart the noise generator."""
        self.rng = np.random.default_rng(seed)

    def predict(self, obs: np.ndarray, state: Any = None, episode_start: Any = None,
                deterministic: bool = True) -> tuple[np.ndarray, None]:
        """Deterministic action + N(0, sigma^2), clipped to [-1, 1]."""
        a, _ = self.model.predict(obs, deterministic=True)
        a = np.asarray(a, dtype=np.float64).reshape(-1)
        if self.sigma > 0:
            a = a + self.rng.normal(0.0, self.sigma, size=a.shape)
        return np.clip(a, -1.0, 1.0).astype(np.float32), None


def policy_action_std(model: Any, observations: np.ndarray, n_samples: int = 64) -> np.ndarray:
    """Empirical std of the stochastic policy's (clipped) action at each observation [-].

    Samples ``model.predict(obs, deterministic=False)`` ``n_samples`` times per observation and
    clips to the action bounds, so the result is the noise the env actually sees.
    """
    obs = np.asarray(observations, dtype=np.float32)
    out = np.zeros(len(obs))
    for k, o in enumerate(obs):
        batch = np.repeat(o[None, :], n_samples, axis=0)
        a, _ = model.predict(batch, deterministic=False)
        out[k] = float(np.std(np.clip(np.asarray(a).reshape(-1), -1.0, 1.0)))
    return out


def rollout_obs(env: Any, policy: Any, seed: int, options: dict[str, Any] | None = None,
                deterministic: bool = True, thetadot_kick: tuple[int, float] | None = None
                ) -> tuple[Trajectory, np.ndarray]:
    """One episode; returns the trajectory and the observation seen at each control step.

    ``thetadot_kick = (k, dthd)`` adds ``dthd`` [rad/s] to the payload rate just before control
    step ``k`` (a disturbance impulse; analysis-only access to the env's internal state).
    """
    base = env.unwrapped
    base.record = True
    obs, _ = env.reset(seed=seed, options=options)
    if isinstance(policy, BaselinePolicy):
        policy.reset(env)
    observations, done, k = [], False, 0
    while not done:
        if thetadot_kick is not None and k == thetadot_kick[0]:
            y = list(base._y)
            y[3] += float(thetadot_kick[1])
            base._y = tuple(y)
            obs = base._observe()
        observations.append(np.asarray(obs, dtype=np.float32).copy())
        action, _ = policy.predict(obs, deterministic=deterministic)
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        k += 1
    return base.get_trajectory(), np.asarray(observations)


def feedback_gains(model: Any, algo: str, observations: np.ndarray, cfg: EnvConfig
                   ) -> dict[str, np.ndarray]:
    """Gradients of the deterministic action w.r.t. the physical states along a trajectory.

    Returns ``du/dx`` [V/m], ``du/dxdot`` [V s/m], ``du/dtheta`` [V/rad], ``du/dthetadot``
    [V s/rad] (normalized action times V_max), one value per control step. Open-loop policies
    (no state in the observation) return zeros. Actions at the +-1 bound get zero gain (the env
    clips them).
    """
    import torch

    n = len(observations)
    zeros = {k: np.zeros(n) for k in ("x", "xdot", "theta", "thetadot")}
    if cfg.obs.mode != "full":
        return zeros
    obs_t = torch.tensor(np.asarray(observations, dtype=np.float32), requires_grad=True)
    pol = model.policy
    if algo == "ppo":
        dist = pol.get_distribution(obs_t)
        a = dist.distribution.mean
        active = (a.detach().abs() < 1.0).float()
    elif algo == "sac":
        a = pol.actor(obs_t, deterministic=True)
        active = torch.ones_like(a)
    else:  # td3 / ddpg
        a = pol.actor(obs_t)
        active = torch.ones_like(a)
    grad = torch.autograd.grad(a.sum(), obs_t)[0].numpy()
    act = active.numpy().reshape(-1)
    sc, D, Vm = cfg.obs.scales, abs(cfg.task.x_target - cfg.task.x0), cfg.motor.V_max
    return {
        "x": Vm * act * (grad[:, 0] / sc.x - grad[:, 4] / D),
        "xdot": Vm * act * grad[:, 1] / sc.xdot,
        "theta": Vm * act * grad[:, 2] / sc.theta,
        "thetadot": Vm * act * grad[:, 3] / sc.thetadot,
    }


def excitation_spectrum_normalized(a: np.ndarray, dt: float, omegas: np.ndarray, zeta: float
                                   ) -> np.ndarray:
    """``V(omega) = |int_0^T a e^{zeta omega tau} e^{j omega_d tau} dtau| / int_0^T |a| dtau``.

    ``a``: trolley acceleration samples [m/s^2] at step ``dt`` [s] (ZOH); ``omegas`` [rad/s].
    Dimensionless; 0 at a frequency the command does not excite (a shaper notch), and <= ~1.
    """
    a = np.asarray(a, dtype=float)
    t0 = np.arange(a.size) * dt
    norm = float(np.sum(np.abs(a)) * dt)
    out = np.zeros(len(omegas))
    for j, w in enumerate(omegas):
        s = complex(zeta * w, w * math.sqrt(1.0 - zeta * zeta))
        weights = np.exp(s * t0) * ((np.exp(s * dt) - 1.0) / s)
        out[j] = abs(np.sum(a * weights)) / norm if norm > 0 else math.nan
    return out
