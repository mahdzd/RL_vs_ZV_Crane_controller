"""Action processing applied inside the env (each step off by default).

Order: (1) pure delay FIFO of ``delay_steps`` (initially zeros), (2) rate limit
``|u_k - u_{k-1}| <= rate_limit``, (3) first-order low-pass with time constant ``lowpass_tau``
(exact zero-order-hold discretization).
"""

from __future__ import annotations

import math
from collections import deque

import gymnasium as gym


class ActionProcessor:
    """Stateful delay / rate-limit / low-pass chain on the normalized action."""

    def __init__(self, delay_steps: int, rate_limit: float | None, lowpass_tau: float | None,
                 dt_ctrl: float) -> None:
        """Args: ``delay_steps`` [steps], ``rate_limit`` [-/step], ``lowpass_tau`` [s],
        ``dt_ctrl`` [s]."""
        self.delay_steps = int(delay_steps)
        self.rate_limit = rate_limit
        self.alpha = None if lowpass_tau is None else 1.0 - math.exp(-dt_ctrl / lowpass_tau)
        self.reset()

    def reset(self, delay_steps: int | None = None) -> None:
        """Clear the filter state (optionally changing the delay)."""
        if delay_steps is not None:
            self.delay_steps = int(delay_steps)
        self._fifo: deque[float] = deque([0.0] * self.delay_steps)
        self._prev = 0.0
        self._lp = 0.0

    def __call__(self, u: float) -> float:
        """Process one (already clipped) action; returns the applied action."""
        if self.delay_steps > 0:
            self._fifo.append(u)
            u = self._fifo.popleft()
        if self.rate_limit is not None:
            du = min(max(u - self._prev, -self.rate_limit), self.rate_limit)
            u = self._prev + du
        self._prev = u
        if self.alpha is not None:
            self._lp += self.alpha * (u - self._lp)
            u = self._lp
        return u



class PositionShapingWrapper(gym.Wrapper):
    """Position-only potential shaping on top of any reward (D-042, Phase 2 plan 2.4).

    r += eta (gamma Phi(s') - Phi(s)), Phi = -ln(1 + |x_target - x| / scale_m) [-], with
    Phi(s') := 0 on any termination (arrival after the hold, or failure). Applied on the decision
    steps only (the hold is inside the final step). The discounted shaping sum telescopes to
    -Phi(s0) for every trajectory. ``info["reward_terms"]["shaping_x"]`` carries the term.
    """

    def __init__(self, env: gym.Env, eta: float = 1.0, scale_m: float = 0.5,
                 gamma: float = 0.998) -> None:
        super().__init__(env)
        self.eta, self.scale, self.gamma = float(eta), float(scale_m), float(gamma)
        self._phi = 0.0

    def phi(self) -> float:
        """Phi of the current (true) trolley position."""
        b = self.env.unwrapped
        return -math.log1p(abs(b.cfg.task.x_target - float(b.state[0])) / self.scale)

    def reset(self, **kwargs):  # noqa: ANN003, ANN201
        """Reset and remember Phi(s0)."""
        out = self.env.reset(**kwargs)
        self._phi = self.phi()
        return out

    def step(self, action):  # noqa: ANN001, ANN201
        """Base step plus the shaping term."""
        obs, r, term, trunc, info = self.env.step(action)
        phi1 = 0.0 if (term or trunc) else self.phi()
        sh = self.eta * (self.gamma * phi1 - self._phi)
        self._phi = phi1
        terms = dict(info.get("reward_terms") or {})
        terms["shaping_x"] = sh
        info["reward_terms"] = terms
        return obs, float(r) + sh, term, trunc, info



class SwingShapingWrapper(gym.Wrapper):
    """Potential-based swing shaping (D-044, arm T3): r += eta (gamma Phi(s') - Phi(s)),
    Phi = -(A / A_ref)^2, A = sqrt(theta^2 + (thetadot/omega_n)^2) [rad], A_ref [deg]; Phi(s') = 0
    on termination. Policy-invariant (Ng et al. 1999). ``info["reward_terms"]["shaping_swing"]``.
    """

    def __init__(self, env: gym.Env, eta: float = 1.0, a_ref_deg: float = 5.0,
                 gamma: float = 0.998) -> None:
        super().__init__(env)
        self.eta, self.a_ref, self.gamma = float(eta), math.radians(a_ref_deg), float(gamma)
        self._phi = 0.0

    def phi(self) -> float:
        """Phi of the current (true) swing state."""
        b = self.env.unwrapped
        th, thd = float(b.state[2]), float(b.state[3])
        wn = b.d_nom.omega_n_nominal
        return -((th * th + (thd / wn) ** 2) / self.a_ref ** 2)

    def reset(self, **kwargs):  # noqa: ANN003, ANN201
        """Reset and remember Phi(s0)."""
        out = self.env.reset(**kwargs)
        self._phi = self.phi()
        return out

    def step(self, action):  # noqa: ANN001, ANN201
        """Base step plus the swing shaping term."""
        obs, r, term, trunc, info = self.env.step(action)
        phi1 = 0.0 if (term or trunc) else self.phi()
        sh = self.eta * (self.gamma * phi1 - self._phi)
        self._phi = phi1
        terms = dict(info.get("reward_terms") or {})
        terms["shaping_swing"] = sh
        info["reward_terms"] = terms
        return obs, float(r) + sh, term, trunc, info


class BaseCommandResidualWrapper(gym.Wrapper):
    """Residual RL on a fixed open-loop base command (D-053 arm R1): the applied normalized
    action is ``clip(u_base[k] + scale * a_k, -1, 1)`` with ``k`` the env's control step and
    ``a_k`` in [-1, 1] the policy output (``scale`` 0.25 = +-6 V). The observation is unchanged."""

    def __init__(self, env: gym.Env, u_base, scale: float = 0.25) -> None:  # noqa: ANN001
        super().__init__(env)
        import numpy as np

        self.u_base = np.asarray(u_base, dtype=float).reshape(-1)
        self.scale = float(scale)

    def step(self, action):  # noqa: ANN001, ANN201
        """Apply base + scaled residual."""
        import numpy as np

        k = int(self.env.unwrapped.step_index)
        ub = self.u_base[min(k, len(self.u_base) - 1)]
        a = float(np.clip(np.asarray(action, dtype=float).reshape(-1)[0], -1.0, 1.0))
        u = float(np.clip(ub + self.scale * a, -1.0, 1.0))
        return self.env.step(np.array([u], dtype=np.float32))
