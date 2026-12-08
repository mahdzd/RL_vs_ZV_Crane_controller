"""Base reference profiles and shaped references (pure functions, SI units).

Sampling convention: an acceleration array ``a`` has one value per physics interval
``[k dt, (k+1) dt)`` equal to the **cell average** of the continuous profile (so sums are exact
and the reference ends exactly at rest). The velocity is the exact cumulative sum
``v_k = sum_{j<k} a_j dt`` (samples at ``t_k = k dt``) and the position is the trapezoidal
integral of ``v``, which is exact for this piecewise-linear velocity. The shaper is applied to the
reference acceleration; velocity and position follow by the same integration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from crane_rl.baselines.shapers import Shaper, delays_in_samples
from crane_rl.config import BaseProfileParams, EnvConfig, compute_derived

_EPS_T = 1e-9


def _cell_average(v_of_t, T: float, dt: float) -> np.ndarray:
    n = int(math.ceil(T / dt - _EPS_T))
    t = np.arange(n + 1) * dt
    v = v_of_t(np.minimum(t, T))
    return np.diff(v) / dt


def trapezoidal(D: float, v_max: float, a_max: float, dt: float) -> np.ndarray:
    """Acceleration samples [m/s^2] of a trapezoidal-velocity rest-to-rest move of ``D`` [m].

    Falls back to a triangular profile if ``v_max`` [m/s] is not reached with ``a_max`` [m/s^2].
    """
    sgn, D = math.copysign(1.0, D), abs(D)
    if D >= v_max**2 / a_max:
        v_pk, t_a = v_max, v_max / a_max
        T = D / v_max + t_a
    else:
        t_a = math.sqrt(D / a_max)
        v_pk, T = a_max * t_a, 2.0 * t_a

    def vel(t: np.ndarray) -> np.ndarray:
        return np.where(t < t_a, a_max * t,
                        np.where(t <= T - t_a, v_pk, np.maximum(a_max * (T - t), 0.0)))

    return sgn * _cell_average(vel, T, dt)


def min_jerk(D: float, T: float, dt: float) -> np.ndarray:
    """Acceleration samples [m/s^2] of a minimum-jerk move of ``D`` [m] in ``T`` [s]."""

    def vel(t: np.ndarray) -> np.ndarray:
        s = t / T
        return D / T * (30 * s**2 - 60 * s**3 + 30 * s**4)

    return _cell_average(vel, T, dt)


def base_acceleration(D: float, bp: BaseProfileParams, dt: float, time_scale: float = 1.0
                      ) -> np.ndarray:
    """Base profile acceleration, optionally time-compressed by ``time_scale`` >= 1.

    Compression by ``s`` keeps the profile shape: ``v_max -> s v_max``, ``a_max -> s^2 a_max``
    (min-jerk: ``T -> T / s``), so the duration becomes ``T_base / s``.
    """
    s = time_scale
    if bp.type == "trapezoidal":
        return trapezoidal(D, bp.v_max * s, bp.a_max * s * s, dt)
    if bp.type == "min_jerk":
        assert bp.T is not None
        return min_jerk(D, bp.T / s, dt)
    raise ValueError(f"unknown base profile {bp.type!r}")


def integrate_acceleration(a: np.ndarray, dt: float, x0: float = 0.0
                           ) -> tuple[np.ndarray, np.ndarray]:
    """Velocity and position samples (length ``len(a) + 1``) from cell-average accelerations."""
    v = np.concatenate(([0.0], np.cumsum(a) * dt))
    x = x0 + np.concatenate(([0.0], np.cumsum(0.5 * (v[1:] + v[:-1])) * dt))
    return v, x


@dataclass(frozen=True)
class Reference:
    """Shaped reference sampled at the physics rate.

    ``t`` [s] (length N+1), ``a_ref`` [m/s^2] (length N+1, last entry 0; entry k applies on
    ``[t_k, t_{k+1})``), ``v_ref`` [m/s], ``x_ref`` [m]; ``time_scale`` is the base-profile
    compression used to fit the horizon (1.0 = none); ``shaper`` the shaper used.
    """

    t: np.ndarray
    a_ref: np.ndarray
    v_ref: np.ndarray
    x_ref: np.ndarray
    time_scale: float
    shaper: Shaper

    @property
    def dt(self) -> float:
        """Sample step [s]."""
        return float(self.t[1] - self.t[0])


def make_reference(cfg: EnvConfig, shaper: Shaper, T_move: float | None = None,
                   fit_to_horizon: bool = True) -> Reference:
    """Build the shaped reference for ``cfg``'s task, padded with rest up to ``T_move`` [s].

    If the shaped move (base duration + last shaper delay) does not fit into ``T_move`` and
    ``fit_to_horizon`` is true, the base profile is time-compressed just enough to fit
   . Otherwise a ``ValueError`` is raised.
    """
    dt = cfg.sim.dt_phys
    d = compute_derived(cfg)
    T_move = d.T_move if T_move is None else T_move
    N = int(round(T_move / dt))
    delay = int(delays_in_samples(shaper, dt)[-1])
    scale = 1.0
    a_base = base_acceleration(d.D, cfg.task.base_profile, dt)
    if len(a_base) + delay > N:
        if not fit_to_horizon:
            raise ValueError("shaped reference does not fit into the move horizon")
        T_avail = (N - delay) * dt
        if T_avail <= 0:
            raise ValueError("shaper duration exceeds the move horizon")
        scale = d.T_base / T_avail
        a_base = base_acceleration(d.D, cfg.task.base_profile, dt, scale)
        while len(a_base) + delay > N:  # guard against ceil rounding
            scale *= 1.0 + 1e-6
            a_base = base_acceleration(d.D, cfg.task.base_profile, dt, scale)
    a = np.zeros(N + 1)
    for A, k in zip(shaper.amplitudes, delays_in_samples(shaper, dt), strict=True):
        a[k:k + len(a_base)] += A * a_base
    v, x = integrate_acceleration(a[:N], dt, cfg.task.x0)
    t = np.arange(N + 1) * dt
    return Reference(t, a, v, x, scale, shaper)
