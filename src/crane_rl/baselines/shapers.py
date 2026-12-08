"""Classical input shapers (ZV, ZVD) and their analytical sensitivity (pure functions)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Shaper:
    """Impulse sequence: ``amplitudes`` (sum to 1) at ``times`` [s] (``times[0] = 0``)."""

    amplitudes: np.ndarray
    times: np.ndarray
    name: str

    @property
    def duration(self) -> float:
        """Time of the last impulse [s]."""
        return float(self.times[-1])


def _ratio_and_period(omega_n: float, zeta: float) -> tuple[float, float]:
    if not 0.0 <= zeta < 1.0:
        raise ValueError("zeta must satisfy 0 <= zeta < 1")
    K = math.exp(-zeta * math.pi / math.sqrt(1.0 - zeta * zeta))
    T_d = 2.0 * math.pi / (omega_n * math.sqrt(1.0 - zeta * zeta))
    return K, T_d


def unshaped() -> Shaper:
    """Identity shaper: a single unit impulse at t = 0."""
    return Shaper(np.array([1.0]), np.array([0.0]), "unshaped")


def zv(omega_n: float, zeta: float) -> Shaper:
    """Zero-vibration shaper for natural frequency ``omega_n`` [rad/s] and damping ``zeta``.

    ``A = [1, K] / (1 + K)``, ``t = [0, T_d / 2]``.
    """
    K, T_d = _ratio_and_period(omega_n, zeta)
    return Shaper(np.array([1.0, K]) / (1.0 + K), np.array([0.0, T_d / 2.0]), "zv")


def zvd(omega_n: float, zeta: float) -> Shaper:
    """Zero-vibration-and-derivative shaper.

    ``A = [1, 2K, K^2] / (1+K)^2``, ``t = [0, T_d/2, T_d]``.
    """
    K, T_d = _ratio_and_period(omega_n, zeta)
    return Shaper(np.array([1.0, 2.0 * K, K * K]) / (1.0 + K) ** 2,
                  np.array([0.0, T_d / 2.0, T_d]), "zvd")


def make_shaper(name: str, omega_n: float, zeta: float) -> Shaper:
    """Shaper by name: ``unshaped`` | ``zv`` | ``zvd``."""
    if name == "unshaped":
        return unshaped()
    if name == "zv":
        return zv(omega_n, zeta)
    if name == "zvd":
        return zvd(omega_n, zeta)
    raise ValueError(f"unknown shaper {name!r}")


def delays_in_samples(shaper: Shaper, dt: float) -> np.ndarray:
    """Impulse delays rounded to the nearest sample (timing error <= dt/2)."""
    return np.rint(shaper.times / dt).astype(int)


def convolve(signal: np.ndarray, dt: float, shaper: Shaper) -> np.ndarray:
    """Convolve a sampled ``signal`` (step ``dt`` [s]) with the shaper's impulses.

    Each impulse is placed at ``round(t_i / dt)`` samples (at dt = 5 ms the timing error is at most
    2.5 ms). Output length = ``len(signal) + last delay``.
    """
    delays = delays_in_samples(shaper, dt)
    out = np.zeros(len(signal) + int(delays[-1]))
    for A, k in zip(shaper.amplitudes, delays, strict=True):
        out[k:k + len(signal)] += A * signal
    return out


def residual_vibration_ratio(shaper: Shaper, omega: float, zeta: float) -> float:
    """Classic percentage residual vibration V(omega, zeta) of a shaper (1 = unshaped).

    ``V = exp(-zeta omega t_n) sqrt(C^2 + S^2)`` with
    ``C = sum A_i exp(zeta omega t_i) cos(omega_d t_i)``,
    ``S = sum A_i exp(zeta omega t_i) sin(omega_d t_i)``, ``omega_d = omega sqrt(1 - zeta^2)``.
    """
    A, t = shaper.amplitudes, shaper.times
    omega_d = omega * math.sqrt(1.0 - zeta * zeta)
    w = A * np.exp(zeta * omega * t)
    C = float(np.sum(w * np.cos(omega_d * t)))
    S = float(np.sum(w * np.sin(omega_d * t)))
    return math.exp(-zeta * omega * t[-1]) * math.hypot(C, S)
