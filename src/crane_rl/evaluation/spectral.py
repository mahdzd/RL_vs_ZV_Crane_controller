"""Spectral "ZV-ness" metrics.

For a linear pendulum driven by trolley acceleration ``a(t)``, the residual oscillation after the
move is proportional to ``X(omega_n, zeta) = | int_0^T a(tau) exp(zeta omega_n tau)
exp(j omega_d tau) dtau |``. A command that cancels the mode has ``X = 0`` (ZV notch).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import find_peaks

PULSE_SMOOTH_SIGMA = 0.05  # [s] Gaussian smoothing of the acceleration before onset detection
PULSE_PROMINENCE = 0.2  # secondary peak prominence relative to the zero-lag value


def excitation(a: np.ndarray, dt: float, omega_n: float, zeta: float = 0.0) -> float:
    """``X(omega_n, zeta)`` [m/s] for acceleration samples ``a`` [m/s^2] at step ``dt`` [s].

    Samples are treated as constant over each interval and integrated exactly over it.
    """
    a = np.asarray(a, dtype=float)
    s = complex(zeta * omega_n, omega_n * math.sqrt(1.0 - zeta * zeta))
    t0 = np.arange(len(a)) * dt
    # exact integral of exp(s tau) over [t_k, t_k + dt]
    weights = np.exp(s * t0) * ((np.exp(s * dt) - 1.0) / s)
    return float(abs(np.sum(a * weights)))


def excitation_spectrum(a: np.ndarray, dt: float, omegas: np.ndarray, zeta: float = 0.0
                        ) -> np.ndarray:
    """``|X(omega)|`` over a grid of frequencies ``omegas`` [rad/s]."""
    return np.array([excitation(a, dt, float(w), zeta) for w in np.asarray(omegas)])


def zv_excitation(a: np.ndarray, a_unshaped: np.ndarray, dt: float, omega_n: float,
                  zeta: float) -> float:
    """Excitation of ``a`` at the true ``omega_n`` normalized by the unshaped reference's.

    Unshaped reference = 1 by definition; perfect ZV-like cancellation = 0.
    """
    x_ref = excitation(a_unshaped, dt, omega_n, zeta)
    return excitation(a, dt, omega_n, zeta) / x_ref if x_ref > 0 else float("nan")


def _gauss_smooth(y: np.ndarray, sigma_samples: float) -> np.ndarray:
    if sigma_samples < 0.5:
        return y
    half = int(math.ceil(4 * sigma_samples))
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma_samples) ** 2)
    return np.convolve(y, k / k.sum(), mode="same")


def pulse_split(a: np.ndarray, dt: float, T_move: float) -> float:
    """EXPLORATORY: time [s] between acceleration pulses in the first half of the move.

    Takes the positive part of the acceleration over ``[0, T_move/2)``, smooths it
    (sigma = 50 ms), keeps the positive part of its derivative (pulse onsets), and returns the lag
    of the first secondary autocorrelation peak. For a ZV-shaped command this is ~T_d/2. Returns
    NaN if no peak has prominence >= 0.2 of the zero-lag value. Using pulse onsets rather than the
    raw pulses avoids a flat-topped correlation when the two pulses have different lengths
   .
    """
    n = int(round(0.5 * T_move / dt))
    ap = np.maximum(np.asarray(a[:n], dtype=float), 0.0)
    if not np.any(ap > 0):
        return float("nan")
    onset = np.maximum(np.diff(_gauss_smooth(ap, PULSE_SMOOTH_SIGMA / dt)), 0.0)
    r = np.correlate(onset, onset, mode="full")[len(onset) - 1:]
    if r[0] <= 0:
        return float("nan")
    peaks, _ = find_peaks(r[1:], prominence=PULSE_PROMINENCE * r[0])
    if len(peaks) == 0:
        return float("nan")
    return float((peaks[0] + 1) * dt)
