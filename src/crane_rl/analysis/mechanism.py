"""Mechanism analysis of rest-to-rest moves (final-review plan, D-045, Section 4.1-4.2).

All functions are pure and take a recorded :class:`~crane_rl.evaluation.trajectory.Trajectory`.
Linear pendulum theory: for ``l thdd + g th = -xdd`` started at rest, the free swing after the
move has amplitude ``|A(j omega)| / (l omega) = |A(j omega)| omega / g`` [rad], where
``A(j omega) = int a(t) e^{j omega t} dt`` is the transform of the **full** trolley acceleration,
including the braking impulse ``-v_b delta(t - T_move)``. ``R(omega) = |A| omega / g`` is
therefore the predicted residual [rad] of the same command on a pendulum of frequency omega
(the cable-length sweep with a fixed command), and its zero at omega_n is necessary for a low
residual, whatever produced the command.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def full_acceleration(tr: Any) -> tuple[np.ndarray, float]:
    """Trolley acceleration over the move [m/s^2] with the brake impulse appended as one
    sample of ``-v_b / dt``; returns ``(a, dt)`` with ``dt`` the physics step [s]."""
    mv = np.asarray(tr.move_mask, bool)
    dt = float(tr.t[1] - tr.t[0])
    a = np.asarray(tr.xddot, float)[mv]
    v_b = float(np.asarray(tr.xdot, float)[mv][-1])
    return np.concatenate((a, [-v_b / dt])), dt


def transform(a: np.ndarray, dt: float, omegas: np.ndarray) -> np.ndarray:
    """``A(j omega) = sum a_k e^{j omega t_k} dt`` (ZOH-exact per sample) [m/s]."""
    t0 = np.arange(a.size) * dt
    out = np.zeros(len(omegas), dtype=complex)
    for i, w in enumerate(omegas):
        if w == 0:
            out[i] = np.sum(a) * dt
            continue
        out[i] = np.sum(a * np.exp(1j * w * t0)) * (np.exp(1j * w * dt) - 1.0) / (1j * w)
    return out


def predicted_residual(a: np.ndarray, dt: float, omegas: np.ndarray, g: float = 9.81
                       ) -> np.ndarray:
    """Predicted free-swing amplitude ``R(omega) = |A(j omega)| omega / g`` [rad]."""
    return np.abs(transform(a, dt, omegas)) * omegas / g


def notch_metrics(a: np.ndarray, dt: float, omega_n: float, g: float = 9.81,
                  tol_deg: float = 0.5) -> dict[str, float]:
    """Notch centre / depth / 0.5-deg bandwidth / zero order of ``R(omega)`` around omega_n.

    ``centre`` = the local minimum of R on [0.6, 1.4] omega_n closest to omega_n (ratio; a
    trapezoid base move has its own zero near 1.23 omega_n, which is not the shaper's);
    ``deepest`` = the global minimum on that range; ``R_at_wn_deg``;
    ``band_lo``/``band_hi``/``band_width`` = contiguous range around the centre with
    R <= ``tol_deg`` (ratios); ``zero_order`` = slope of log R vs log |omega - centre| over
    0.02-0.08 omega_n (about 1 for a ZV-like simple zero, about 2 for a ZVD-like double zero).
    """
    r = np.linspace(0.6, 1.4, 1601)
    R = np.degrees(predicted_residual(a, dt, r * omega_n, g))
    loc = [k for k in range(1, len(r) - 1) if R[k] <= R[k - 1] and R[k] <= R[k + 1]]
    i0 = min(loc, key=lambda k: abs(r[k] - 1.0)) if loc else int(np.argmin(R))
    c = float(r[i0])
    deepest = float(r[int(np.argmin(R))])
    tol = tol_deg
    if R[i0] <= tol:
        lo = i0
        while lo > 0 and R[lo - 1] <= tol:
            lo -= 1
        hi = i0
        while hi < len(r) - 1 and R[hi + 1] <= tol:
            hi += 1
        band = (float(r[lo]), float(r[hi]))
    else:
        band = (math.nan, math.nan)
    d = np.linspace(0.02, 0.08, 7)
    Rm = np.degrees(predicted_residual(a, dt, (c - d) * omega_n, g))
    Rp = np.degrees(predicted_residual(a, dt, (c + d) * omega_n, g))
    Rs = 0.5 * (Rm + Rp)
    slope = float(np.polyfit(np.log(d), np.log(np.maximum(Rs, 1e-12)), 1)[0])
    R1 = float(np.degrees(predicted_residual(a, dt, np.array([omega_n]), g))[0])
    return {"centre": c, "deepest": deepest, "R_min_deg": float(R[i0]), "R_at_wn_deg": R1,
            "band_lo": band[0], "band_hi": band[1],
            "band_width": band[1] - band[0] if np.isfinite(band[0]) else 0.0,
            "zero_order": slope}


def lobe_spacing(a: np.ndarray, dt: float) -> dict[str, float]:
    """Centroids of the positive (accelerating) and negative (braking, incl. the brake impulse)
    acceleration lobes [s], their spacing ``T_s`` [s] and the predicted spectral zero
    ``2 pi / T_s`` [rad/s] of two equal opposite pulses."""
    t = np.arange(a.size) * dt
    ap, an = np.maximum(a, 0.0), np.maximum(-a, 0.0)
    tp = float(np.sum(t * ap) / np.sum(ap)) if np.sum(ap) > 0 else math.nan
    tn = float(np.sum(t * an) / np.sum(an)) if np.sum(an) > 0 else math.nan
    Ts = tn - tp
    return {"t_plus": tp, "t_minus": tn, "T_s": Ts,
            "omega_pred": 2.0 * math.pi / Ts if Ts > 0 else math.nan}


def brake_decomposition(tr: Any, l: float, omega_n: float) -> dict[str, float]:
    """Swing amplitude just before the brake and right after it (``thetadot += v_b / l``,
    the sign of :func:`crane_rl.dynamics.plant.brake_transition`) [deg], and the brake's share."""
    mv = np.asarray(tr.move_mask, bool)
    th = float(np.asarray(tr.theta)[mv][-1])
    thd = float(np.asarray(tr.thetadot)[mv][-1])
    v_b = float(np.asarray(tr.xdot)[mv][-1])
    pre = math.degrees(math.hypot(th, thd / omega_n))
    post = math.degrees(math.hypot(th, (thd + v_b * math.cos(th) / l) / omega_n))
    kick = math.degrees(abs(v_b) / (l * omega_n))
    return {"A_pre_deg": pre, "A_post_deg": post, "brake_kick_deg": kick, "v_b": v_b,
            "brake_share": (post - pre) / post if post > 0 else math.nan}


def actuator_usage(tr: Any, i_max: float, a_thr: float = 0.05) -> dict[str, float]:
    """Saturation and energy split of the move: fraction of control steps at |u| >= 0.999,
    fraction of physics samples at |i| >= 0.99 i_max, peak |i| [A], and the share of the
    no-regeneration energy spent while accelerating (a > a_thr), coasting and decelerating."""
    mv = np.asarray(tr.move_mask, bool)
    u = np.abs(np.asarray(tr.u, float))
    i = np.abs(np.asarray(tr.i, float))[mv]
    a = np.asarray(tr.xddot, float)[mv]
    dt = float(tr.t[1] - tr.t[0])
    p = np.maximum(np.asarray(tr.P_el, float)[mv], 0.0) * dt
    E = float(np.sum(p))
    acc, dec = a > a_thr, a < -a_thr
    coast = ~(acc | dec)
    return {"u_sat_frac": float(np.mean(u >= 0.999)), "i_sat_frac": float(np.mean(i >= 0.99 * i_max)),
            "i_peak_A": float(np.max(i)), "E_J": E,
            "E_acc_share": float(np.sum(p[acc]) / E) if E > 0 else math.nan,
            "E_coast_share": float(np.sum(p[coast]) / E) if E > 0 else math.nan,
            "E_dec_share": float(np.sum(p[dec]) / E) if E > 0 else math.nan}
