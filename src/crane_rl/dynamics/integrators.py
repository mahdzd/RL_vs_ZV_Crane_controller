"""Fixed-step RK4 integrators (pure functions, SI units).

The crane integrator works on an augmented state of length 9::

    [x, xdot, theta, thetadot, E_noregen, E_fullregen, E_partial, Q_cu, W_fric]

(positions/velocities in m, m/s, rad, rad/s; energies in J). The motor output is recomputed in
every RK4 stage from that stage's trolley speed with the voltage held constant over the control
step, and the energy integrals use the same RK4 weights as the mechanics. This is what makes the
energy balance test tight. The hot loop is written with scalar ``math`` and an inlined
derivative for speed (no per-substep allocations besides tuples).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from crane_rl.config import DerivedParams, MotorParams, PlantParams

N_AUG = 9
IDX_E_NOREGEN, IDX_E_FULL, IDX_E_PARTIAL, IDX_Q_CU, IDX_W_FRIC = 4, 5, 6, 7, 8


class StepPeaks(NamedTuple):
    """Per-control-step extremes over the substep start states.

    Fields: i_abs [A], V_abs [V] (terminal voltage), F_abs [N], sat_v / sat_i (any substep
    saturated), xdd_last trolley acceleration at the last substep start [m/s^2].
    """

    i_abs: float
    V_abs: float
    F_abs: float
    sat_v: bool
    sat_i: bool
    xdd_last: float


def rk4_step(f: Callable[[np.ndarray], np.ndarray], y: np.ndarray, dt: float) -> np.ndarray:
    """One classical RK4 step of ``dy/dt = f(y)`` with step ``dt`` [s]."""
    k1 = f(y)
    k2 = f(y + 0.5 * dt * k1)
    k3 = f(y + 0.5 * dt * k2)
    k4 = f(y + dt * k3)
    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def crane_substeps(
    y: tuple[float, ...] | list[float] | np.ndarray,
    V_cmd: float,
    n_sub: int,
    dt_phys: float,
    p: PlantParams,
    m: MotorParams,
    d: DerivedParams,
    record: list[tuple[float, ...]] | None = None,
) -> tuple[tuple[float, ...], StepPeaks]:
    """Integrate the crane for ``n_sub`` RK4 steps of ``dt_phys`` [s] at constant ``V_cmd`` [V].

    Args:
        y: augmented state (length 9, see module docstring).
        V_cmd: commanded motor voltage [V], held constant (zero-order hold).
        n_sub: number of physics substeps.
        dt_phys: physics step [s].
        p, m, d: plant, motor and derived parameters (for the current episode).
        record: if given, one tuple per substep start is appended:
            ``(x, xdot, theta, thetadot, E_noregen, V_eff, i, P_el, xddot)``.

    Returns:
        ``(y_next, peaks)``: the new augmented state as a tuple of floats and the
        :class:`StepPeaks` of this control step.
    """
    # ---- parameters into locals (fast attribute-free hot loop) ----
    l, mp, g = p.l, p.mp, p.g
    b, Fc, inv_eps = p.b_visc, p.f_coulomb, 1.0 / p.coulomb_eps
    m_eff = d.m_eff
    M = m_eff + mp
    mpl = mp * l
    c_damp = 2.0 * p.zeta * d.omega_n * l
    R, inv_R, i_max, kF, kv, eta = m.R, 1.0 / m.R, m.i_max, d.kF, d.kv, m.eta_regen
    V = min(max(V_cmd, -m.V_max), m.V_max)
    sat_v = V != V_cmd
    sin, cos, tanh = math.sin, math.cos, math.tanh

    def deriv(xd: float, th: float, thd: float):
        emf = kv * xd
        i = (V - emf) * inv_R
        if i > i_max:
            i = i_max
        elif i < -i_max:
            i = -i_max
        F = kF * i
        P = (i * R + emf) * i
        fr = b * xd + Fc * tanh(xd * inv_eps)
        s = sin(th)
        c = cos(th)
        r1 = F - fr + mpl * thd * thd * s
        r2 = -g * s - c_damp * thd
        det = l * (m_eff + mp * s * s)
        xdd = (l * r1 - mpl * c * r2) / det
        thdd = (M * r2 - c * r1) / det
        Pp = P if P > 0.0 else 0.0
        return xdd, thdd, Pp, P, Pp + eta * (P - Pp), i * i * R, fr * xd, i, F

    x, xd, th, thd, e0, e1, e2, e3, e4 = (float(v) for v in y)
    h, h2, h6 = dt_phys, 0.5 * dt_phys, dt_phys / 6.0
    i_pk = V_pk = F_pk = 0.0
    sat_i = False
    xdd_last = 0.0
    for _ in range(n_sub):
        a1, b1, p01, p11, p21, p31, p41, i1, F1 = deriv(xd, th, thd)
        # stage-1 values are the true state at the substep start: use them for peaks/records
        ai = abs(i1)
        if ai > i_pk:
            i_pk = ai
        if ai >= i_max:
            sat_i = True
        Ve = i1 * R + kv * xd
        if abs(Ve) > V_pk:
            V_pk = abs(Ve)
        if abs(F1) > F_pk:
            F_pk = abs(F1)
        xdd_last = a1
        if record is not None:
            record.append((x, xd, th, thd, e0, Ve, i1, p11, a1))

        xd2 = xd + h2 * a1
        thd2 = thd + h2 * b1
        a2, b2, p02, p12, p22, p32, p42, _, _ = deriv(xd2, th + h2 * thd, thd2)
        xd3 = xd + h2 * a2
        thd3 = thd + h2 * b2
        a3, b3, p03, p13, p23, p33, p43, _, _ = deriv(xd3, th + h2 * thd2, thd3)
        xd4 = xd + h * a3
        thd4 = thd + h * b3
        a4, b4, p04, p14, p24, p34, p44, _, _ = deriv(xd4, th + h * thd3, thd4)

        x += h6 * (xd + 2.0 * xd2 + 2.0 * xd3 + xd4)
        th += h6 * (thd + 2.0 * thd2 + 2.0 * thd3 + thd4)
        xd += h6 * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
        thd += h6 * (b1 + 2.0 * b2 + 2.0 * b3 + b4)
        e0 += h6 * (p01 + 2.0 * p02 + 2.0 * p03 + p04)
        e1 += h6 * (p11 + 2.0 * p12 + 2.0 * p13 + p14)
        e2 += h6 * (p21 + 2.0 * p22 + 2.0 * p23 + p24)
        e3 += h6 * (p31 + 2.0 * p32 + 2.0 * p33 + p34)
        e4 += h6 * (p41 + 2.0 * p42 + 2.0 * p43 + p44)

    return (x, xd, th, thd, e0, e1, e2, e3, e4), StepPeaks(i_pk, V_pk, F_pk, sat_v, sat_i,
                                                          xdd_last)


def simulate_fixed_pivot(
    theta: float, theta_dot: float, T: float, dt: float, p: PlantParams, d: DerivedParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Free swing of the payload with the trolley locked (hold phase), RK4 at step ``dt``.

    Args:
        theta: initial angle [rad].
        theta_dot: initial rate [rad/s].
        T: duration [s] (rounded to a whole number of steps).
        dt: step [s].
        p, d: plant and derived parameters (uses g, l, zeta, omega_n).

    Returns:
        ``(t, theta, theta_dot)`` arrays of length ``round(T/dt) + 1`` (t relative, starts at 0).
    """
    n = int(round(T / dt))
    w2 = p.g / p.l
    c = 2.0 * p.zeta * d.omega_n
    sin = math.sin
    th, thd = float(theta), float(theta_dot)
    out_th = [th]
    out_thd = [thd]
    h, h2, h6 = dt, 0.5 * dt, dt / 6.0
    for _ in range(n):
        a1 = -w2 * sin(th) - c * thd
        t2, w2d = th + h2 * thd, thd + h2 * a1
        a2 = -w2 * sin(t2) - c * w2d
        t3, w3d = th + h2 * w2d, thd + h2 * a2
        a3 = -w2 * sin(t3) - c * w3d
        t4, w4d = th + h * w3d, thd + h * a3
        a4 = -w2 * sin(t4) - c * w4d
        th += h6 * (thd + 2.0 * w2d + 2.0 * w3d + w4d)
        thd += h6 * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
        out_th.append(th)
        out_thd.append(thd)
    t = np.arange(n + 1) * dt
    return t, np.asarray(out_th), np.asarray(out_thd)


def initial_augmented_state(x: float, xdot: float, theta: float, theta_dot: float
                            ) -> tuple[float, ...]:
    """Augmented state with zero energy accumulators."""
    return (float(x), float(xdot), float(theta), float(theta_dot), 0.0, 0.0, 0.0, 0.0, 0.0)
