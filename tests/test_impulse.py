"""Synthetic validation of the impulse / input-shaping analysis (docs/IMPULSE_ANALYSIS_TASK.md).

The tool must recover a ZV shaper from a smoothed, noisy ZV-shaped bang-coast-bang move, three
ZVD impulses from a ZVD-shaped move, flag an unshaped move, and its linear swing must match a
direct ODE integration.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.ndimage import gaussian_filter1d

from crane_rl.analysis import impulse as ia

DT = 0.005
P = ia.Pendulum(L=6.0, zeta=0.005)
D, V, AMAX = 4.0, 0.6, 0.5  # accel pulses 1.2 s < T_d/2: ZV lumps stay separate


def _move(shaper: str, smooth_s: float = 0.04, noise: float = 0.005, seed: int = 0
          ) -> np.ndarray:
    ref = ia.bang_coast_bang(D, V, AMAX, DT)
    if shaper == "unshaped":
        a = ref.copy()
    else:
        A, t = ia.zv_shaper(P) if shaper == "zv" else ia.zvd_shaper(P)
        a = ia.shape(ref, DT, A, t)
    a = np.pad(a, (40, 40))  # small rest margin so the smoothing does not clip the edges
    a = gaussian_filter1d(a, smooth_s / DT, mode="constant")
    return a + np.random.default_rng(seed).normal(0.0, noise, a.size)


def test_bang_coast_bang_distance_and_rest():
    a = ia.bang_coast_bang(D, V, AMAX, DT)
    v = np.cumsum(a) * DT
    assert abs(v[-1]) < 1e-9
    assert np.max(v) == pytest.approx(V, rel=1e-6)
    assert np.sum((np.concatenate(([0.0], v[:-1])) + v) / 2) * DT == pytest.approx(D, rel=1e-3)


def test_zv_move_residual_lumps_and_shaper():
    a = _move("zv")
    assert ia.residual_deg(a, DT, P) < 0.2
    ls = ia.lumps(a, DT, P)
    assert sum(o["sign"] > 0 for o in ls) == 2
    assert sum(o["sign"] < 0 for o in ls) == 2
    sp = ia.lump_spacings(ls, P)
    for key in ("accel", "decel"):
        assert sp[key][0] == pytest.approx(0.5, rel=0.02)
    v_pk = float(np.max(np.cumsum(a) * DT))
    eq = ia.equivalent_shaper(a, DT, P, D=D, v_peak=v_pk)
    big = eq["A"] >= 0.1
    assert big.sum() == 2
    np.testing.assert_allclose(eq["A"][big], [0.5, 0.5], atol=0.05)
    assert np.diff(eq["t_Td"][big])[0] == pytest.approx(0.5, rel=0.02)
    assert eq["R2"] > 0.9


def test_unshaped_move_large_residual():
    a_u = _move("unshaped")
    a_zv = _move("zv")
    assert ia.residual_deg(a_u, DT, P) > 1.0
    assert abs(ia.phasor_end(a_u, DT, P)) > 20 * abs(ia.phasor_end(a_zv, DT, P))


def test_zvd_move_three_impulses():
    a = _move("zvd")
    v_pk = float(np.max(np.cumsum(a) * DT))
    eq = ia.equivalent_shaper(a, DT, P, D=D, v_peak=v_pk)
    big = eq["A"] >= 0.1
    assert big.sum() == 3
    np.testing.assert_allclose(eq["A"][big], [0.25, 0.5, 0.25], atol=0.06)
    np.testing.assert_allclose(eq["t_Td"][big] - eq["t_Td"][big][0], [0.0, 0.5, 1.0], atol=0.03)
    assert ia.residual_deg(a, DT, P) < 0.2


def test_theta_lin_matches_ode():
    a = _move("unshaped", noise=0.0)
    impulses = [(a.size * DT + 0.3, -0.2)]  # a brake-like point impulse after the move
    t, Ph = ia.phasor(a, DT, P, impulses)
    th = ia.theta_lin(t, Ph, P)
    th_end = t[-1] + 2.0
    w, z = P.omega, P.zeta

    def rhs(tt: float, y: np.ndarray) -> list[float]:
        k = min(int(tt / DT), a.size - 1)
        acc = a[k] if tt < a.size * DT else 0.0
        return [y[1], -2 * z * w * y[1] - w * w * y[0] - acc / P.L]

    # integrate piecewise so the bin edges and the impulse are hit exactly
    t_imp, J = impulses[0]
    s1 = solve_ivp(rhs, (0, a.size * DT), [0.0, 0.0], t_eval=t[t <= a.size * DT], max_step=DT,
                   rtol=1e-10, atol=1e-12)
    y0 = solve_ivp(rhs, (a.size * DT, t_imp), s1.y[:, -1], rtol=1e-10, atol=1e-12).y[:, -1]
    y0 = y0 + np.array([0.0, -J / P.L])
    s2 = solve_ivp(rhs, (t_imp, th_end), y0, t_eval=[th_end], rtol=1e-10, atol=1e-12)
    scale = np.max(np.abs(th))
    assert np.max(np.abs(s1.y[0] - th[: s1.y.shape[1]])) < 0.01 * scale
    # after the impulse the phasor is constant: theta_lin at th_end from the final phasor
    th2 = ia.theta_lin(np.array([th_end]), Ph[-1:], P)[0]
    assert abs(s2.y[0, -1] - th2) < 0.01 * scale


def test_insensitivity_width_and_shaper_curves():
    ref = ia.bang_coast_bang(D, V, AMAX, DT)
    r = np.linspace(0.5, 1.5, 201)
    zv = ia.sensitivity_curve(ia.shape(ref, DT, *ia.zv_shaper(P)), DT, P, r)
    zvd = ia.sensitivity_curve(ia.shape(ref, DT, *ia.zvd_shaper(P)), DT, P, r)
    assert zv[100] < 0.02 and zvd[100] < 0.02
    thr = 0.05 * float(np.max(ia.sensitivity_curve(ref, DT, P, r)))
    w_zv = ia.insensitivity_width(r, zv, thr)[2]
    w_zvd = ia.insensitivity_width(r, zvd, thr)[2]
    assert w_zvd > 1.5 * w_zv > 0
    assert math.isnan(ia.insensitivity_width(r, np.ones_like(r), 0.5)[0])
