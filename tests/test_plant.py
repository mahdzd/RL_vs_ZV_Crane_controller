"""Phase 2: plant equations, energy function, brake transition."""

import math

import numpy as np
import pytest

from crane_rl.config import compute_derived
from crane_rl.dynamics.plant import (
    brake_transition,
    cart_pendulum_accel,
    linear_residual_amplitude,
    mechanical_energy,
)


@pytest.fixture
def pd(nominal_cfg):
    return nominal_cfg.plant, compute_derived(nominal_cfg)


def test_rest_is_equilibrium(pd):
    p, d = pd
    assert cart_pendulum_accel(0.0, 0.0, 0.0, 0.0, p, d) == (0.0, 0.0)


def test_small_angle_matches_linear(pd):
    p, d = pd
    th, F = 1e-3, 30.0
    xdd, thdd = cart_pendulum_accel(0.0, th, 0.0, F, p, d)
    M = d.m_eff + p.mp
    A = np.array([[M, p.mp * p.l], [1.0, p.l]])
    lin = np.linalg.solve(A, np.array([F, -p.g * th]))
    assert xdd == pytest.approx(lin[0], rel=1e-5)
    assert thdd == pytest.approx(lin[1], rel=1e-5)


def test_sign_convention(pd):
    p, d = pd
    xdd, thdd = cart_pendulum_accel(0.0, 0.0, 0.0, 50.0, p, d)
    assert xdd > 0 and thdd < 0


def test_brake_transition_sign(pd):
    p, _ = pd
    out = brake_transition(np.array([2.0, 1.0, 0.0, 0.0]), p)
    assert out[1] == 0.0
    assert out[3] == pytest.approx(1.0 / p.l)
    assert out[0] == 2.0 and out[2] == 0.0


def test_brake_transition_matches_fast_deceleration(pd):
    """Prescribed xdd = -1000 m/s^2 for 1 ms through the full pendulum equation (RK4, 1 us)."""
    p, d = pd
    xdd = -1000.0
    h = 1e-6

    def f(y):
        th_, thd_ = y
        return np.array([thd_, -(xdd * math.cos(th_) + p.g * math.sin(th_)
                                 + 2 * p.zeta * d.omega_n * p.l * thd_) / p.l])

    y = np.zeros(2)
    for _ in range(1000):
        k1 = f(y)
        k2 = f(y + h / 2 * k1)
        k3 = f(y + h / 2 * k2)
        k4 = f(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    expected = brake_transition([0.0, 1.0, 0.0, 0.0], p)[3]
    assert y[1] == pytest.approx(expected, rel=0.02)


def test_mechanical_energy(pd):
    p, d = pd
    assert mechanical_energy([0, 0, 0, 0], p, d) == 0.0
    assert mechanical_energy([0, 1.0, 0, 0], p, d) == pytest.approx(0.5 * (d.m_eff + p.mp))
    th = 0.1
    assert mechanical_energy([0, 0, th, 0], p, d) == pytest.approx(
        p.mp * p.g * p.l * (1 - math.cos(th)))


def test_linear_residual_amplitude(pd):
    _, d = pd
    assert linear_residual_amplitude(0.01, 0.0, d.omega_n, 0.0) == pytest.approx(0.01)
    assert linear_residual_amplitude(0.0, 0.02, 2.0, 0.0) == pytest.approx(0.01)
