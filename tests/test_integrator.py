"""Phase 2: RK4 integrators."""

import math
from dataclasses import replace

import numpy as np
import pytest

from crane_rl.config import compute_derived
from crane_rl.dynamics.integrators import (
    crane_substeps,
    initial_augmented_state,
    rk4_step,
    simulate_fixed_pivot,
)


def _cfg_with(cfg, **plant_kw):
    c = cfg.replace(plant=replace(cfg.plant, **plant_kw))
    return c, compute_derived(c)


def _upward_zero_crossings(t, y):
    idx = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
    return t[idx] - y[idx] * (t[idx + 1] - t[idx]) / (y[idx + 1] - y[idx])


def _peaks(y):
    idx = np.where((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]))[0] + 1
    a, b, c = y[idx - 1], y[idx], y[idx + 1]
    return b - 0.125 * (a - c) ** 2 / (a - 2 * b + c)  # parabolic peak interpolation


def test_rk4_step_exponential():
    y = rk4_step(lambda v: -v, np.array([1.0]), 0.1)
    assert y[0] == pytest.approx(math.exp(-0.1), abs=1e-6)


def test_fixed_pivot_period(nominal_cfg):
    cfg, d = _cfg_with(nominal_cfg, zeta=0.0)
    t, th, _ = simulate_fixed_pivot(math.radians(1.0), 0.0, 40.0, 0.005, cfg.plant, d)
    zc = _upward_zero_crossings(t, th)
    assert len(zc) >= 6
    period = (zc[-1] - zc[0]) / (len(zc) - 1)
    assert period == pytest.approx(2 * math.pi * math.sqrt(cfg.plant.l / cfg.plant.g), rel=1e-3)


def test_fixed_pivot_damping(nominal_cfg):
    cfg, d = _cfg_with(nominal_cfg, zeta=0.005)
    _, th, _ = simulate_fixed_pivot(math.radians(1.0), 0.0, 30.0, 0.001, cfg.plant, d)
    pk = _peaks(th)
    assert pk[1] / pk[0] == pytest.approx(math.exp(-0.005 * d.omega_n * d.T_d), rel=0.01)


def test_large_angle_period(nominal_cfg):
    cfg, d = _cfg_with(nominal_cfg, zeta=0.0)
    th0 = math.radians(20.0)
    t, th, _ = simulate_fixed_pivot(th0, 0.0, 40.0, 0.002, cfg.plant, d)
    zc = _upward_zero_crossings(t, th)
    period = (zc[-1] - zc[0]) / (len(zc) - 1)
    T0 = 2 * math.pi * math.sqrt(cfg.plant.l / cfg.plant.g)
    assert period > T0
    assert period / T0 == pytest.approx(1 + th0**2 / 16, rel=2e-3)


def test_convergence_order(nominal_cfg):
    cfg, d = _cfg_with(nominal_cfg, f_coulomb=0.0)
    y0 = initial_augmented_state(0.0, 0.0, 0.05, 0.0)
    T, V = 2.0, 3.0

    def run(dt):
        n = int(round(T / dt))
        y, pk = crane_substeps(y0, V, n, dt, cfg.plant, cfg.motor, d)
        assert not pk.sat_i
        return np.array(y[:4])

    ref = run(0.04 / 32)
    e1 = np.linalg.norm(run(0.04) - ref)
    e2 = np.linalg.norm(run(0.02) - ref)
    assert 12.0 <= e1 / e2 <= 20.0
