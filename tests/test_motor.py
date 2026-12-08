"""Phase 2: DC motor + drive model."""

import pytest

from crane_rl.config import compute_derived
from crane_rl.dynamics.motor import motor_output


@pytest.fixture
def md(nominal_cfg):
    return nominal_cfg.motor, compute_derived(nominal_cfg)


def test_stall(md):
    m, d = md
    out = motor_output(2.0, 0.0, m, d)
    assert out.i == pytest.approx(4.0)
    assert out.F_m == pytest.approx(40.0)
    assert out.P_el == pytest.approx(8.0)
    assert out.P_cu == pytest.approx(8.0)
    assert not out.saturated_i and not out.saturated_v


def test_free_running(md):
    m, d = md
    V = 6.0
    xdot = V / d.kv  # back-EMF equals V
    out = motor_output(V, xdot, m, d)
    assert out.i == pytest.approx(0.0, abs=1e-12)
    assert out.F_m == pytest.approx(0.0, abs=1e-12)


def test_current_limit(md):
    m, d = md
    out = motor_output(24.0, 0.0, m, d)
    assert out.i == pytest.approx(12.0)
    assert out.saturated_i
    assert out.V_eff == pytest.approx(6.0)
    assert out.F_m == pytest.approx(120.0)


def test_voltage_clip(md):
    m, d = md
    out = motor_output(100.0, 2.0, m, d)  # back-EMF 20 V -> i = (24 - 20)/0.5 = 8 A
    assert out.saturated_v
    assert out.i == pytest.approx(8.0)
    assert out.V_eff == pytest.approx(24.0)


def test_power_identity(md):
    m, d = md
    for V, xd in [(5.0, 0.3), (-7.0, 0.8), (20.0, -0.5)]:
        out = motor_output(V, xd, m, d)
        assert out.P_el == pytest.approx(out.P_cu + out.F_m * xd)
