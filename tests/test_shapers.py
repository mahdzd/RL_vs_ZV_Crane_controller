"""Phase 4: input shapers and reference profiles."""

import math

import numpy as np
import pytest

from crane_rl.baselines.profiles import integrate_acceleration, make_reference, trapezoidal
from crane_rl.baselines.shapers import (
    convolve,
    residual_vibration_ratio,
    unshaped,
    zv,
    zvd,
)
from crane_rl.config import compute_derived

OMEGA = 1.2786682
ZETA = 0.005


def test_amplitudes_and_times():
    for sh in (zv(OMEGA, ZETA), zvd(OMEGA, ZETA)):
        assert sh.amplitudes.sum() == pytest.approx(1.0, abs=1e-15)
    T_d = 2 * math.pi / (OMEGA * math.sqrt(1 - ZETA**2))
    np.testing.assert_allclose(zv(OMEGA, ZETA).times, [0, T_d / 2])
    np.testing.assert_allclose(zvd(OMEGA, ZETA).times, [0, T_d / 2, T_d])
    assert unshaped().amplitudes.tolist() == [1.0]


def test_zero_residual_at_design():
    assert residual_vibration_ratio(zv(OMEGA, ZETA), OMEGA, ZETA) < 1e-9
    assert residual_vibration_ratio(zvd(OMEGA, ZETA), OMEGA, ZETA) < 1e-9
    assert residual_vibration_ratio(unshaped(), OMEGA, ZETA) == pytest.approx(1.0)


def test_undamped_off_design():
    assert residual_vibration_ratio(zv(OMEGA, 0.0), 1.2 * OMEGA, 0.0) == pytest.approx(
        abs(math.cos(0.6 * math.pi)), abs=1e-3)
    assert residual_vibration_ratio(zv(OMEGA, 0.0), 1.2 * OMEGA, 0.0) == pytest.approx(0.309,
                                                                                       abs=1e-3)
    assert residual_vibration_ratio(zvd(OMEGA, 0.0), 1.2 * OMEGA, 0.0) == pytest.approx(0.0955,
                                                                                        abs=1e-3)


def test_zvd_zero_derivative():
    sh = zvd(OMEGA, ZETA)
    h = 1e-5 * OMEGA
    deriv = (residual_vibration_ratio(sh, OMEGA + h, ZETA)
             - residual_vibration_ratio(sh, OMEGA - h, ZETA)) / (2 * h)
    assert abs(deriv) < 1e-4
    sh_zv = zv(OMEGA, ZETA)  # ZV has a non-zero slope (V-shaped notch) for comparison
    assert (residual_vibration_ratio(sh_zv, OMEGA + h, ZETA) / h) > 1e-1


def test_convolve_step_staircase():
    dt = 0.005
    sh = zv(OMEGA, ZETA)
    out = convolve(np.ones(2000), dt, sh)
    k = int(round(sh.times[1] / dt))
    assert len(out) == 2000 + k
    np.testing.assert_allclose(out[:k], sh.amplitudes[0])
    np.testing.assert_allclose(out[k:2000], 1.0)


def test_trapezoid_profile():
    a = trapezoidal(4.0, 1.0, 0.5, 0.005)
    assert len(a) == 1200
    v, x = integrate_acceleration(a, 0.005)
    assert v[-1] == pytest.approx(0.0, abs=1e-12)
    assert x[-1] == pytest.approx(4.0, abs=1e-9)
    assert v.max() == pytest.approx(1.0)
    a_tri = trapezoidal(0.2, 1.0, 0.5, 0.005)  # v_max not reached -> triangular
    v2, x2 = integrate_acceleration(a_tri, 0.005)
    assert x2[-1] == pytest.approx(0.2, abs=1e-5) and v2.max() < 1.0


def test_reference_fits_and_rests(nominal_cfg):
    d = compute_derived(nominal_cfg)
    for sh in (unshaped(), zv(d.omega_n, ZETA), zvd(d.omega_n, ZETA)):
        ref = make_reference(nominal_cfg, sh)
        assert len(ref.t) == 1701
        assert ref.x_ref[-1] == pytest.approx(4.0, abs=1e-6)
        assert ref.v_ref[-1] == pytest.approx(0.0, abs=1e-9)
    assert make_reference(nominal_cfg, zv(d.omega_n, ZETA)).time_scale == 1.0
    assert make_reference(nominal_cfg, zvd(d.omega_n, ZETA)).time_scale > 1.0
    with pytest.raises(ValueError):
        make_reference(nominal_cfg, zvd(d.omega_n, ZETA), fit_to_horizon=False)
