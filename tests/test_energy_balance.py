"""Phase 2: energy accounting closes against the mechanical energy."""

import math
from dataclasses import replace

from crane_rl.config import compute_derived
from crane_rl.dynamics.integrators import crane_substeps, initial_augmented_state
from crane_rl.dynamics.plant import mechanical_energy


def _run(cfg, T=10.0):
    d = compute_derived(cfg)
    y = initial_augmented_state(0.0, 0.0, 0.0, 0.0)
    history = []
    for k in range(int(round(T / cfg.sim.dt_ctrl))):
        t = k * cfg.sim.dt_ctrl
        V = 10.0 * math.sin(1.3 * t) + 4.0 * math.sin(4.1 * t)
        y, _ = crane_substeps(y, V, d.n_sub, cfg.sim.dt_phys, cfg.plant, cfg.motor, d)
        history.append(y)
    return y, d, history


def _tol(flow):
    return max(5e-3 * flow, 1e-3)


def test_conservative_balance(nominal_cfg):
    cfg = nominal_cfg.replace(
        plant=replace(nominal_cfg.plant, zeta=0.0, b_visc=0.0, f_coulomb=0.0))
    y, d, _ = _run(cfg)
    dE = mechanical_energy(y[:4], cfg.plant, d)
    assert abs((y[5] - y[7]) - dE) <= _tol(y[4])


def test_friction_balance(nominal_cfg):
    cfg = nominal_cfg.replace(plant=replace(nominal_cfg.plant, zeta=0.0))
    y, d, _ = _run(cfg)
    dE = mechanical_energy(y[:4], cfg.plant, d)
    assert y[8] > 0
    assert abs((y[5] - y[7] - y[8]) - dE) <= _tol(y[4])


def test_energy_ordering(nominal_cfg):
    _, _, hist = _run(nominal_cfg)
    for y in hist:
        assert y[4] >= y[6] - 1e-12
        assert y[6] >= y[5] - 1e-12
