"""The CasADi optimal-control model must match the env's integrator (unsaturated current)."""

from __future__ import annotations

import numpy as np
import pytest

casadi = pytest.importorskip("casadi")

from crane_rl.config import compute_derived, load_env_config  # noqa: E402
from crane_rl.dynamics.integrators import crane_substeps, initial_augmented_state  # noqa: E402
from crane_rl.oc.model import build_model  # noqa: E402


@pytest.mark.parametrize("state,V", [((0.0, 0.0, 0.0, 0.0), 6.0),
                                     ((1.2, 0.6, -0.04, 0.02), 3.0),
                                     ((3.5, 0.2, 0.03, -0.05), -2.0)])
def test_interval_map_matches_env(state, V):
    cfg = load_env_config("configs/env/crane_nominal.yaml")
    model = build_model(cfg, cfg.sim.dt_ctrl)
    d = compute_derived(cfg)
    y, _ = crane_substeps(initial_augmented_state(*state), V, model.n_sub, cfg.sim.dt_phys,
                          cfg.plant, cfg.motor, d)
    xn = np.asarray(model.F(np.array(state), V)[0]).reshape(-1)
    assert np.allclose(xn, np.asarray(y[:4]), atol=1e-10)
