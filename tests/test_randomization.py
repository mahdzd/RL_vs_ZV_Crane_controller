"""Phase 3: domain randomization sampler."""

import numpy as np

from crane_rl.config import load_env_config
from crane_rl.envs.randomization import ParamSampler, evaluation_grid

from .conftest import NOMINAL_CFG_PATH, RANDOMIZED_CFG_PATH


def test_ranges_and_held_out():
    cfg = load_env_config(RANDOMIZED_CFG_PATH)
    s = ParamSampler(cfg.randomization, cfg.plant)
    rng = np.random.default_rng(0)
    ls, mps = [], []
    for _ in range(10_000):
        ep = s.sample(rng)
        ls.append(ep.plant.l)
        mps.append(ep.plant.mp)
        assert 3.0 <= ep.plant.b_visc <= 7.0 and 3.0 <= ep.plant.f_coulomb <= 7.0
        assert ep.delay_steps == 0
    ls, mps = np.array(ls), np.array(mps)
    assert ls.min() >= 4.8 and ls.max() <= 7.2
    assert not np.any((ls >= 5.7) & (ls <= 6.3))
    assert mps.min() >= 30.0 and mps.max() <= 50.0


def test_same_seed_same_samples():
    cfg = load_env_config(RANDOMIZED_CFG_PATH)
    s = ParamSampler(cfg.randomization, cfg.plant)
    a = [s.sample(np.random.default_rng(5)) for _ in range(3)]
    b = [s.sample(np.random.default_rng(5)) for _ in range(3)]
    assert a == b


def test_disabled_is_nominal_and_consumes_no_rng():
    cfg = load_env_config(NOMINAL_CFG_PATH)
    s = ParamSampler(cfg.randomization, cfg.plant)
    rng = np.random.default_rng(7)
    state = rng.bit_generator.state
    ep = s.sample(rng)
    assert ep.plant == cfg.plant
    assert rng.bit_generator.state == state


def test_evaluation_grid():
    cfg = load_env_config(RANDOMIZED_CFG_PATH)
    grid = evaluation_grid(cfg)
    ratios = [g["omega_ratio"] for g in grid if "omega_ratio" in g]
    assert len(ratios) == 17 and ratios[0] == 0.6 and abs(ratios[-1] - 1.4) < 1e-12
    mid = [g for g in grid if "omega_ratio" in g][8]
    assert abs(mid["l"] - 6.0) < 1e-9
    assert any("mp" in g for g in grid)
