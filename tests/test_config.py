"""Phase 1: configuration loading, validation, overrides, hashing, derived quantities."""

import math
import subprocess
import sys

import pytest

from crane_rl.config import (
    compute_derived,
    config_from_dict,
    config_hash,
    load_env_config,
    save_config,
)

from .conftest import NOMINAL_CFG_PATH, RANDOMIZED_CFG_PATH, ROOT, ZVD_CFG_PATH


def test_nominal_values(nominal_cfg):
    p, m = nominal_cfg.plant, nominal_cfg.motor
    assert (p.mc, p.mp, p.l, p.zeta, p.g) == (20.0, 40.0, 6.0, 0.005, 9.81)
    motor_vals = (m.R, m.Kt, m.Ke, m.N, m.r, m.V_max, m.i_max)
    assert motor_vals == (0.5, 0.05, 0.05, 10.0, 0.05, 24.0, 12.0)
    assert nominal_cfg.task.x_target == 4.0
    assert nominal_cfg.reward.energy_budget.lam == 10.0
    assert nominal_cfg.randomization.enabled is False


def test_derived_nominal(nominal_cfg):
    d = compute_derived(nominal_cfg)
    assert d.kF == pytest.approx(10.0)
    assert d.F_max == pytest.approx(120.0)
    assert d.m_eff == pytest.approx(24.0)
    assert d.c_emf == pytest.approx(200.0)
    assert d.omega_n == pytest.approx(1.2787, abs=1e-4)
    assert d.T_n == pytest.approx(4.914, abs=1e-3)
    assert d.T_base == pytest.approx(6.0, abs=1e-12)
    assert abs(d.T_move - 8.50) < 1e-9
    assert d.n_move == 170
    assert d.n_sub == 10


def test_zvd_matched():
    d = compute_derived(load_env_config(ZVD_CFG_PATH))
    assert abs(d.T_move - 10.95) < 1e-9
    assert d.n_move == 219


def test_randomized_loads():
    cfg = load_env_config(RANDOMIZED_CFG_PATH)
    assert cfg.randomization.enabled
    assert cfg.randomization.l.low == 4.8 and cfg.randomization.l.high == 7.2
    assert cfg.randomization.held_out["l"] == ((5.7, 6.3),)
    assert cfg.plant.l == 6.0  # inherited from base


def test_overrides():
    cfg = load_env_config(NOMINAL_CFG_PATH, ["plant.l=7.0", "obs.mode=trolley_only"])
    assert cfg.plant.l == 7.0
    assert cfg.obs.mode == "trolley_only"
    d = compute_derived(cfg)
    assert d.omega_n == pytest.approx(math.sqrt(9.81 / 7.0))


def test_derived_with_randomized_plant_keeps_nominal_T_move(nominal_cfg):
    from dataclasses import replace

    d = compute_derived(nominal_cfg, replace(nominal_cfg.plant, l=8.0))
    assert d.omega_n == pytest.approx(math.sqrt(9.81 / 8.0))
    assert d.n_move == 170


@pytest.mark.parametrize(
    "override",
    [
        "plant.mc=0",
        "plant.mp=-1",
        "plant.l=0",
        "motor.R=0",
        "sim.dt_ctrl=0.0525",
        "task.x_target=0.0",
        "plant.zeta=1.0",
        "plant.zeta=-0.1",
        "obs.mode=bogus",
        "task.duration_match=zz",
        "task.base_profile.type=sine",
        "reward.form=other",
        "randomization.l={dist: uniform, low: 7.0, high: 5.0}",
        "randomization.mp={dist: gaussian, low: 1.0, high: 2.0}",
        "plant.unknown_key=1",
    ],
)
def test_invalid_raises(override):
    with pytest.raises(ValueError):
        load_env_config(NOMINAL_CFG_PATH, [override])


def test_hash_stable_and_sensitive():
    h1 = config_hash(load_env_config(NOMINAL_CFG_PATH))
    h2 = config_hash(load_env_config(NOMINAL_CFG_PATH))
    assert h1 == h2 and len(h1) == 10
    for ov in ["plant.l=6.1", "motor.R=0.51", "reward.weights.pos=2.0", "seed=1"]:
        assert config_hash(load_env_config(NOMINAL_CFG_PATH, [ov])) != h1


def test_roundtrip_to_dict(tmp_path, nominal_cfg):
    path = tmp_path / "cfg.yaml"
    save_config(nominal_cfg, path)
    again = load_env_config(path)
    assert again == nominal_cfg
    assert config_from_dict(nominal_cfg.to_dict()) == nominal_cfg
    rcfg = load_env_config(RANDOMIZED_CFG_PATH)
    assert config_from_dict(rcfg.to_dict()) == rcfg


def test_show_params_pass():
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "show_params.py"), "--config",
         str(NOMINAL_CFG_PATH)],
        capture_output=True, text=True, check=True,
    ).stdout
    assert out.count("PASS") >= 2
    assert "WARN" not in out


def test_runs_root_env(monkeypatch, tmp_path):
    """CRANE_RL_RUNS_DIR moves run outputs (e.g. outside OneDrive)."""
    from crane_rl.utils.io import make_run_dir, project_root, runs_root

    monkeypatch.delenv("CRANE_RL_RUNS_DIR", raising=False)
    assert runs_root() == project_root() / "runs"
    monkeypatch.setenv("CRANE_RL_RUNS_DIR", str(tmp_path / "elsewhere"))
    assert runs_root() == tmp_path / "elsewhere"
    assert make_run_dir("x").parent == tmp_path / "elsewhere"
