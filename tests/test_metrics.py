"""Phase 5: metrics, spectral measures, trajectory persistence, scripts, reference tables."""

import math
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from crane_rl.baselines.policies import ShaperPolicy
from crane_rl.baselines.profiles import make_reference
from crane_rl.baselines.shapers import unshaped, zv
from crane_rl.config import compute_derived
from crane_rl.envs.crane_env import CraneEnv
from crane_rl.evaluation import references, spectral
from crane_rl.evaluation.metrics import residual_max_deg, residual_rms_deg, settling_time
from crane_rl.evaluation.results import RESULT_COLUMNS
from crane_rl.evaluation.rollout import rollout
from crane_rl.evaluation.trajectory import Trajectory

from .conftest import NOMINAL_CFG_PATH, ROOT


@pytest.fixture
def refs(nominal_cfg):
    d = compute_derived(nominal_cfg)
    z = nominal_cfg.plant.zeta
    ref_zv = make_reference(nominal_cfg, zv(d.omega_n, z))
    ref_un = make_reference(nominal_cfg, unshaped())
    return d, z, ref_zv, ref_un


def test_residual_of_sinusoid():
    t = np.linspace(0, 10 * 2 * math.pi / 1.3, 20001)  # whole number of periods
    th = math.radians(2.0) * np.sin(1.3 * t)
    assert residual_max_deg(th) == pytest.approx(2.0, abs=0.01)
    assert residual_rms_deg(th) == pytest.approx(2.0 / math.sqrt(2), abs=0.01)


def test_settling_time():
    t = np.arange(10.0)
    x = np.array([0, 1, 2, 3, 3.9, 4.0, 4.0, 4.0, 4.0, 4.0])
    th = np.zeros(10)
    assert settling_time(t, x, th, 4.0, 0.02, 0.01) == 5.0
    th[-1] = 1.0
    assert math.isnan(settling_time(t, x, th, 4.0, 0.02, 0.01))


def test_zv_excitation(refs):
    d, z, ref_zv, ref_un = refs
    dt = ref_zv.dt
    assert spectral.zv_excitation(ref_zv.a_ref, ref_un.a_ref, dt, d.omega_n, z) < 0.02
    assert spectral.zv_excitation(ref_un.a_ref, ref_un.a_ref, dt, d.omega_n, z) == \
        pytest.approx(1.0, abs=1e-9)


def test_excitation_spectrum_notch(refs):
    d, z, ref_zv, _ = refs
    ratios = np.linspace(0.5, 1.5, 201)
    spec = spectral.excitation_spectrum(ref_zv.a_ref, ref_zv.dt, ratios * d.omega_n, z)
    assert abs(ratios[np.argmin(spec)] - 1.0) <= 0.03


def test_pulse_split(refs):
    d, _, ref_zv, _ = refs
    split = spectral.pulse_split(ref_zv.a_ref, ref_zv.dt, d.T_move)
    assert split == pytest.approx(d.T_d / 2, abs=0.1)
    assert math.isnan(spectral.pulse_split(np.zeros(100), 0.005, 0.5))


def test_trajectory_roundtrip(tmp_path):
    env = CraneEnv(NOMINAL_CFG_PATH)
    traj = rollout(env, ShaperPolicy(env.cfg, "zv"), seed=0, label="zv")
    traj.save(tmp_path / "zv_seed0")
    back = Trajectory.load(tmp_path / "zv_seed0.npz")
    assert back == traj
    for k in ("t", "theta", "xddot", "u", "reward", "sat_i"):
        np.testing.assert_array_equal(getattr(back, k), getattr(traj, k))
    assert back.metrics["residual_max_deg"] == traj.metrics["residual_max_deg"]
    assert back.label == "zv"


def test_run_baselines_script(tmp_path):
    results = tmp_path / "results.csv"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_baselines.py"), "--config",
         str(NOMINAL_CFG_PATH), "--seeds", "0", "1", "--results-path", str(results),
         "--runs-root", str(tmp_path / "runs"), "--figures-dir", ""],
        check=True, capture_output=True, text=True)
    df = pd.read_csv(results)
    assert len(df) == 3 * 2
    assert list(df.columns) == list(RESULT_COLUMNS)
    assert set(df.controller) == {"unshaped", "zv", "zvd"}
    run_dirs = list((tmp_path / "runs").iterdir())
    assert len(run_dirs) == 1
    for name in ("config.yaml", "meta.json", "metrics.csv"):
        assert (run_dirs[0] / name).exists()
    assert len(list((run_dirs[0] / "trajectories").glob("*.npz"))) == 6
    assert (run_dirs[0] / "figures" / "comparison.png").exists()


def test_reference_table_used_by_env(tmp_path, monkeypatch, nominal_cfg):
    monkeypatch.setattr(references, "project_root", lambda: tmp_path)
    references.clear_caches()
    try:
        df = references.build_zv_reference(nominal_cfg, np.array([5.5, 6.0, 6.5]))
        path = references.save_reference_table(nominal_cfg, df, root=tmp_path)
        assert path.exists()
        env = CraneEnv(nominal_cfg)
        _, info = env.reset(seed=0)
        E6 = float(df.loc[df.l == 6.0, "E_ZV_noregen"].iloc[0])
        assert info["E_budget"] == pytest.approx(1.2 * E6)
        _, info = env.reset(seed=0, options={"params": {"l": 6.25}})
        assert info["E_zv"] == pytest.approx(np.interp(6.25, df.l, df.E_ZV_noregen))
        assert df["residual_ZV_deg"].max() < 0.2
    finally:
        references.clear_caches()
