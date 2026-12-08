"""Phase 4: baselines through the env (milestone M0 checks)."""

import math

import numpy as np
import pytest

from crane_rl.baselines.policies import ShaperPolicy, ZeroPolicy
from crane_rl.envs.crane_env import CraneEnv
from crane_rl.evaluation.rollout import rollout

from .conftest import NOMINAL_CFG_PATH, ZVD_CFG_PATH


@pytest.fixture(scope="module")
def nominal_runs():
    env = CraneEnv(NOMINAL_CFG_PATH)
    out = {}
    for name in ("unshaped", "zv", "zvd"):
        out[name] = rollout(env, ShaperPolicy(env.cfg, name), seed=0, label=name)
    out["zero"] = rollout(env, ZeroPolicy(), seed=0, label="zero")
    return out


def test_residuals_nominal(nominal_runs):
    assert nominal_runs["unshaped"].metrics["residual_max_deg"] > 3.0
    assert nominal_runs["zv"].metrics["residual_max_deg"] < 0.2
    for name in ("unshaped", "zv", "zvd"):
        m = nominal_runs[name].metrics
        assert abs(m["pos_err_m"]) < 0.02, name
        assert abs(m["v_brake_mps"]) < 0.05, name


def test_success_flags(nominal_runs):
    assert nominal_runs["zv"].metrics["success"] is True
    assert nominal_runs["zvd"].metrics["success"] is True
    assert nominal_runs["unshaped"].metrics["success"] is False


def test_no_current_saturation(nominal_runs):
    for name in ("zv", "zvd"):
        assert not np.any(nominal_runs[name].sat_i), name


def test_zvd_matched():
    env = CraneEnv(ZVD_CFG_PATH)
    traj = rollout(env, ShaperPolicy(env.cfg, "zvd"), seed=0)
    assert traj.metrics["residual_max_deg"] < 0.2
    assert traj.metrics["T_move_s"] == pytest.approx(10.95)


def test_robustness_ordering():
    """ZV vs ZVD at omega/omega_design = 1.2, both at their natural (uncompressed) profiles.

    Uses the ZVD-matched horizon so neither reference is time-compressed (DECISIONS D-014, OQ-1).
    """
    env = CraneEnv(ZVD_CFG_PATH)
    p = env.cfg.plant
    omega = 1.2 * math.sqrt(p.g / p.l)
    params = {"params": {"l": p.g / omega**2}}
    pols = {n: ShaperPolicy(env.cfg, n) for n in ("zv", "zvd")}
    res = {n: rollout(env, pol, 0, params).metrics["residual_max_deg"] for n, pol in pols.items()}
    assert all(pol.reference.time_scale == 1.0 for pol in pols.values())
    assert res["zv"] > res["zvd"]


def test_reward_ordering(nominal_runs):
    ret = {k: v.metrics["episode_return"] for k, v in nominal_runs.items()}
    assert ret["zv"] > ret["unshaped"] > ret["zero"]
