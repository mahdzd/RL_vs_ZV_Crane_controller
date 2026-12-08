"""Reward module (PPO spec Section 2.6)."""

import dataclasses
import json
import math
import warnings

import numpy as np
import pytest

from crane_rl.baselines.policies import make_baseline
from crane_rl.config import load_env_config, load_reward_yaml, reward_hash
from crane_rl.envs.crane_env import CraneEnv
from crane_rl.envs.rewards import (
    STEP_TERMS,
    TERMINAL_TERMS,
    TERMS,
    StepContext,
    TerminalContext,
    make_reward,
    weight_keys,
)
from crane_rl.evaluation.rollout import rollout

from .conftest import NOMINAL_CFG_PATH, ROOT

REWARD_DIR = ROOT / "configs" / "reward"
REGRESSION = ROOT / "tests" / "data" / "reward_regression.json"


def _rf(overrides=None, E_ref=60.0):
    cfg = load_env_config(NOMINAL_CFG_PATH, overrides)
    return make_reward(cfg.reward, cfg.task, E_ref)


def _sctx(**kw):
    base = dict(dE_noregen=5.0, u=0.5, u_prev=0.0, x=0.0, x_next=1.0, theta=math.radians(5.0),
                thetadot=0.0, saturated_i=True, saturated_v=False, t=0.05, T_move=8.5, dt=0.05)
    base.update(kw)
    return StepContext(**base)


def _tctx(**kw):
    base = dict(pos_err_m=0.02, v_brake_mps=-0.05, residual_max_deg=0.5, residual_rms_deg=0.25,
                residual_amp_lin_deg=0.4, E_noregen_J=60.0, E_budget_J=60.0, E_ref_J=60.0,
                success=True, failure=None)
    base.update(kw)
    return TerminalContext(**base)


ALL_ON = [f"reward.weights.{k}=1.0" for k in weight_keys()]


# ---------------------------------------------------------------- per-term unit tests
def test_step_terms_values():
    rf = _rf(ALL_ON, E_ref=50.0)
    _, t = rf.step(_sctx())
    assert t["step_energy"] == pytest.approx(-0.1)
    assert t["action_rate"] == pytest.approx(-0.25)
    assert t["sway"] == pytest.approx(-1.0 * 0.05 / 8.5)  # theta = sway_scale_deg
    assert t["saturation"] == pytest.approx(-0.05 / 8.5)
    assert t["progress"] == pytest.approx(0.99 * (-3.0 / 4.0) - (-1.0))


def test_terminal_terms_values():
    rf = _rf(ALL_ON + ["reward.energy_budget.lambda=10.0"])
    _, t, costs = rf.terminal(_tctx(E_noregen_J=72.0))
    assert t["pos"] == pytest.approx(-1.0)
    assert t["vel"] == pytest.approx(-1.0)
    assert t["residual"] == pytest.approx(-1.0)
    assert t["residual_log"] == pytest.approx(-math.log10(1.0 + 0.5 / 0.01))
    assert t["pos_log"] == pytest.approx(-math.log10(1.0 + 0.02 / 0.005))
    assert t["energy_budget"] == pytest.approx(-10.0 * 0.2)
    assert t["energy_linear"] == pytest.approx(-72.0 / 60.0)
    assert t["success"] == 1.0
    assert "failure" not in t
    assert costs == pytest.approx({"energy_excess": 0.2, "residual_excess": 0.0})


@pytest.mark.parametrize("metric,expected", [("max", -1.0), ("rms", -0.5), ("amp_lin", -0.8)])
def test_residual_metric(metric, expected):
    rf = _rf([f"reward.residual_metric={metric}"])
    _, t, _ = rf.terminal(_tctx())
    assert t["residual"] == pytest.approx(expected)


def test_failure_only_failure_term():
    rf = _rf()
    r, t, costs = rf.terminal(_tctx(failure="rail", success=False))
    assert t == {"failure": -10.0} and r == -10.0
    assert costs == {"energy_excess": 0.0, "residual_excess": 0.0}


def test_weight_zero_logged_as_zero():
    rf = _rf()
    _, t = rf.step(_sctx())
    assert set(t) == set(STEP_TERMS)
    assert all(v == 0.0 for v in t.values())
    _, tt, _ = rf.terminal(_tctx())
    assert set(tt) == set(TERMINAL_TERMS) - {"failure"}
    assert tt["residual_log"] == 0.0 and tt["energy_linear"] == 0.0


def test_clip_bounds_unweighted_value():
    rf = _rf(["reward.clip={pos: 20.0}", "reward.weights.pos=2.0"])
    _, t, _ = rf.terminal(_tctx(pos_err_m=4.0))  # unclipped -200
    assert t["pos"] == pytest.approx(-40.0)


def test_every_registered_term_has_weight_key():
    assert set(weight_keys()) == {
        "pos", "pos_log", "vel", "residual", "residual_log", "closeness", "success", "fail",
        "energy_linear",
        "step_energy", "action_rate", "sway", "saturation", "progress"}
    assert set(TERMS) == set(STEP_TERMS) | set(TERMINAL_TERMS)


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize("ov", ["reward.weights.residal=1.0", "reward.form=nope",
                                "reward.clip={posx: 1.0}", "reward.residual_metric=mean",
                                "reward.bogus=1"])
def test_unknown_keys_raise(ov):
    with pytest.raises(ValueError):
        load_env_config(NOMINAL_CFG_PATH, [ov])


def test_reward_yaml_requires_every_weight(tmp_path):
    p = tmp_path / "r.yaml"
    p.write_text("form: terminal_hinge\nweights: {pos: 1.0}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing explicit weights"):
        load_reward_yaml(p)


@pytest.mark.parametrize("name", ["env_default", "ppo_v1", "ppo_v1_loose", "ppo_v1_tight",
                                  "shared_v2", "shared_v2_tight", "shared_v2_sway",
                                  "shared_v3", "shared_v4", "shared_v5", "shared_v6", "shared_v7",
                                  "ppo_v1_sway", "shared_v1", "shared_v1_tight"])
def test_reward_configs_load(name):
    cfg = load_env_config(NOMINAL_CFG_PATH, reward_config=REWARD_DIR / f"{name}.yaml")
    assert len(reward_hash(cfg)) == 10


def test_reward_config_precedence():
    cfg = load_env_config(NOMINAL_CFG_PATH, ["reward.energy_budget.factor=3.0"],
                          reward_config=REWARD_DIR / "ppo_v1_tight.yaml")
    assert cfg.reward.energy_budget.factor == 3.0
    assert cfg.reward.gamma == 0.998
    assert cfg.reward.clip["pos"] == 200.0
    tight = load_env_config(NOMINAL_CFG_PATH, reward_config=REWARD_DIR / "ppo_v1_tight.yaml")
    assert tight.reward.energy_budget.factor == 1.0
    assert reward_hash(tight) != reward_hash(cfg)


def test_shared_v1_equals_ppo_v1():
    a = load_env_config(NOMINAL_CFG_PATH, reward_config=REWARD_DIR / "ppo_v1.yaml")
    b = load_env_config(NOMINAL_CFG_PATH, reward_config=REWARD_DIR / "shared_v1.yaml")
    assert reward_hash(a) == reward_hash(b)


# ---------------------------------------------------------------- env integration
def test_regression_env_default():
    """env_default.yaml reproduces the pre-refactor returns to 1e-9."""
    ref = json.loads(REGRESSION.read_text(encoding="utf-8"))["returns"]
    warnings.filterwarnings("ignore")
    cfg = load_env_config(NOMINAL_CFG_PATH, reward_config=REWARD_DIR / "env_default.yaml")
    env = CraneEnv(cfg)
    for name, r in ref.items():
        tr = rollout(env, make_baseline(name, cfg), seed=0, label=name)
        assert tr.metrics["episode_return"] == pytest.approx(r, abs=1e-9), name


def test_info_reward_terms_sum_to_reward():
    cfg = load_env_config(NOMINAL_CFG_PATH, ALL_ON, reward_config=REWARD_DIR / "ppo_v1.yaml")
    env = CraneEnv(cfg)
    rng = np.random.default_rng(1)
    for ep in range(3):
        env.reset(seed=ep)
        term = False
        while not term:
            _, r, term, _, info = env.step(rng.uniform(-1, 1, 1).astype(np.float32))
            assert r == pytest.approx(sum(info["reward_terms"].values()), abs=1e-12)
    assert set(info["costs"]) == {"energy_excess", "residual_excess"}


def test_progress_telescopes():
    """sum_k gamma^k r_k (progress only) = gamma^n Phi(s_n) - Phi(s_0)."""
    ov = [f"reward.weights.{k}=0.0" for k in weight_keys()] + [
        "reward.weights.progress=1.0", "reward.energy_budget.lambda=0.0", "reward.gamma=0.98"]
    env = CraneEnv(NOMINAL_CFG_PATH, ov)
    env.reset(seed=0)
    rf = env._reward_fn
    phi0 = rf.phi(env.state[0])
    disc, k, term = 0.0, 0, False
    while not term:
        _, _, term, _, info = env.step(np.array([0.3], dtype=np.float32))
        disc += 0.98**k * info["reward_terms"]["progress"]
        k += 1
    assert disc == pytest.approx(0.98**k * rf.phi(env.state[0]) - phi0, abs=1e-9)


def test_set_overrides_next_episode_only():
    env = CraneEnv(NOMINAL_CFG_PATH)
    _, info0 = env.reset(seed=0)
    E_zv = info0["E_zv"]
    assert info0["E_budget"] == pytest.approx(1.2 * E_zv)
    env.step(np.zeros(1, dtype=np.float32))
    env.set_reward_overrides({"energy_budget": {"factor": 1.0}})
    assert env._E_budget == pytest.approx(1.2 * E_zv)  # not mid-episode
    _, info1 = env.reset(seed=1)
    assert info1["E_budget"] == pytest.approx(E_zv)
    with pytest.raises(ValueError):
        env.set_reward_overrides({"gamma": 0.5})
    with pytest.raises(ValueError):
        env.set_reward_overrides({"energy_budget": {"mode": "none"}})


def test_reward_ordering_ppo_v1():
    """return(ZV) > return(unshaped) > return(ZeroPolicy) with ppo_v1."""
    warnings.filterwarnings("ignore")
    cfg = load_env_config(NOMINAL_CFG_PATH, reward_config=REWARD_DIR / "ppo_v1.yaml")
    env = CraneEnv(cfg)
    ret = {n: rollout(env, make_baseline(n, cfg), 0, label=n).metrics["episode_return"]
           for n in ("zero", "unshaped", "zv")}
    assert ret["zv"] > ret["unshaped"] > ret["zero"]


def test_reward_params_frozen():
    cfg = load_env_config(NOMINAL_CFG_PATH)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.reward.gamma = 0.5  # type: ignore[misc]


# ---------------------------------------------------------------- D-026: no crash exploit
@pytest.mark.parametrize("name", ["shared_v2", "shared_v2_tight", "shared_v3", "shared_v4",
                                  "shared_v5", "shared_v6", "shared_v7"])
def test_failure_costs_more_than_any_arrival(name):
    """Failing must never be cheaper than finishing the move (the v1 rail exploit)."""
    from crane_rl.envs.rewards import max_terminal_penalty

    cfg = load_env_config(NOMINAL_CFG_PATH, reward_config=REWARD_DIR / f"{name}.yaml")
    assert cfg.reward.weights["fail"] > max_terminal_penalty(cfg.reward)


def test_v1_has_the_exploit():
    from crane_rl.envs.rewards import max_terminal_penalty

    cfg = load_env_config(NOMINAL_CFG_PATH, reward_config=REWARD_DIR / "shared_v1.yaml")
    assert max_terminal_penalty(cfg.reward) == math.inf  # energy hinge unclipped
    assert cfg.reward.weights["fail"] < cfg.reward.clip["pos"]


def test_worst_arrival_bounded_in_env():
    """With v2, ZV > unshaped > do-nothing, and all of them beat a full-voltage rail crash."""
    cfg = load_env_config(NOMINAL_CFG_PATH, reward_config=REWARD_DIR / "shared_v2.yaml")
    fail = cfg.reward.weights["fail"]
    env = CraneEnv(cfg)
    ret = {n: rollout(env, make_baseline(n, cfg), 0, label=n).metrics["episode_return"]
           for n in ("zero", "unshaped", "zv")}
    assert ret["zv"] > ret["unshaped"] > ret["zero"] > -fail
    env.reset(seed=0)
    term, total, last = False, 0.0, 0.0
    while not term:
        _, r, term, _, info = env.step(np.array([1.0], dtype=np.float32))
        total += r
        last = info["reward_terms"].get("failure", 0.0)
    assert info["failure"] == "rail" and last == pytest.approx(-fail)
    assert total < ret["zero"]


def test_pos_log_steeper_near_target():
    """pos_log pulls relatively harder in the last centimetres than far away."""
    rf = _rf(["reward.weights.pos_log=1.0"])
    v = {e: rf.terminal(_tctx(pos_err_m=e))[1]["pos_log"] for e in (0.0, 0.02, 0.04, 0.45, 0.47)}
    assert v[0.0] == 0.0
    assert (v[0.02] - v[0.04]) > 10 * (v[0.45] - v[0.47])


def test_shared_v4_settings():
    cfg = load_env_config(NOMINAL_CFG_PATH, reward_config=REWARD_DIR / "shared_v4.yaml")
    r = cfg.reward
    assert r.energy_budget.lam == 10.0 and r.weights["step_energy"] == 2.0
    assert r.weights["pos_log"] == 2.0 and r.weights["fail"] == 1000.0
    assert r.pos_floor_m == 0.005 and r.clip["pos_log"] == 5.0
    assert r.weights["pos"] == 3.0  # inherited from shared_v3


def test_closeness_term():
    """Bounded joint score: 1 at a perfect arrival, product of factors, energy excess decay."""
    from crane_rl.envs.rewards import closeness

    rf = _rf(["reward.weights.closeness=1.0"])
    perfect = dict(pos_err_m=0.0, v_brake_mps=0.0, residual_max_deg=0.0, E_noregen_J=60.0,
                   E_budget_J=60.0)
    assert rf.terminal(_tctx(**perfect))[1]["closeness"] == pytest.approx(1.0)
    c = rf.terminal(_tctx(**dict(perfect, pos_err_m=0.02)))[1]["closeness"]
    assert c == pytest.approx(closeness(0.02, 0.02, 50.0))
    c = rf.terminal(_tctx(**dict(perfect, E_noregen_J=72.0)))[1]["closeness"]
    assert c == pytest.approx(math.exp(-0.2))
    assert rf.terminal(_tctx(**dict(perfect, residual_max_deg=float("nan"))))[1][
        "closeness"] == 0.0
    far = rf.terminal(_tctx(**dict(perfect, pos_err_m=4.0)))[1]["closeness"]
    assert 0.0 < far < 0.01  # small but non-zero pull from 4 m away


def test_shared_v6_order_and_bounds():
    cfg = load_env_config(NOMINAL_CFG_PATH, reward_config=REWARD_DIR / "shared_v6.yaml")
    env = CraneEnv(cfg)
    ret = {n: rollout(env, make_baseline(n, cfg), 0, label=n).metrics["episode_return"]
           for n in ("zero", "unshaped", "zv")}
    assert 10.0 >= ret["zv"] > ret["unshaped"] > ret["zero"] >= 0.0 > -1.0


def test_closeness_near_and_energy_eff():
    """v7 knobs: near < 1 sharpens the inner scale; energy_eff pulls energy down below budget."""
    from crane_rl.envs.rewards import closeness

    assert closeness(0.01, 0.02, 50.0, 0.5) < closeness(0.01, 0.02, 50.0)
    assert closeness(0.0, 0.02, 50.0, 0.5) == pytest.approx(1.0)
    rf = _rf(["reward.weights.closeness=1.0", "reward.closeness_energy_eff=0.2"])
    perfect = dict(pos_err_m=0.0, v_brake_mps=0.0, residual_max_deg=0.0, E_budget_J=72.0,
                   E_ref_J=60.0)
    lo = rf.terminal(_tctx(**dict(perfect, E_noregen_J=54.0)))[1]["closeness"]
    hi = rf.terminal(_tctx(**dict(perfect, E_noregen_J=66.0)))[1]["closeness"]
    assert lo == pytest.approx(math.exp(-0.2 * 0.9)) and hi == pytest.approx(math.exp(-0.2 * 1.1))
    with pytest.raises(ValueError):
        _rf(["reward.closeness_near=0.0"])


def test_shared_v7_order_and_crash():
    """v7: ZV > unshaped > do-nothing, and a full-voltage rail crash scores below do-nothing
    even with the progress term it collects on the way."""
    cfg = load_env_config(NOMINAL_CFG_PATH, reward_config=REWARD_DIR / "shared_v7.yaml")
    assert cfg.reward.closeness_near == 0.5 and cfg.reward.weights["progress"] == 1.0
    env = CraneEnv(cfg)
    ret = {n: rollout(env, make_baseline(n, cfg), 0, label=n).metrics["episode_return"]
           for n in ("zero", "unshaped", "zv")}
    assert 11.0 >= ret["zv"] > ret["unshaped"] > ret["zero"]
    env.reset(seed=0)
    term, total = False, 0.0
    while not term:
        _, r, term, _, info = env.step(np.array([1.0], dtype=np.float32))
        total += r
    assert info["failure"] == "rail" and total < ret["zero"]
