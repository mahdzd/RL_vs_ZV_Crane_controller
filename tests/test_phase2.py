"""Phase 2 plan (D-042): reward v10.1 values and ordering, position shaping telescoping,
log_std annealing, watchdog rules."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from crane_rl.baselines.policies import make_baseline
from crane_rl.config import load_env_config
from crane_rl.envs.crane_env import CraneEnv
from crane_rl.envs.rewards import TerminalContext, make_reward
from crane_rl.envs.wrappers import PositionShapingWrapper

NOM = "configs/env/crane_nominal.yaml"
E_ZV = 59.0772


def _rf():
    cfg = load_env_config(NOM, reward_config="configs/reward/shared_v10_1.yaml")
    return cfg, make_reward(cfg.reward, cfg.task, E_ZV)


def _r(e_x, v_b, res, e_ratio, failure=None):
    cfg, rf = _rf()
    t = cfg.task
    loose = abs(e_x) <= t.tol_pos and abs(v_b) <= t.tol_vel and res <= t.tol_residual_deg
    ctx = TerminalContext(pos_err_m=e_x, v_brake_mps=v_b, residual_max_deg=res,
                          residual_rms_deg=res, residual_amp_lin_deg=res,
                          E_noregen_J=e_ratio * E_ZV, E_budget_J=1.2 * E_ZV, E_ref_J=E_ZV,
                          success=loose and failure is None, failure=failure)
    r, terms, _ = rf.terminal(ctx)
    return r, terms.get("success_v10", 0.0) > 0


@pytest.mark.parametrize("case,expected,success", [
    ((0.0, 0.0, 0.0, 1.0), 5.000, True),
    ((0.02, 0.05, 0.5, 1.2), 2.648, True),
    ((0.0, 0.0, 0.0, 1.15), 4.864, True),
    ((0.005, 0.01, 0.077, 1.19), 4.206, True),
    ((0.05, 0.02, 0.3, 1.0), -2.059, False),
    ((0.005, 0.01, 0.1, 10.0), -24.861, False),
    ((4.0, 0.0, 0.0, 0.0), -5.303, False),
    ((2.0, 0.1, 2.0, 0.6), -7.323, False),
])
def test_v10_1_table(case, expected, success):
    r, ok = _r(*case)
    assert r == pytest.approx(expected, abs=1e-3)
    assert ok is success


def test_v10_1_ordering():
    vals = [_r(0, 0, 0, 1.0)[0], _r(0.005, 0.01, 0.077, 1.19)[0], _r(0.05, 0.02, 0.3, 1.0)[0],
            _r(4.0, 0, 0, 0)[0], _r(2.0, 0.1, 2.0, 0.6)[0], _r(0.005, 0.01, 0.1, 10.0)[0],
            _r(0, 0, 0, 1.0, failure="rail")[0]]
    assert all(a > b for a, b in zip(vals, vals[1:], strict=False))
    assert vals[-1] == pytest.approx(-58.0)


def _shaped_run(policy_fn, gamma=0.998):
    cfg = load_env_config(NOM, reward_config="configs/reward/shared_v6.yaml")
    env = PositionShapingWrapper(CraneEnv(cfg), 1.0, 0.5, gamma)
    obs, _ = env.reset(seed=0)
    phi0 = env.phi()
    pol = policy_fn(cfg, env)
    total, k, done, info = 0.0, 0, False, {}
    while not done:
        a = pol(obs)
        obs, _, done, _, info = env.step(a)
        total += gamma ** k * info["reward_terms"]["shaping_x"]
        k += 1
    return total, phi0, info


def test_shaping_telescopes_arrival():
    def zv(cfg, env):
        p = make_baseline("zv", cfg)
        p.reset(env)
        return lambda o: p.predict(o)[0]

    total, phi0, info = _shaped_run(zv)
    assert info.get("failure") is None
    assert total == pytest.approx(-phi0, abs=1e-6)
    assert -phi0 == pytest.approx(math.log(9.0))


def test_shaping_telescopes_failure():
    total, phi0, info = _shaped_run(lambda cfg, env: (lambda o: np.array([1.0], np.float32)))
    assert info.get("failure") == "rail"
    assert total == pytest.approx(-phi0, abs=1e-6)


def test_log_std_anneal():
    from stable_baselines3 import PPO
    from stable_baselines3.common.logger import configure

    from crane_rl.training.phase2_callbacks import AnnealLogStdCallback

    cfg = load_env_config(NOM, reward_config="configs/reward/shared_v6.yaml")
    model = PPO("MlpPolicy", CraneEnv(cfg), policy_kwargs={"log_std_init": -1.0}, n_steps=64,
                batch_size=64, device="cpu")
    model.set_logger(configure(None, []))
    cb = AnnealLogStdCallback(1000, 0.6, 0.9, -2.5)
    cb.init_callback(model)
    for t, expect in ((100, -1.0), (600, -1.0), (750, -1.75), (900, -2.5), (1000, -2.5)):
        model.num_timesteps = t
        cb.on_rollout_start()
        assert float(model.policy.log_std.detach().mean()) == pytest.approx(expect, abs=1e-6)
    assert not model.policy.log_std.requires_grad


def _watchdog():
    sys.path.insert(0, str(Path("scripts").resolve()))
    import watchdog

    return watchdog


def _ev(step, det_flips=0, det_E=1.0, mu=0.5, progress=1.0, failed=False):
    rows = []
    for mode in ("det", "sto"):
        for _ in range(5):
            rows.append({"step": step, "mode": mode, "sign_flips": det_flips,
                         "E_over_Ezv": det_E, "mean_abs_mu": mu, "progress": progress,
                         "failed": failed, "e_x_signed": 0.0, "v_b": 0.0, "theta_res_deg": 0.1})
    return rows


def test_watchdog_rules():
    wd = _watchdog()
    chatter = pd.DataFrame(sum((_ev(s, 120, 10.0) for s in (350_000, 400_000, 450_000)), []))
    assert wd.rule_k3(wd.evals_by_step(chatter))
    early = pd.DataFrame(sum((_ev(s, 120, 10.0) for s in (150_000, 200_000, 250_000)), []))
    assert not wd.rule_k3(wd.evals_by_step(early))
    run = pd.DataFrame(sum((_ev(s, mu=5.0) for s in (50_000, 100_000, 150_000)), []))
    assert wd.rule_k2(wd.evals_by_step(run))
    park = pd.DataFrame(sum((_ev(s, progress=0.03) for s in range(850_000, 1_050_001, 50_000)),
                            []))
    tr = pd.DataFrame({"step": np.arange(700_000, 1_050_001, 10_000), "return_last50": 0.09,
                       "nonfinite_params": False})
    assert wd.rule_parked(wd.evals_by_step(park), tr, 1_050_000, 1_000_000)
    assert not wd.rule_parked(wd.evals_by_step(park), tr, 900_000, 1_000_000)
    crash = pd.DataFrame(sum((_ev(s, failed=True) for s in (650_000, 700_000, 750_000)), []))
    assert wd.rule_k4(wd.evals_by_step(crash))


def test_watchdog_sac_rules_and_entropy_anneal():
    wd = _watchdog()
    rows = []
    for st in (300_000, 350_000, 400_000):
        for r in _ev(st, progress=0.1):
            r.update({"q_mean": 200.0, "ent_coef": 5e-5})
            rows.append(r)
    g = wd.evals_by_step(pd.DataFrame(rows))
    assert wd.rule_k5(g, 10.0) and not wd.rule_k5(g, 100.0)
    assert wd.rule_k6(g)
    from crane_rl.training.phase2_callbacks import TargetEntropyAnnealCallback

    cb = TargetEntropyAnnealCallback(1000, 0.6, 0.9, -1.0, -3.0)
    assert [cb.value(t) for t in (0, 600, 750, 900, 1000)] == pytest.approx(
        [-1.0, -1.0, -2.0, -3.0, -3.0])
