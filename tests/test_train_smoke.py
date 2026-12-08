"""Training pipeline smoke tests (slow): run dirs, determinism, crash handling, algorithms."""

import numpy as np
import pandas as pd
import pytest

from crane_rl.utils.io import load_json

from .conftest import ROOT

pytestmark = pytest.mark.slow
pytest.importorskip("stable_baselines3")

TRAIN = ROOT / "configs" / "train"
RUN_FILES = ("train_config.yaml", "env_config.yaml", "meta.json", "progress.csv", "tb",
             "eval", "checkpoints", "final_model.zip", "final_eval.json")


def _train(tmp_path, algo="ppo", extra=None, env_ov=None, seed=0, **kw):
    from crane_rl.training.config import load_train_config
    from crane_rl.training.train_agent import train

    ov = ["vec=dummy", "n_envs=2", "eval.every_steps=2048", "eval.n_episodes=1"]
    if algo == "ppo":
        ov += ["total_timesteps=4096", "ppo.n_steps=1024", "ppo.batch_size=512"]
    else:
        ov += ["total_timesteps=1500", f"{algo}.learning_starts=500", "n_envs=1",
               "eval.every_steps=1000"]
    cfg = load_train_config(TRAIN / f"{algo}_baseline.yaml", ov + (extra or []))
    return train(cfg, f"t_{algo}", seed, env_ov, runs_root=tmp_path, **kw)


@pytest.mark.parametrize("mode", ["full", "trolley_only", "open_loop"])
def test_ppo_run_dir(tmp_path, mode):
    run_dir, status = _train(tmp_path, env_ov=[f"obs.mode={mode}"])
    assert status == "done"
    for f in RUN_FILES:
        assert (run_dir / f).exists(), f
    meta = load_json(run_dir / "meta.json")
    for k in ("git_commit", "config_hash", "reward_hash", "versions", "algo", "wall_clock_s",
              "steps_per_s", "cpu"):
        assert k in meta, k
    assert meta["obs_mode"] == mode and meta["algo"] == "ppo"


def test_same_seed_same_losses(tmp_path):
    a, _ = _train(tmp_path / "a")
    b, _ = _train(tmp_path / "b")
    cols = ["train/value_loss", "train/policy_gradient_loss", "train/approx_kl"]
    da = pd.read_csv(a / "progress.csv")[cols].dropna()
    db = pd.read_csv(b / "progress.csv")[cols].dropna()
    np.testing.assert_allclose(da.to_numpy(), db.to_numpy(), rtol=0, atol=1e-6)


def test_crash_is_recorded(tmp_path):
    from crane_rl.training.factory import make_vec_env

    class Boom(Exception):
        pass

    def faulty(env_cfg, **kw):
        venv = make_vec_env(env_cfg, **kw)
        orig = venv.step_wait
        count = {"n": 0}

        def step_wait():
            count["n"] += 1
            if count["n"] >= 100:
                raise Boom("forced failure at step 100")
            return orig()

        venv.step_wait = step_wait
        return venv

    run_dir, status = _train(tmp_path, env_factory=faulty)
    assert status == "crashed"
    assert load_json(run_dir / "meta.json")["status"] == "crashed"
    assert "forced failure" in (run_dir / "error.txt").read_text(encoding="utf-8")


@pytest.mark.parametrize("algo", ["sac", "td3", "ddpg"])
@pytest.mark.parametrize("mode", ["full", "open_loop"])
def test_offpolicy_run_dir(tmp_path, algo, mode):
    run_dir, status = _train(tmp_path, algo, env_ov=[f"obs.mode={mode}"])
    assert status == "done", (run_dir / "error.txt").read_text() if status != "done" else ""
    for f in RUN_FILES:
        assert (run_dir / f).exists(), f
    meta = load_json(run_dir / "meta.json")
    assert meta["algo"] == algo and meta["warmup_failure_rate"] is not None
    log = pd.read_csv(run_dir / "eval" / "eval_log.csv")
    assert np.isfinite(log["q_init"]).all() and np.isfinite(log["return_init"]).all()
