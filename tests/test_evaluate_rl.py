"""evaluate.py on a tiny trained model (slow): columns, results rows, baseline equality."""

import subprocess
import sys

import pandas as pd
import pytest

from .conftest import ROOT

pytestmark = pytest.mark.slow
pytest.importorskip("stable_baselines3")


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    from crane_rl.training.config import load_train_config
    from crane_rl.training.train_agent import train

    cfg = load_train_config(ROOT / "configs/train/ppo_baseline.yaml", [
        "vec=dummy", "n_envs=2", "total_timesteps=4096", "ppo.n_steps=1024",
        "ppo.batch_size=512", "eval.every_steps=2048", "eval.n_episodes=1"])
    rd, status = train(cfg, "evaltest", 0, runs_root=tmp_path_factory.mktemp("runs"))
    assert status == "done"
    return rd


def test_evaluate_script(run_dir, tmp_path):
    out = tmp_path / "eval"
    res = tmp_path / "results.csv"
    cmd = [sys.executable, str(ROOT / "scripts/evaluate.py"), "--runs", str(run_dir),
           "--which", "both", "--out", str(out), "--results-path", str(res)]
    subprocess.run(cmd, check=True, cwd=ROOT, capture_output=True)
    m = pd.read_csv(out / "metrics.csv")
    for c in ("controller", "variant", "setting", "train_seed", "which", "reward_hash",
              "residual_max_deg", "E_ratio_zv", "residual_ratio_zv", "pulse_split_err_s",
              "omega_ratio", "deterministic", "zvness", "env_steps"):
        assert c in m.columns, c
    assert set(m["controller"]) == {"ppo", "unshaped", "zv", "zvd"}
    assert {"nominal", "stochastic", "off_nominal"} <= set(m["setting"])
    assert set(m.loc[m["controller"] == "ppo", "which"]) == {"final", "best"}
    rows = pd.read_csv(res)
    assert len(rows) == len(m) and set(rows["controller"]) == {"ppo", "unshaped", "zv", "zvd"}
    assert (out / "trajectories").is_dir()

    # baselines equal run_baselines.py metrics to 1e-9
    import warnings

    from crane_rl.baselines.policies import ShaperPolicy
    from crane_rl.config import load_env_config
    from crane_rl.envs.crane_env import CraneEnv
    from crane_rl.evaluation.rollout import rollout

    warnings.filterwarnings("ignore")
    cfg = load_env_config(run_dir / "env_config.yaml")
    env = CraneEnv(cfg)
    for name in ("unshaped", "zv", "zvd"):
        tr = rollout(env, ShaperPolicy(cfg, name), seed=10000, label=name)
        row = m[(m["controller"] == name) & (m["setting"] == "nominal")].iloc[0]
        for k in ("residual_max_deg", "E_noregen_J", "peak_current_A"):
            assert row[k] == pytest.approx(tr.metrics[k], abs=1e-9)
