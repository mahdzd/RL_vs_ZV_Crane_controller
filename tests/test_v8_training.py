"""v8 training plumbing (tiny runs, slow suite): VecNormalize obs saved and re-applied by
load_model, entropy schedule, pink noise, best-model selection by primary success."""

from __future__ import annotations

import numpy as np
import pytest

from crane_rl.training.algos import ObsNormalizedModel, PinkActionNoise, load_model
from crane_rl.training.config import load_train_config


def test_pink_noise_properties():
    n = PinkActionNoise(0.1, 1, beta=1.0, length=170, seed=0)
    x = np.array([n()[0] for _ in range(170)])
    assert x.std() == pytest.approx(0.1, rel=1e-6)
    # pink noise is low-frequency heavy: lag-1 autocorrelation well above white noise (~0)
    assert np.corrcoef(x[:-1], x[1:])[0, 1] > 0.3


def test_v8_configs_validate():
    for f in ("sac_v8", "ppo_v8", "td3_v8_pink"):
        c = load_train_config(f"configs/train/{f}.yaml")
        assert c.gamma == 0.999 and c.normalize_obs and c.eval.select == "primary"
    with pytest.raises(ValueError):
        load_train_config("configs/train/ppo_v8.yaml", ["entropy_schedule={final: -3, at: 0.7}"])


@pytest.mark.slow
@pytest.mark.parametrize("cfg_name,ov", [
    ("sac_v8", ["sac.learning_starts=200", "eval.every_steps=400"]),
    ("td3_v8_pink", ["td3.learning_starts=200", "eval.every_steps=400"]),
    ("ppo_v8", ["n_envs=2", "ppo.batch_size=170", "eval.every_steps=400"]),
])
def test_v8_tiny_run(tmp_path, cfg_name, ov):
    from crane_rl.training.train_agent import train

    cfg = load_train_config(f"configs/train/{cfg_name}.yaml", ov + ["total_timesteps=700"])
    run_dir, status = train(cfg, f"tiny_{cfg_name}", 0, runs_root=tmp_path)
    err = run_dir / "error.txt"
    assert status == "done", err.read_text() if err.exists() else ""
    assert (run_dir / "vecnormalize.pkl").exists()
    m = load_model(run_dir)
    assert isinstance(m, ObsNormalizedModel)
    a, _ = m.predict(np.ones(8, dtype=np.float32), deterministic=True)
    assert np.all(np.abs(a) <= 1.0)
    if cfg_name == "sac_v8":
        assert m.model.target_entropy == pytest.approx(-3.0)  # switched at 70 %
