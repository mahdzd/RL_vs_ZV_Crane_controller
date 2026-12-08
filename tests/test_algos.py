"""Algorithm registry: build, save/load round trip, terminal flags in the replay buffer."""

import numpy as np
import pytest

from crane_rl.training.config import load_train_config
from crane_rl.utils.io import save_json

from .conftest import NOMINAL_CFG_PATH, ROOT

pytest.importorskip("stable_baselines3")
TRAIN = ROOT / "configs" / "train"


def _venv():
    from crane_rl.training.factory import make_vec_env

    return make_vec_env(NOMINAL_CFG_PATH, n_envs=1, seed=0, vec="dummy")


@pytest.mark.parametrize("algo", ["ppo", "sac", "td3", "ddpg"])
def test_build_and_load_roundtrip(tmp_path, algo):
    from crane_rl.training.algos import build_model, load_model

    ov = ["n_envs=1", "ppo.n_steps=512"] if algo == "ppo" else []
    cfg = load_train_config(TRAIN / f"{algo}_baseline.yaml", ov)
    venv = _venv()
    model = build_model(cfg, venv, seed=0)
    assert type(model).__name__.lower() == algo
    model.save(tmp_path / "final_model.zip")
    save_json({"algo": algo}, tmp_path / "meta.json")
    loaded = load_model(tmp_path)
    obs = np.random.default_rng(0).normal(size=(10, venv.observation_space.shape[0]))
    for o in obs.astype(np.float32):
        a1, _ = model.predict(o, deterministic=True)
        a2, _ = loaded.predict(o, deterministic=True)
        np.testing.assert_allclose(a1, a2, atol=1e-6)
    venv.close()


def test_load_model_needs_meta(tmp_path):
    from crane_rl.training.algos import load_model

    (tmp_path / "sac_final_model.zip").write_bytes(b"")
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "sac_final_model.zip")


def test_replay_buffer_stores_terminal():
    from crane_rl.training.algos import build_model

    cfg = load_train_config(TRAIN / "sac_baseline.yaml", ["sac.learning_starts=400",
                                                          "total_timesteps=1000"])
    venv = _venv()
    model = build_model(cfg, venv, seed=0)
    model.learn(200)  # > one episode (170 steps), no gradient steps yet
    rb = model.replay_buffer
    dones = rb.dones[: rb.pos, 0]
    assert dones[169] == 1.0 and dones[:169].sum() == 0
    assert rb.timeouts[: rb.pos].sum() == 0  # true terminals, never truncation
    venv.close()
