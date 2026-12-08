"""Train config loading, override routing and validation."""

import pytest

from crane_rl.training.config import (
    load_train_config,
    resolve_env_config,
    split_overrides,
)

from .conftest import ROOT

TRAIN = ROOT / "configs" / "train"


def test_ppo_baseline_values():
    c = load_train_config(TRAIN / "ppo_baseline.yaml")
    assert c.algo == "ppo" and c.n_envs == 8 and c.total_timesteps == 2_000_000
    assert c.hparams["gamma"] == 0.998 and c.hparams["batch_size"] == 512
    assert c.policy_kwargs["log_std_init"] == -1.0
    assert c.eval.every_steps == 50_000 and c.eval.eval_seed_base == 10_000
    assert c.curriculum is None and not c.off_policy


def test_split_overrides():
    tr, env = split_overrides(["ppo.ent_coef=0.005", "obs.mode=open_loop",
                               "reward.weights.residual=2.0", "n_envs=2", "eval.n_episodes=3"])
    assert tr == ["ppo.ent_coef=0.005", "n_envs=2", "eval.n_episodes=3"]
    assert env == ["obs.mode=open_loop", "reward.weights.residual=2.0"]


def test_overrides_reach_both_configs():
    c = load_train_config(TRAIN / "ppo_baseline.yaml", ["ppo.ent_coef=0.005"])
    assert c.hparams["ent_coef"] == 0.005
    env = resolve_env_config(c, ["obs.mode=open_loop", "reward.weights.residual=2.0"])
    assert env.obs.mode == "open_loop" and env.reward.weights["residual"] == 2.0
    assert env.reward.gamma == 0.998  # from shared_v6


@pytest.mark.parametrize("ov", [["ppo.batch_size=500"], ["algo=sac"], ["bogus=1"],
                                ["eval.foo=1"], ["vec=thread"]])
def test_invalid_train_config(ov):
    with pytest.raises(ValueError):
        load_train_config(TRAIN / "ppo_baseline.yaml", ov)


def test_gamma_mismatch_with_progress_raises():
    c = load_train_config(TRAIN / "ppo_baseline.yaml", ["ppo.gamma=0.99"])
    resolve_env_config(c)  # progress off: fine
    with pytest.raises(ValueError, match="gamma"):
        resolve_env_config(c, ["reward.weights.progress=1.0"])


@pytest.mark.parametrize("algo", ["sac", "td3", "ddpg"])
def test_offpolicy_configs(algo):
    c = load_train_config(TRAIN / f"{algo}_baseline.yaml")
    assert c.algo == algo and c.off_policy and c.n_envs == 1
    assert (c.action_noise is not None) == (algo in ("td3", "ddpg"))
    with pytest.raises(ValueError):
        load_train_config(TRAIN / f"{algo}_baseline.yaml", [f"{algo}.learning_starts=600000"])


def test_same_gamma_and_reward_all_algos():
    cfgs = [load_train_config(TRAIN / f"{a}_baseline.yaml") for a in ("ppo", "sac", "td3", "ddpg")]
    assert {c.gamma for c in cfgs} == {0.998}
    assert {c.reward_config for c in cfgs} == {"configs/reward/shared_v6.yaml"}


def test_action_noise_only_td3_ddpg():
    with pytest.raises(ValueError):
        load_train_config(TRAIN / "sac_baseline.yaml", ["action_noise={type: normal}"])


def test_curriculum_validation():
    c = load_train_config(TRAIN / "ppo_baseline.yaml", [
        "curriculum={type: budget, factors: [2.0, 1.5, 1.2], switch_at: [0.3, 0.6]}"])
    assert c.curriculum["factors"] == [2.0, 1.5, 1.2]
    with pytest.raises(ValueError):
        load_train_config(TRAIN / "ppo_baseline.yaml", [
            "curriculum={type: budget, factors: [2.0], switch_at: [0.3]}"])
