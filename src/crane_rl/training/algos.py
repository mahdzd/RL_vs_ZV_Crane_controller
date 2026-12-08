"""Algorithm registry: build an SB3 model from a :class:`TrainConfig`, load a saved model.

PPO (Schulman et al. 2017), SAC (Haarnoja et al. 2018), TD3 (Fujimoto et al. 2018) and DDPG
(Lillicrap et al. 2016), all from Stable-Baselines3 (Raffin et al. 2021). No custom algorithms.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from crane_rl.training.config import TrainConfig
from crane_rl.training.schedules import make_schedule
from crane_rl.utils.io import load_json

_ACTIVATIONS = ("tanh", "relu", "elu", "leaky_relu")


def algo_class(name: str) -> type:
    """SB3 class for ``ppo | sac | td3 | ddpg``."""
    from stable_baselines3 import DDPG, PPO, SAC, TD3

    algos = {"ppo": PPO, "sac": SAC, "td3": TD3, "ddpg": DDPG}
    if name not in algos:
        raise ValueError(f"unknown algo {name!r}; known: {sorted(algos)}")
    return algos[name]


def _policy_kwargs(cfg: TrainConfig) -> dict[str, Any]:
    import torch.nn as nn

    pk = dict(cfg.policy_kwargs)
    act = pk.get("activation_fn")
    if isinstance(act, str):
        if act not in _ACTIVATIONS:
            raise ValueError(f"policy_kwargs.activation_fn must be one of {_ACTIVATIONS}")
        pk["activation_fn"] = {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU,
                               "leaky_relu": nn.LeakyReLU}[act]
    if cfg.algo != "ppo":
        for k in ("ortho_init", "log_std_init"):
            if k in pk and cfg.algo != "sac":
                raise ValueError(f"policy_kwargs.{k} is not valid for {cfg.algo}")
    return pk


class PinkActionNoise:
    """Colored (1/f^beta) Gaussian action noise, regenerated per episode (Eberhard et al. 2023).

    A sequence of ``length`` samples per action dimension is drawn at ``reset`` by shaping white
    noise in the frequency domain (|X(f)| ~ f^(-beta/2)) and scaling to std ``sigma``; ``__call__``
    returns the next sample. beta = 1 is pink noise. Own seeded generator.
    """

    def __init__(self, sigma: float, n_actions: int = 1, beta: float = 1.0, length: int = 170,
                 seed: int | None = None) -> None:
        self.sigma, self.n, self.beta, self.length = float(sigma), n_actions, float(beta), length
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> None:
        """Draw a new colored sequence."""
        f = np.fft.rfftfreq(self.length)
        scale = np.ones_like(f)
        scale[1:] = f[1:] ** (-self.beta / 2.0)
        scale[0] = 0.0
        spec = (self.rng.standard_normal((self.n, f.size))
                + 1j * self.rng.standard_normal((self.n, f.size))) * scale
        x = np.fft.irfft(spec, n=self.length, axis=1)
        x /= x.std(axis=1, keepdims=True) + 1e-12
        self.seq = self.sigma * x
        self.k = 0

    def __call__(self) -> np.ndarray:
        """Next noise sample (wraps if an episode is longer than ``length``)."""
        out = self.seq[:, self.k % self.length]
        self.k += 1
        return out


def make_action_noise(spec: dict[str, Any] | None, n_actions: int = 1) -> Any:
    """SB3 action noise from ``{type: normal|ou|pink, sigma, theta, beta, length}``."""
    if spec is None:
        return None
    if spec["type"] == "pink":
        return PinkActionNoise(float(spec.get("sigma", 0.1)), n_actions,
                               float(spec.get("beta", 1.0)), int(spec.get("length", 170)),
                               spec.get("seed"))
    from stable_baselines3.common.noise import NormalActionNoise, OrnsteinUhlenbeckActionNoise

    sigma = float(spec.get("sigma", 0.1)) * np.ones(n_actions)
    mean = np.zeros(n_actions)
    if spec["type"] == "normal":
        return NormalActionNoise(mean, sigma)
    return OrnsteinUhlenbeckActionNoise(mean, sigma, theta=float(spec.get("theta", 0.15)))


def build_model(cfg: TrainConfig, env: Any, seed: int, run_dir: Path | None = None) -> Any:
    """SB3 model for ``cfg.algo`` with its hyperparameter block (untuned defaults from YAML)."""
    cls = algo_class(cfg.algo)
    h = dict(cfg.hparams)
    if cfg.algo == "ppo":
        h["learning_rate"] = make_schedule(h.pop("lr_schedule", "constant"),
                                           float(h.get("learning_rate", 3e-4)))
    policy: Any = cfg.policy
    if policy == "AsymTimeOnlyPolicy":  # D-055: time-only actor, full-state critic
        from crane_rl.training.asym import ASYM_POLICIES

        policy = ASYM_POLICIES[cfg.algo]
    kwargs: dict[str, Any] = dict(
        policy=policy, env=env, seed=seed, device=cfg.device, verbose=0,
        policy_kwargs=_policy_kwargs(cfg), **h)
    if cfg.algo in ("td3", "ddpg"):
        kwargs["action_noise"] = make_action_noise(cfg.action_noise,
                                                   int(np.prod(env.action_space.shape)))
    if run_dir is not None and "tensorboard" in cfg.log:
        kwargs["tensorboard_log"] = str(run_dir / "tb")
    return cls(**kwargs)


def find_meta(path: Path) -> Path:
    """``meta.json`` next to a model zip or in a run dir (also one level up for checkpoints/)."""
    path = Path(path)
    cands = [path / "meta.json"] if path.is_dir() else []
    cands += [path.parent / "meta.json", path.parent.parent / "meta.json"]
    for c in cands:
        if c.exists():
            return c
    raise FileNotFoundError(f"no meta.json found for {path}")


def model_path(run_or_zip: Path, which: str = "final") -> Path:
    """Model zip: the path itself, or ``<run>/<which>_model.zip``."""
    p = Path(run_or_zip)
    return p if p.suffix == ".zip" else p / f"{which}_model.zip"


class ObsNormalizedModel:
    """A saved SB3 model plus its frozen ``VecNormalize`` observation statistics.

    ``predict`` normalizes raw env observations first, so every evaluation tool can use it like a
    plain model; ``normalize`` exposes the transform; other attributes go to the model.
    """

    def __init__(self, model: Any, vecnorm: Any) -> None:
        self.model, self.vecnorm = model, vecnorm

    def normalize(self, obs: np.ndarray) -> np.ndarray:
        """Normalized observation(s) with the training statistics (no update)."""
        return self.vecnorm.normalize_obs(np.asarray(obs, dtype=np.float32))

    def predict(self, obs: np.ndarray, state: Any = None, episode_start: Any = None,
                deterministic: bool = False) -> Any:
        """``model.predict`` on the normalized observation."""
        return self.model.predict(self.normalize(obs), state=state, episode_start=episode_start,
                                  deterministic=deterministic)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.model, name)


def load_vecnormalize(path: Path) -> Any:
    """Frozen ``VecNormalize`` statistics from ``vecnormalize.pkl`` (no venv attached)."""
    import pickle

    with open(path, "rb") as fh:
        vn = pickle.load(fh)  # noqa: S301 (our own training artefact)
    vn.training = False
    return vn


def load_model(run_or_zip: str | Path, which: str = "final", device: str = "cpu") -> Any:
    """Load a saved model; the algorithm comes from ``meta.json`` (never from the file name).

    If the run normalized observations (``<which>_vecnormalize.pkl`` or ``vecnormalize.pkl``
    with ``norm_obs``), returns an :class:`ObsNormalizedModel`.
    """
    zp = model_path(Path(run_or_zip), which)
    algo = load_json(find_meta(zp))["algo"]
    model = algo_class(algo).load(str(zp), device=device)
    stem = zp.name.removesuffix("_model.zip")
    for cand in (zp.parent / f"{stem}_vecnormalize.pkl", zp.parent / "vecnormalize.pkl",
                 zp.parent.parent / "vecnormalize.pkl"):
        if cand.exists():
            vn = load_vecnormalize(cand)
            if getattr(vn, "norm_obs", False):
                return ObsNormalizedModel(model, vn)
            break
    return model
