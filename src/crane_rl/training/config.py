"""Training configuration: :class:`TrainConfig` + YAML loader with ``--set`` routing.

A train YAML has top-level run settings, one hyperparameter block named after ``algo``
(``ppo:``, ``sac:``, ``td3:`` or ``ddpg:``), ``policy_kwargs``, ``eval`` and optional
``action_noise`` (td3/ddpg) and ``curriculum``. ``--set`` keys whose first part is an env group
(``plant.``, ``obs.``, ``reward.`` ...) go to the env/reward config; all others to the train
config.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from crane_rl.config import EnvConfig, apply_overrides, load_env_config
from crane_rl.utils.io import project_root

ALGO_NAMES = ("ppo", "sac", "td3", "ddpg")
OFF_POLICY = ("sac", "td3", "ddpg")
ENV_GROUPS = ("plant", "motor", "sim", "task", "obs", "action", "reward", "failure",
              "randomization")
TOP_KEYS = {"algo", "policy", "env_config", "reward_config", "env_overrides", "n_envs", "vec",
            "total_timesteps", "seed", "device", "policy_kwargs", "normalize_reward", "eval",
            "checkpoint_every_steps", "log", "curriculum", "action_noise", "normalize_obs",
            "entropy_schedule", "shaping_x", "log_std_anneal", "phase2_eval",
            "target_entropy_anneal", "shaping_swing", "base_command", *ALGO_NAMES}
NOISE_TYPES = ("normal", "ou", "pink")
EVAL_KEYS = {"every_steps", "n_episodes", "eval_seed_base", "select"}
SELECT_MODES = ("loose", "primary")


@dataclass(frozen=True)
class EvalSettings:
    """Periodic evaluation: every ``every_steps`` env steps, ``n_episodes`` deterministic
    episodes with seeds ``eval_seed_base + k`` (disjoint from training seeds)."""

    every_steps: int = 50_000
    n_episodes: int = 5
    eval_seed_base: int = 10_000
    select: str = "loose"  # best_model by env success (loose) or by primary success (D-034)


@dataclass(frozen=True)
class TrainConfig:
    """Resolved training configuration (see module docstring). ``hparams`` is the algorithm
    block (passed to the SB3 constructor after schedule handling)."""

    algo: str
    policy: str
    env_config: str
    reward_config: str | None
    env_overrides: tuple[str, ...]
    n_envs: int
    vec: str
    total_timesteps: int
    seed: int
    device: str
    hparams: dict[str, Any]
    policy_kwargs: dict[str, Any]
    action_noise: dict[str, Any] | None
    normalize_reward: bool
    eval: EvalSettings
    checkpoint_every_steps: int
    log: tuple[str, ...]
    curriculum: dict[str, Any] | None
    raw: dict[str, Any] = field(repr=False, default_factory=dict)
    normalize_obs: bool = False
    entropy_schedule: dict[str, Any] | None = None
    shaping_x: dict[str, Any] | None = None  # D-042: {eta, scale_m} position-only shaping
    log_std_anneal: dict[str, Any] | None = None  # D-042: {start, end, final} (arm N)
    phase2_eval: bool = False  # D-042: eval.csv / train.csv monitor for the watchdog
    target_entropy_anneal: dict[str, Any] | None = None  # D-042 SAC arm SN: {start, end, final}
    shaping_swing: dict[str, Any] | None = None  # D-044 arm T3: {eta, a_ref_deg}
    base_command: dict[str, Any] | None = None  # D-053 arm R1: {path, scale}

    @property
    def gamma(self) -> float:
        """Discount factor of the algorithm."""
        return float(self.hparams.get("gamma", 0.99))

    @property
    def off_policy(self) -> bool:
        """True for sac / td3 / ddpg."""
        return self.algo in OFF_POLICY

    def to_dict(self) -> dict[str, Any]:
        """The raw (overridden) YAML dict, for saving as ``train_config.yaml``."""
        return copy.deepcopy(self.raw)


def split_overrides(items: list[str] | None) -> tuple[list[str], list[str]]:
    """Route ``key=value`` items: (train overrides, env overrides)."""
    train, env = [], []
    for item in items or []:
        key = item.split("=", 1)[0].strip()
        (env if key.split(".")[0] in ENV_GROUPS else train).append(item)
    return train, env


def _resolve_path(p: str | None) -> str | None:
    if p is None:
        return None
    path = Path(p)
    if not path.is_absolute() and not path.exists():
        path = project_root() / path
    return str(path)


def train_config_from_dict(data: dict[str, Any], overrides: list[str] | None = None
                           ) -> TrainConfig:
    """Build and validate a :class:`TrainConfig` from a raw dict plus train overrides."""
    data = apply_overrides(data, overrides)
    unknown = set(data) - TOP_KEYS
    if unknown:
        raise ValueError(f"train config: unknown keys {sorted(unknown)}")
    algo = str(data.get("algo", "ppo"))
    if algo not in ALGO_NAMES:
        raise ValueError(f"train config: algo must be one of {ALGO_NAMES}, got {algo!r}")
    blocks = [a for a in ALGO_NAMES if a in data]
    if blocks != [algo]:
        raise ValueError(f"train config: need exactly one hyperparameter block '{algo}:', "
                         f"found {blocks}")
    ev = data.get("eval") or {}
    if set(ev) - EVAL_KEYS:
        raise ValueError(f"train config: unknown eval keys {sorted(set(ev) - EVAL_KEYS)}")
    cfg = TrainConfig(
        algo=algo,
        policy=str(data.get("policy", "MlpPolicy")),
        env_config=str(data.get("env_config", "configs/env/crane_nominal.yaml")),
        reward_config=data.get("reward_config"),
        env_overrides=tuple(data.get("env_overrides") or ()),
        n_envs=int(data.get("n_envs", 8)),
        vec=str(data.get("vec", "subproc")),
        total_timesteps=int(data.get("total_timesteps", 1_000_000)),
        seed=int(data.get("seed", 0)),
        device=str(data.get("device", "cpu")),
        hparams=dict(data[algo] or {}),
        policy_kwargs=dict(data.get("policy_kwargs") or {}),
        action_noise=data.get("action_noise"),
        normalize_reward=bool(data.get("normalize_reward", False)),
        eval=EvalSettings(**{k: (str(v) if k == "select" else int(v)) for k, v in ev.items()}),
        checkpoint_every_steps=int(data.get("checkpoint_every_steps", 250_000)),
        log=tuple(data.get("log") or ("stdout", "csv", "tensorboard")),
        curriculum=data.get("curriculum"),
        raw=data,
        normalize_obs=bool(data.get("normalize_obs", False)),
        entropy_schedule=data.get("entropy_schedule"),
        shaping_x=data.get("shaping_x"),
        log_std_anneal=data.get("log_std_anneal"),
        phase2_eval=bool(data.get("phase2_eval", False)),
        target_entropy_anneal=data.get("target_entropy_anneal"),
        shaping_swing=data.get("shaping_swing"),
        base_command=data.get("base_command"),
    )
    validate_train_config(cfg)
    return cfg


def load_train_config(path: str | Path, overrides: list[str] | None = None) -> TrainConfig:
    """Load a train YAML and apply train-side overrides."""
    with open(_resolve_path(str(path)) or path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return train_config_from_dict(data, overrides)


def validate_train_config(cfg: TrainConfig) -> None:
    """Raise ``ValueError`` for inconsistent settings (env-independent checks)."""
    if cfg.vec not in ("subproc", "dummy"):
        raise ValueError(f"vec must be subproc or dummy, got {cfg.vec!r}")
    if cfg.n_envs < 1 or cfg.total_timesteps < 1:
        raise ValueError("n_envs and total_timesteps must be positive")
    h = cfg.hparams
    if not 0.0 < cfg.gamma <= 1.0:
        raise ValueError("gamma must be in (0, 1]")
    if cfg.algo == "ppo":
        n_steps, bs = int(h.get("n_steps", 2048)), int(h.get("batch_size", 64))
        if (n_steps * cfg.n_envs) % bs != 0:
            raise ValueError(f"ppo: n_steps * n_envs ({n_steps * cfg.n_envs}) must be divisible "
                             f"by batch_size ({bs})")
        if h.get("lr_schedule", "constant") not in ("linear", "constant"):
            raise ValueError("ppo.lr_schedule must be linear or constant")
    else:
        if int(h.get("learning_starts", 100)) >= cfg.total_timesteps:
            raise ValueError(f"{cfg.algo}: learning_starts must be < total_timesteps")
    if cfg.action_noise is not None:
        if cfg.algo not in ("td3", "ddpg"):
            raise ValueError("action_noise is only for td3 / ddpg")
        if cfg.action_noise.get("type") not in NOISE_TYPES:
            raise ValueError(f"action_noise.type must be one of {NOISE_TYPES}")
    if cfg.eval.select not in SELECT_MODES:
        raise ValueError(f"eval.select must be one of {SELECT_MODES}")
    if cfg.entropy_schedule is not None:
        es = cfg.entropy_schedule
        if cfg.algo != "sac" or set(es) != {"final", "at"} or not 0.0 < float(es["at"]) < 1.0:
            raise ValueError("entropy_schedule: sac only, {final: <target entropy>, at: <0-1>}")
    if cfg.log_std_anneal is not None:
        la = cfg.log_std_anneal
        if cfg.algo != "ppo" or cfg.hparams.get("use_sde") or set(la) != {"start", "end", "final"}:
            raise ValueError("log_std_anneal: ppo without gSDE, {start, end, final}")
    if cfg.shaping_x is not None and set(cfg.shaping_x) - {"eta", "scale_m"}:
        raise ValueError("shaping_x: {eta, scale_m}")
    if cfg.curriculum is not None:
        c = cfg.curriculum
        if c.get("type") != "budget" or len(c.get("factors", [])) != len(c.get("switch_at",
                                                                                 [])) + 1:
            raise ValueError("curriculum: {type: budget, factors: [f0, f1, ...], "
                             "switch_at: [s1, ...]} with len(factors) = len(switch_at) + 1")


def resolve_env_config(cfg: TrainConfig, env_overrides: list[str] | None = None,
                       reward_config: str | None = None) -> EnvConfig:
    """Env config of a run: env YAML -> reward YAML -> env_overrides (config) -> CLI overrides.

    Also checks ``reward.gamma == gamma`` when the potential-based progress term is on.
    """
    rc = reward_config if reward_config is not None else cfg.reward_config
    env_cfg = load_env_config(_resolve_path(cfg.env_config) or cfg.env_config,
                              list(cfg.env_overrides) + list(env_overrides or []),
                              reward_config=_resolve_path(rc))
    shaping = env_cfg.reward.weights["progress"] != 0.0 or env_cfg.reward.form == "v8"
    if shaping and abs(env_cfg.reward.gamma - cfg.gamma) > 1e-12:
        raise ValueError(f"reward.gamma ({env_cfg.reward.gamma}) must equal {cfg.algo}.gamma "
                         f"({cfg.gamma}) when potential-based shaping is on")
    return env_cfg
