"""Algorithm-agnostic training run (PPO / SAC / TD3 / DDPG): run dir, model, callbacks, learn,
save, final evaluation. Crashed runs still get ``meta.json`` (``status: crashed``) + ``error.txt``.

Reproducibility: SB3 on CPU with a fixed seed is reproducible on the same machine and library
versions, not guaranteed across machines.
"""

from __future__ import annotations

import datetime as _dt
import math
import os
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import yaml

from crane_rl.config import config_hash, reward_hash, save_config
from crane_rl.training.config import TrainConfig, resolve_env_config
from crane_rl.utils.git import current_commit
from crane_rl.utils.io import load_json, make_run_dir, package_versions, save_json
from crane_rl.utils.seeding import seed_sequence, set_global_seeds


def _logger(run_dir: Path, formats: tuple[str, ...]) -> Any:
    from stable_baselines3.common.logger import (
        CSVOutputFormat,
        HumanOutputFormat,
        Logger,
        TensorBoardOutputFormat,
    )

    outs: list[Any] = []
    if "stdout" in formats:
        outs.append(HumanOutputFormat(sys.stdout))
    if "csv" in formats:
        outs.append(CSVOutputFormat(str(run_dir / "progress.csv")))
    if "tensorboard" in formats:
        (run_dir / "tb").mkdir(exist_ok=True)
        outs.append(TensorBoardOutputFormat(str(run_dir / "tb")))
    return Logger(str(run_dir), outs)


def update_meta(run_dir: Path, **fields: Any) -> None:
    """Merge ``fields`` into ``<run_dir>/meta.json``."""
    path = run_dir / "meta.json"
    meta = load_json(path) if path.exists() else {}
    meta.update(fields)
    save_json(meta, path)


def train(cfg: TrainConfig, run_name: str, seed: int | None = None,
          env_overrides: list[str] | None = None, reward_config: str | None = None,
          threads: int = 1, runs_root: str | Path | None = None,
          env_factory: Any = None) -> tuple[Path, str]:
    """Train one seed. Returns ``(run_dir, status)`` with status ``done`` or ``crashed``.

    ``env_factory`` (tests): replaces ``make_vec_env`` to inject a faulty env.
    """
    import torch

    from crane_rl.training.algos import build_model
    from crane_rl.training.callbacks import (
        BudgetCurriculumCallback,
        EntropyTargetScheduleCallback,
        EpisodeMetricsCallback,
        PeriodicEvalCallback,
        run_eval_episodes,
    )
    from crane_rl.training.factory import make_vec_env

    seed = cfg.seed if seed is None else int(seed)
    torch.set_num_threads(max(1, threads))
    set_global_seeds(seed)
    torch.use_deterministic_algorithms(False)
    env_cfg = resolve_env_config(cfg, env_overrides, reward_config)

    run_dir = make_run_dir(f"{run_name}_s{seed}", runs_root)
    tdict = cfg.to_dict()
    tdict["seed"] = seed
    if reward_config is not None:
        tdict["reward_config"] = reward_config
    tdict["env_overrides"] = list(cfg.env_overrides) + list(env_overrides or [])
    with open(run_dir / "train_config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(tdict, fh, sort_keys=False)
    save_config(env_cfg, run_dir / "env_config.yaml")
    commit = current_commit()
    t_start = time.time()
    save_json({
        "status": "running", "algo": cfg.algo, "run_name": run_name, "seed": seed,
        "git_commit": commit, "git_dirty": commit.endswith("-dirty"),
        "config_hash": config_hash(env_cfg), "reward_hash": reward_hash(env_cfg),
        "obs_mode": env_cfg.obs.mode, "oracle": env_cfg.obs.oracle,
        "reward_config": tdict.get("reward_config"), "env_config": cfg.env_config,
        "command": " ".join(sys.argv), "versions": package_versions(),
        "cpu": platform.processor() or platform.machine(), "n_envs": cfg.n_envs,
        "threads": threads, "device": cfg.device, "total_timesteps": cfg.total_timesteps,
        "gamma": cfg.gamma, "start_time": _dt.datetime.now().isoformat(timespec="seconds"),
        "pid": os.getpid(),
    }, run_dir / "meta.json")

    venv = None
    status = "done"
    cb_ep = None
    try:
        factory = env_factory or make_vec_env
        venv = factory(env_cfg, n_envs=cfg.n_envs, seed=seed, vec=cfg.vec,
                       normalize_reward=cfg.normalize_reward, gamma=cfg.gamma,
                       seeds=seed_sequence(seed, cfg.n_envs),
                       **({"normalize_obs": True} if cfg.normalize_obs else {}),
                       **({"shaping": cfg.shaping_x} if cfg.shaping_x else {}),
                       **({"shaping_swing": cfg.shaping_swing} if cfg.shaping_swing else {}),
                       **({"base_command": cfg.base_command} if cfg.base_command else {}))
        normalizer = venv if cfg.normalize_obs else None
        model = build_model(cfg, venv, seed, run_dir)
        model.set_logger(_logger(run_dir, cfg.log))
        from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback

        warm = int(cfg.hparams.get("learning_starts", 0)) if cfg.off_policy else 0
        cb_ep = EpisodeMetricsCallback(warmup_steps=warm)
        cbs = [cb_ep,
               PeriodicEvalCallback(env_cfg, run_dir, cfg.eval.every_steps, cfg.eval.n_episodes,
                                    cfg.eval.eval_seed_base, cfg.gamma,
                                    select=cfg.eval.select, normalizer=normalizer,
                                    base_command=cfg.base_command),
               CheckpointCallback(max(cfg.checkpoint_every_steps // cfg.n_envs, 1),
                                  str(run_dir / "checkpoints"), name_prefix="model")]
        if cfg.phase2_eval:
            from crane_rl.training.phase2_callbacks import Phase2MonitorCallback

            cbs.append(Phase2MonitorCallback(env_cfg, run_dir, cfg.gamma, cfg.shaping_x,
                                             base_command=cfg.base_command))
        if cfg.target_entropy_anneal:
            from crane_rl.training.phase2_callbacks import TargetEntropyAnnealCallback

            ta = cfg.target_entropy_anneal
            cbs.append(TargetEntropyAnnealCallback(cfg.total_timesteps, float(ta["start"]),
                                                   float(ta["end"]), -1.0, float(ta["final"])))
        if cfg.log_std_anneal:
            from crane_rl.training.phase2_callbacks import AnnealLogStdCallback

            la = cfg.log_std_anneal
            cbs.append(AnnealLogStdCallback(cfg.total_timesteps, float(la["start"]),
                                            float(la["end"]), float(la["final"])))
        if cfg.entropy_schedule:
            cbs.append(EntropyTargetScheduleCallback(float(cfg.entropy_schedule["final"]),
                                                     float(cfg.entropy_schedule["at"]),
                                                     cfg.total_timesteps))
        if cfg.curriculum:
            cbs.append(BudgetCurriculumCallback(cfg.curriculum["factors"],
                                                cfg.curriculum["switch_at"],
                                                cfg.total_timesteps))
        model.learn(cfg.total_timesteps, callback=CallbackList(cbs), progress_bar=False)
        model.save(run_dir / "final_model.zip")
        if cfg.normalize_reward or cfg.normalize_obs:
            venv.save(str(run_dir / "vecnormalize.pkl"))
        wall = time.time() - t_start
        seeds = [cfg.eval.eval_seed_base + k for k in range(cfg.eval.n_episodes)]
        eps = run_eval_episodes(model, env_cfg, seeds, True, cfg.gamma, normalizer,
                                cfg.base_command)
        save_json({"which": "final", "deterministic": True, "episodes": eps},
                  run_dir / "final_eval.json")
        e0 = eps[0]
        update_meta(run_dir, status=status, wall_clock_s=wall,
                    steps_per_s=model.num_timesteps / wall, env_steps=model.num_timesteps,
                    warmup_failure_rate=cb_ep.warmup_failure_rate if warm else None,
                    end_time=_dt.datetime.now().isoformat(timespec="seconds"))
        print(f"[{run_dir.name}] done: {model.num_timesteps} steps in {wall / 60:.1f} min "
              f"({model.num_timesteps / wall:,.0f} steps/s); final eval: "
              f"success={e0['success']:.0f} residual={e0['residual_max_deg']:.3f} deg "
              f"E/E_ZV={e0['E_ratio_zv']:.3f} "
              f"|pos_err|={e0['pos_err_abs_m']:.4f} m failed={e0['failed']:.0f}")
    except Exception:  # noqa: BLE001  (any crash is recorded, then reported)
        status = "crashed"
        (run_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        update_meta(run_dir, status=status, wall_clock_s=time.time() - t_start,
                    end_time=_dt.datetime.now().isoformat(timespec="seconds"))
        print(f"[{run_dir.name}] CRASHED; see {run_dir / 'error.txt'}", file=sys.stderr)
    finally:
        if venv is not None:
            venv.close()
    return run_dir, status


def final_metric(run_dir: Path, key: str) -> float:
    """Mean of ``key`` over the final-eval episodes of a run (NaN if missing)."""
    p = Path(run_dir) / "final_eval.json"
    if not p.exists():
        return math.nan
    eps = load_json(p)["episodes"]
    vals = [float(e[key]) for e in eps if e.get(key) is not None]
    return sum(vals) / len(vals) if vals else math.nan
