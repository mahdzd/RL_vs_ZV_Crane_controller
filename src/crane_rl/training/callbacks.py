"""SB3 callbacks: training-episode metrics, periodic evaluation (+ Q diagnostics), curriculum.

No reward arithmetic here: reward terms are read from ``info["reward_terms"]`` and summed per
episode for logging only.
"""

from __future__ import annotations

import csv
import math
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from crane_rl.config import EnvConfig
from crane_rl.envs.rewards import TERMS

LOGGED_METRICS = ("success", "residual_max_deg", "E_ratio_zv", "pos_err_abs_m",
                  "v_brake_abs_mps", "sat_frac_i", "zvness", "ep_return")
EVAL_KEYS = ("success", "success_primary", "residual_max_deg", "residual_rms_deg", "E_ratio_zv",
             "E_noregen_J",
             "pos_err_abs_m", "v_brake_abs_mps", "sat_frac_i", "zvness", "pulse_split_s",
             "ep_return", "failed")
FAILURE_REASONS = ("rail", "swing", "nan")
V8_TERMS = ("shaping_v8", "closeness_v8", "success_v8", "energy_hinge_v8")


def _finite(v: Any) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return math.nan
    return f if math.isfinite(f) else math.nan


def episode_summary(m: dict[str, Any], p1: dict[str, Any] | None = None) -> dict[str, float]:
    """Scalar summary of one ``episode_metrics`` dict (keys of LOGGED_METRICS / EVAL_KEYS).

    ``p1``: the env's ``phase1_metrics`` (primary success with the energy budget, D-034).
    """
    return {
        "success": float(bool(m.get("success"))),
        "success_primary": float(bool((p1 or {}).get("success"))) if p1 else math.nan,
        "residual_max_deg": _finite(m.get("residual_max_deg")),
        "residual_rms_deg": _finite(m.get("residual_rms_deg")),
        "E_ratio_zv": _finite(m.get("E_ratio_zv")),
        "E_noregen_J": _finite(m.get("E_noregen_J")),
        "pos_err_abs_m": abs(_finite(m.get("pos_err_m"))),
        "v_brake_abs_mps": abs(_finite(m.get("v_brake_mps"))),
        "sat_frac_i": _finite(m.get("sat_frac_i")),
        "zvness": _finite(m.get("zvness")),
        "pulse_split_s": _finite(m.get("pulse_split_s")),
        "ep_return": _finite(m.get("episode_return")),
        "failed": float(m.get("failure") is not None),
    }


def _nanmean(xs: Any) -> float:
    a = np.asarray(list(xs), dtype=float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else math.nan


class EpisodeMetricsCallback(BaseCallback):
    """Rolling means (last ``window`` training episodes) of env metrics under ``train/``, failure
    rate per reason, and per-term episode reward sums under ``reward/<term>``.

    For off-policy algorithms, ``warmup_steps`` > 0 also logs ``train/warmup_failure_rate``: the
    failure rate of the episodes that ended during the first ``warmup_steps`` env steps.
    """

    def __init__(self, keys: tuple[str, ...] = LOGGED_METRICS, window: int = 100,
                 warmup_steps: int = 0, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.keys = keys
        self.window = window
        self.warmup_steps = warmup_steps
        self.n_episodes = 0
        self.hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=window))
        self._term_acc: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.warmup_episodes = 0
        self.warmup_failures = 0

    def _on_step(self) -> bool:
        for idx, info in enumerate(self.locals.get("infos", [])):
            acc = self._term_acc[idx]
            for k, v in (info.get("reward_terms") or {}).items():
                acc[k] += float(v)
            m = info.get("episode_metrics")
            if m is None:
                continue
            self.n_episodes += 1
            s = episode_summary(m)
            for k in self.keys:
                self.hist[k].append(s[k])
            reason = m.get("failure")
            self.hist["failure_rate"].append(float(reason is not None))
            for r in FAILURE_REASONS:
                self.hist[f"failure_{r}"].append(float(reason == r))
            for k in TERMS:  # every registered term, 0 if absent this episode
                self.hist[f"reward/{k}"].append(acc.get(k, 0.0))
            for k in V8_TERMS:  # terms of the v8 form (absent otherwise)
                if k in acc or f"reward/{k}" in self.hist:
                    self.hist[f"reward/{k}"].append(acc.get(k, 0.0))
            p1 = info.get("phase1_metrics")
            if p1:  # Phase 1 metrics (D-034): primary success with the energy budget, effort
                for k in ("success", "zv_comparable"):
                    self.hist[f"{k}_primary" if k == "success" else k].append(float(p1[k]))
                for k in ("J_u_s", "J_du_per_s", "E_ratio_budget"):
                    self.hist[k].append(_finite(p1.get(k)))
            self._term_acc[idx] = defaultdict(float)
            if self.num_timesteps <= self.warmup_steps:
                self.warmup_episodes += 1
                self.warmup_failures += int(reason is not None)
            for k, d in self.hist.items():
                name = k if k.startswith("reward/") else f"train/{k}"
                self.logger.record(name, _nanmean(d))
            self.logger.record("train/episodes", self.n_episodes)
            if self.warmup_steps and self.warmup_episodes:
                self.logger.record("train/warmup_failure_rate",
                                   self.warmup_failures / self.warmup_episodes)
        return True

    @property
    def warmup_failure_rate(self) -> float:
        """Failure rate of the warm-up episodes (NaN if none)."""
        return self.warmup_failures / self.warmup_episodes if self.warmup_episodes else math.nan


def run_eval_episodes(model: Any, env_cfg: EnvConfig, seeds: list[int], deterministic: bool,
                      gamma: float | None = None, normalizer: Any = None,
                      base_command: dict[str, Any] | None = None
                      ) -> list[dict[str, Any]]:
    """Run ``model`` on a fresh single env for each seed; per-episode summaries.

    With ``gamma``, also the discounted return from the initial state and (off-policy models)
    the critic's Q(s0, pi(s0)) (min over critics) as ``q_init``. ``normalizer``: a
    ``VecNormalize`` whose ``normalize_obs`` is applied to observations (obs normalization).
    """
    if normalizer is not None:
        from crane_rl.training.algos import ObsNormalizedModel

        model = ObsNormalizedModel(model, normalizer)
    from crane_rl.envs.crane_env import CraneEnv

    env = CraneEnv(env_cfg)
    if base_command:  # D-055: evaluate residual policies through their base command
        from crane_rl.envs.wrappers import BaseCommandResidualWrapper

        env = BaseCommandResidualWrapper(env, np.load(base_command["path"]),
                                         float(base_command.get("scale", 0.25)))
    out = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        q_obs = model.normalize(obs) if hasattr(model, "normalize") else obs
        q_init = q_value(getattr(model, "model", model), q_obs) if gamma is not None else math.nan
        done, k, disc = False, 0, 0.0
        info: dict[str, Any] = {}
        while not done:
            a, _ = model.predict(obs, deterministic=deterministic)
            obs, r, done, trunc, info = env.step(a)
            disc += (gamma or 1.0) ** k * r
            k += 1
            done = done or trunc
        s = episode_summary(info["episode_metrics"], info.get("phase1_metrics"))
        s.update({"seed": seed, "return_init": disc if gamma is not None else math.nan,
                  "q_init": q_init})
        out.append(s)
    return out


def q_value(model: Any, obs: np.ndarray) -> float:
    """min_i Q_i(s, pi(s)) of an off-policy SB3 model (NaN for PPO)."""
    critic = getattr(model, "critic", None)
    if critic is None:
        return math.nan
    import torch as th

    a, _ = model.predict(obs, deterministic=True)
    obs_t, _ = model.policy.obs_to_tensor(obs)
    act_t = th.as_tensor(model.policy.scale_action(np.asarray(a).reshape(1, -1)),
                         dtype=th.float32, device=model.device)
    with th.no_grad():
        qs = critic(obs_t, act_t)
    return float(th.min(th.cat(qs, dim=1)).item())


def _better(a: dict[str, float], b: dict[str, float] | None, key: str = "success") -> bool:
    """Lexicographic: success rate (``key``) high, then residual low, then E_ratio low."""
    if b is None:
        return True
    ka = (-np.nan_to_num(a[key], nan=0.0), np.nan_to_num(a["residual_max_deg"], nan=1e9),
          np.nan_to_num(a["E_ratio_zv"], nan=1e9))
    kb = (-np.nan_to_num(b[key], nan=0.0), np.nan_to_num(b["residual_max_deg"], nan=1e9),
          np.nan_to_num(b["E_ratio_zv"], nan=1e9))
    return ka < kb


class PeriodicEvalCallback(BaseCallback):
    """Every ``every_steps`` env steps: deterministic episodes on a separate nominal env, logged
    under ``eval/`` (+ ``diag/q_init``, ``diag/return_init``), appended to
    ``<run>/eval/eval_log.csv`` and used to keep ``best_model.zip``. With ``images``, a plot of
    one deterministic episode vs ZV goes to TensorBoard (Images tab, ``eval/episode``)."""

    def __init__(self, env_cfg: EnvConfig, run_dir: Path, every_steps: int, n_episodes: int,
                 seed_base: int, gamma: float, images: bool = True, verbose: int = 0,
                 select: str = "loose", normalizer: Any = None,
                 base_command: dict[str, Any] | None = None) -> None:
        super().__init__(verbose)
        self.select_key = "success_primary" if select == "primary" else "success"
        self.normalizer = normalizer
        self.base_command = base_command
        self.images = images
        self._zv = None
        self.env_cfg = env_cfg
        self.run_dir = Path(run_dir)
        self.every = every_steps
        self.seeds = [seed_base + k for k in range(n_episodes)]
        self.gamma = gamma
        self.next_at = every_steps
        self.best: dict[str, float] | None = None
        self.t0 = time.time()
        self.csv_path = self.run_dir / "eval" / "eval_log.csv"

    def _on_training_start(self) -> None:
        self.t0 = time.time()

    def evaluate_now(self) -> dict[str, float]:
        """Run the evaluation, log it, append a CSV row, update ``best_model.zip``."""
        eps = run_eval_episodes(self.model, self.env_cfg, self.seeds, True, self.gamma,
                                self.normalizer, self.base_command)
        row: dict[str, float] = {"timesteps": float(self.num_timesteps),
                                 "wall_clock_s": time.time() - self.t0}
        for k in EVAL_KEYS:
            row[k] = _nanmean(e[k] for e in eps)
        row["q_init"] = _nanmean(e["q_init"] for e in eps)
        row["return_init"] = _nanmean(e["return_init"] for e in eps)
        for k in EVAL_KEYS:
            self.logger.record(f"eval/{'success_rate' if k == 'success' else k}", row[k])
        self.logger.record("diag/q_init", row["q_init"])
        self.logger.record("diag/return_init", row["return_init"])
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.csv_path.exists()
        with open(self.csv_path, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row), lineterminator="\n")
            if new:
                w.writeheader()
            w.writerow(row)
        self._log_episode_image()  # after the CSV row, so the progress image includes it
        if _better(row, self.best, self.select_key):
            self.best = row
            self.model.save(self.run_dir / "best_model.zip")
            if self.normalizer is not None:
                self.normalizer.save(str(self.run_dir / "best_vecnormalize.pkl"))
        return row

    def _log_episode_image(self) -> None:
        """Plot of one deterministic episode (x, theta, u vs ZV) -> TensorBoard Images tab."""
        if not self.images:
            return
        import matplotlib.pyplot as plt
        from stable_baselines3.common.logger import Figure

        from crane_rl.envs.crane_env import CraneEnv
        from crane_rl.evaluation.rollout import rollout
        from crane_rl.viz.rl_plots import plot_episode_snapshot

        env = CraneEnv(self.env_cfg, record=True)
        if self._zv is None:
            from crane_rl.baselines.policies import ShaperPolicy

            self._zv = rollout(env, ShaperPolicy(self.env_cfg, "zv"), self.seeds[0], label="zv")
        tr = rollout(env, self.model, self.seeds[0], label="policy")
        fig = plot_episode_snapshot(tr, self._zv)
        self.logger.record("eval/episode", Figure(fig, close=True),
                           exclude=("stdout", "log", "json", "csv"))
        plt.close(fig)
        self._log_progress_image()

    def _log_progress_image(self) -> None:
        """Loss and residual angle over training so far -> TensorBoard ``eval/progress``."""
        import matplotlib.pyplot as plt
        import pandas as pd
        from stable_baselines3.common.logger import Figure

        from crane_rl.viz.rl_plots import plot_training_progress

        prog_path = self.run_dir / "progress.csv"
        try:
            prog = pd.read_csv(prog_path) if prog_path.exists() else pd.DataFrame()
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            prog = pd.DataFrame()
        evals = pd.read_csv(self.csv_path) if self.csv_path.exists() else pd.DataFrame()
        zv_res = self._zv.metrics.get("residual_max_deg") if self._zv is not None else None
        fig = plot_training_progress(prog, evals, zv_res,
                                     self.env_cfg.task.tol_residual_deg)
        self.logger.record("eval/progress", Figure(fig, close=True),
                           exclude=("stdout", "log", "json", "csv"))
        plt.close(fig)

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_at:
            self.next_at += self.every
            self.evaluate_now()
        return True


class EntropyTargetScheduleCallback(BaseCallback):
    """SAC: switch the target entropy to ``final`` once ``at`` x total_timesteps is reached
    (e.g. -3 for the last 30 % of training, D-037). Logged as ``train/target_entropy``."""

    def __init__(self, final: float, at: float, total_timesteps: int, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.final, self.switch = float(final), int(at * total_timesteps)
        self.done = False

    def _on_step(self) -> bool:
        if not self.done and self.num_timesteps >= self.switch:
            self.model.target_entropy = self.final
            self.done = True
        self.logger.record("train/target_entropy", float(self.model.target_entropy))
        return True


class BudgetCurriculumCallback(BaseCallback):
    """Tightens ``energy_budget.factor`` at fractions of training via
    ``env_method("set_reward_overrides", ...)`` (effective from each env's next episode)."""

    def __init__(self, factors: list[float], switch_at: list[float], total_timesteps: int,
                 verbose: int = 0) -> None:
        super().__init__(verbose)
        self.factors = [float(f) for f in factors]
        self.switch_steps = [int(s * total_timesteps) for s in switch_at]
        self.stage = 0

    def _set(self, factor: float) -> None:
        self.training_env.env_method("set_reward_overrides",
                                     {"energy_budget": {"factor": factor}})

    def _on_training_start(self) -> None:
        self._set(self.factors[0])

    def _on_step(self) -> bool:
        while (self.stage < len(self.switch_steps)
               and self.num_timesteps >= self.switch_steps[self.stage]):
            self.stage += 1
            self._set(self.factors[self.stage])
        self.logger.record("curriculum/budget_factor", self.factors[self.stage])
        return True
