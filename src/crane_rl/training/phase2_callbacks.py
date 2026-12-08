"""Phase 2 plan callbacks (D-042): log_std annealing (arm N) and the eval.csv / train.csv monitor
read by ``scripts/watchdog.py``. No reward arithmetic here (score_v6 calls the v6 reward
function; the shaping term comes from the env wrapper)."""

from __future__ import annotations

import csv
import math
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from crane_rl.config import EnvConfig, load_env_config

EVAL_COLUMNS = ["step", "mode", "e_x_signed", "v_b", "theta_res_deg", "E_over_Ezv", "pass_x",
                "pass_v", "pass_theta", "pass_E", "primary", "progress", "sign_flips", "sat_frac",
                "max_abs_a", "mean_abs_mu", "log_std_mean", "return_own", "score_v6", "failed",
                "fail_reason", "q_mean", "ent_coef"]


class AnnealLogStdCallback(BaseCallback):
    """PPO (DiagGaussian, no gSDE): freeze ``log_std`` at ``start`` x total steps and lower it
    linearly from its mean then to ``final`` at ``end`` x total steps, hold to the end. Applied at
    every rollout start as ``log_std = min(log_std, s(t))``; logged as ``train/log_std_applied``."""

    def __init__(self, total_timesteps: int, start: float = 0.6, end: float = 0.9,
                 final: float = -2.5, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.total, self.start, self.end, self.final = total_timesteps, start, end, final
        self.s0: float | None = None

    def _on_rollout_start(self) -> None:
        import torch

        log_std = self.model.policy.log_std
        frac = self.model.num_timesteps / self.total  # (callback counter is stale here)
        if frac >= self.start:
            if self.s0 is None:
                self.s0 = float(log_std.detach().mean())
                log_std.requires_grad_(False)
            w = min(1.0, (frac - self.start) / (self.end - self.start))
            s = self.s0 + (self.final - self.s0) * w
            with torch.no_grad():
                log_std.copy_(torch.minimum(log_std, torch.full_like(log_std, s)))
        self.logger.record("train/log_std_applied", float(log_std.detach().mean()))

    def _on_step(self) -> bool:
        return True


class TargetEntropyAnnealCallback(BaseCallback):
    """SAC (arm SN): target entropy = ``initial`` until ``start`` x total steps, then linearly to
    ``final`` at ``end`` x total, then held. Logs ``train/target_entropy_applied``."""

    def __init__(self, total_timesteps: int, start: float = 0.6, end: float = 0.9,
                 initial: float = -1.0, final: float = -3.0, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.total, self.start, self.end = total_timesteps, start, end
        self.initial, self.final = initial, final

    def value(self, t: int) -> float:
        """Target entropy at env step ``t``."""
        frac = t / self.total
        w = min(1.0, max(0.0, (frac - self.start) / (self.end - self.start)))
        return self.initial + (self.final - self.initial) * w

    def _on_step(self) -> bool:
        self.model.target_entropy = self.value(self.model.num_timesteps)
        self.logger.record("train/target_entropy_applied", float(self.model.target_entropy))
        return True


def _v6_score_fn() -> Any:
    """v6 terminal score of an episode's metrics (one scale for every arm)."""
    from crane_rl.envs.rewards import TerminalContext, make_reward

    cfg = load_env_config("configs/env/crane_nominal.yaml",
                          reward_config="configs/reward/shared_v6.yaml")
    rf = make_reward(cfg.reward, cfg.task, 1.0)

    def score(m: dict[str, Any], E_budget: float) -> float:
        ctx = TerminalContext(
            pos_err_m=m["pos_err_m"], v_brake_mps=m["v_brake_mps"],
            residual_max_deg=m["residual_max_deg"], residual_rms_deg=m["residual_rms_deg"],
            residual_amp_lin_deg=m["residual_amp_lin_deg"], E_noregen_J=m["E_noregen_J"],
            E_budget_J=E_budget, E_ref_J=1.0, success=bool(m["success"]),
            failure=m.get("failure"))
        return float(rf.terminal(ctx)[0])

    return score


class Phase2MonitorCallback(BaseCallback):
    """Every ``every`` steps: ``n_det`` deterministic + stochastic episodes (seeds ``sto_seeds``)
    on the nominal env (with the run's shaping wrapper), one row each in ``<run>/eval.csv``;
    every ``train_every`` steps the rolling training return of the last 50 episodes in
    ``<run>/train.csv`` (+ a non-finite parameter flag)."""

    def __init__(self, env_cfg: EnvConfig, run_dir: Path, gamma: float,
                 shaping: dict[str, float] | None, every: int = 50_000, n_det: int = 5,
                 sto_seeds: tuple[int, ...] = (2000, 2001, 2002, 2003, 2004),
                 train_every: int = 10_000, verbose: int = 0,
                 base_command: dict[str, Any] | None = None) -> None:
        super().__init__(verbose)
        self.base_command = base_command
        self.env_cfg, self.run_dir = env_cfg, Path(run_dir)
        self.gamma, self.shaping = gamma, shaping
        self.every, self.n_det, self.sto_seeds = every, n_det, sto_seeds
        self.train_every = train_every
        self.next_eval, self.next_train = every, train_every
        self.returns: deque = deque(maxlen=50)
        self._acc: dict[int, float] = {}
        self.score_v6 = _v6_score_fn()

    def _make_env(self) -> Any:
        from crane_rl.envs.crane_env import CraneEnv
        from crane_rl.envs.wrappers import PositionShapingWrapper

        env = CraneEnv(self.env_cfg, record=True)
        if self.base_command:  # D-055: residual policies act through their base command
            import numpy as np

            from crane_rl.envs.wrappers import BaseCommandResidualWrapper

            env = BaseCommandResidualWrapper(env, np.load(self.base_command["path"]),
                                             float(self.base_command.get("scale", 0.25)))
        if self.shaping:
            env = PositionShapingWrapper(env, self.shaping.get("eta", 1.0),
                                         self.shaping.get("scale_m", 0.5), self.gamma)
        return env

    def _episode(self, env: Any, seed: int, deterministic: bool) -> dict[str, Any]:
        import torch

        from crane_rl.analysis.metrics import episode_metrics

        obs, _ = env.reset(seed=seed)
        pol = self.model.policy
        acts, mus, qs, ret, done, k, info = [], [], [], 0.0, False, 0, {}
        while not done:
            a, _ = self.model.predict(obs, deterministic=deterministic)
            a = float(np.clip(np.asarray(a).reshape(-1)[0], -1.0, 1.0))
            with torch.no_grad():
                ot, _ = pol.obs_to_tensor(obs)
                if hasattr(pol, "actor") and hasattr(pol.actor, "get_action_dist_params"):
                    mus.append(abs(float(pol.actor.get_action_dist_params(ot)[0][0, 0])))
                    at = torch.as_tensor(pol.scale_action(np.array([[a]], dtype=np.float32)))
                    qs.append(float(torch.min(torch.cat(self.model.critic(ot, at), dim=1))))
                elif hasattr(self.model, "critic") and hasattr(pol, "scale_action"):
                    at = torch.as_tensor(pol.scale_action(np.array([[a]], dtype=np.float32)))
                    qs.append(float(torch.min(torch.cat(self.model.critic(ot, at), dim=1))))
                elif hasattr(pol, "get_distribution"):
                    mus.append(abs(float(pol.get_distribution(ot).distribution.mean[0, 0])))
            acts.append(a)
            obs, r, done, trunc, info = env.step(np.array([a], dtype=np.float32))
            ret += self.gamma ** k * float(r)
            k += 1
            done = done or trunc
        m = info["episode_metrics"]
        tr = env.unwrapped.get_trajectory()
        p1 = episode_metrics(tr, self.env_cfg.sim.dt_ctrl)
        t = self.env_cfg.task
        D = abs(t.x_target - t.x0)
        failed = m.get("failure") is not None
        u = np.asarray(acts)
        log_std = getattr(pol, "log_std", None)
        return {
            "step": self.num_timesteps, "mode": "det" if deterministic else "sto",
            "e_x_signed": m["pos_err_m"], "v_b": abs(m["v_brake_mps"]),
            "theta_res_deg": m["residual_max_deg"], "E_over_Ezv": m["E_ratio_zv"],
            "pass_x": abs(m["pos_err_m"]) <= t.tol_pos,
            "pass_v": abs(m["v_brake_mps"]) <= t.tol_vel,
            "pass_theta": (not failed) and m["residual_max_deg"] <= t.tol_residual_deg,
            "pass_E": p1["E_ratio_budget"] <= 1.0, "primary": p1["success"],
            "progress": 1.0 - abs(m["pos_err_m"]) / D if math.isfinite(m["pos_err_m"]) else 0.0,
            "sign_flips": int(np.sum(np.diff(np.sign(u)) != 0)),
            "sat_frac": float(np.mean(np.abs(u) >= 0.99)), "max_abs_a": float(np.max(np.abs(u))),
            "mean_abs_mu": float(np.mean(mus)) if mus else math.nan,
            "log_std_mean": float(log_std.detach().mean()) if log_std is not None else math.nan,
            "return_own": ret, "score_v6": self.score_v6(m, tr.params["E_budget"]),
            "failed": failed, "fail_reason": m.get("failure") or "",
            "q_mean": float(np.mean(qs)) if qs else math.nan,
            "ent_coef": self._ent_coef(),
        }

    def _ent_coef(self) -> float:
        log_ent = getattr(self.model, "log_ent_coef", None)
        if log_ent is None:
            return math.nan
        import torch

        return float(torch.exp(log_ent.detach()).reshape(-1)[0])

    def _write(self, name: str, rows: list[dict[str, Any]], cols: list[str]) -> None:
        path = self.run_dir / name
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
            if new:
                w.writeheader()
            for r in rows:
                w.writerow(r)

    def _on_step(self) -> bool:
        rewards = self.locals.get("rewards")
        dones = self.locals.get("dones")
        if rewards is not None and dones is not None:
            for i, (r, d) in enumerate(zip(np.asarray(rewards), np.asarray(dones), strict=False)):
                self._acc[i] = self._acc.get(i, 0.0) + float(r)
                if d:
                    self.returns.append(self._acc[i])
                    self._acc[i] = 0.0
        if self.num_timesteps >= self.next_train:
            self.next_train += self.train_every
            nonfinite = any(not bool(np.isfinite(p.detach().cpu().numpy()).all())
                            for p in self.model.policy.parameters())
            self._write("train.csv", [{"step": self.num_timesteps,
                                       "return_last50": float(np.mean(self.returns))
                                       if self.returns else math.nan,
                                       "n_episodes": len(self.returns),
                                       "nonfinite_params": nonfinite}],
                        ["step", "return_last50", "n_episodes", "nonfinite_params"])
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.every
            env = self._make_env()
            rows = [self._episode(env, 1000 + k, True) for k in range(self.n_det)]
            rows += [self._episode(env, s, False) for s in self.sto_seeds]
            self._write("eval.csv", rows, EVAL_COLUMNS)
        return True
