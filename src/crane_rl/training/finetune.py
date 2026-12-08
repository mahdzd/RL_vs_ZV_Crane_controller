"""SAC energy fine-tuning from a successful checkpoint (D-053 Block A, arms E1 / E2).

Same env, plant, observation (E/E_budget normalizer unchanged) and gamma as the source run; only
the reward changes. lr 1e-4 constant, fresh 1e6 buffer, ``learning_starts = 0`` (the loaded
policy collects the data from the first step), entropy coefficient fixed at the loaded model's
final value. Every ``eval_every`` steps one deterministic nominal episode (the nominal env is
deterministic) is logged to ``eval.csv`` and the model is saved to ``checkpoints/``.

E1 (hinge curriculum): the reward's energy reference f x E_ZV is stepped through ``stages``
(equal thirds). At a stage end, if the latest evaluation is a primary success (D-034, energy at
the original 1.2 x E_ZV), the next stage starts; otherwise the policy is rolled back to the last
checkpoint with primary success and f returns to the previous value for the rest of the run.
E2 (gated energy bonus) uses a reward config with a ``gated_energy`` block; no schedule.
"""

from __future__ import annotations

import csv
import datetime as _dt
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np


def _primary(m: dict[str, Any], E_ratio: float, task: Any) -> bool:
    return (m.get("failure") is None and abs(m["pos_err_m"]) <= task.tol_pos
            and abs(m["v_brake_mps"]) <= task.tol_vel
            and m["residual_deg"] <= task.tol_residual_deg and E_ratio <= 1.2)


def evaluate(model: Any, env_cfg: Any, shaping: dict | None, shaping_swing: dict | None
             ) -> dict[str, Any]:
    """One deterministic nominal episode -> D-034 metrics (primary uses 1.2 x E_ZV)."""
    from crane_rl.analysis.metrics import episode_metrics
    from crane_rl.analysis.tools import rollout_obs
    from crane_rl.envs.crane_env import CraneEnv

    tr, _ = rollout_obs(CraneEnv(env_cfg, record=True), model, 2999, None, True)
    m = episode_metrics(tr, env_cfg.sim.dt_ctrl)
    return {"e_x": m["pos_err_m"], "v_b": m["v_brake_mps"], "residual_deg": m["residual_deg"],
            "E_ratio_zv": m["E_ratio_zv"], "failed": m["failure"] is not None,
            "primary": _primary(m, m["E_ratio_zv"], env_cfg.task)}


def finetune(src_run: Path, arm: str, run_dir: Path, steps: int, seed: int,
             reward_config: str, stages: list[float] | None = None, eval_every: int = 25_000,
             lr: float = 1e-4, auto_entropy: float | None = None) -> dict[str, Any]:
    """Fine-tune ``src_run``'s final SAC model; returns a summary dict (also in meta.json)."""
    import torch
    import yaml
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback

    from crane_rl.config import load_env_config
    from crane_rl.training.factory import make_vec_env

    torch.set_num_threads(1)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    tsrc = yaml.safe_load((src_run / "train_config.yaml").read_text(encoding="utf-8"))
    shaping, shaping_swing = tsrc.get("shaping_x"), tsrc.get("shaping_swing")
    gamma = float(tsrc.get("sac", {}).get("gamma", 0.998))
    env_cfg = load_env_config(src_run / "env_config.yaml", reward_config=reward_config)
    venv = make_vec_env(env_cfg, n_envs=1, seed=seed, vec="dummy", gamma=gamma,
                        **({"shaping": shaping} if shaping else {}),
                        **({"shaping_swing": shaping_swing} if shaping_swing else {}))
    model = SAC.load(src_run / "final_model.zip", env=venv, device="cpu",
                     custom_objects={"learning_rate": lr, "lr_schedule": lambda _: lr,
                                     "learning_starts": 0, "buffer_size": 1_000_000})
    ent = float(torch.exp(model.log_ent_coef.detach()).item()) if getattr(
        model, "log_ent_coef", None) is not None else float(model.ent_coef_tensor.item())
    if auto_entropy is None:  # D-053: entropy coefficient frozen at the loaded value
        model.ent_coef_optimizer = None
        model.ent_coef_tensor = torch.tensor(ent, device=model.device)
    else:  # D-055 E3: automatic entropy tuning re-enabled toward a higher target (more exploration)
        model.target_entropy = float(auto_entropy)
    model.learning_starts = 0
    model.lr_schedule = lambda _: lr
    model.set_random_seed(seed)
    start = evaluate(model, env_cfg, shaping, shaping_swing)
    meta = {"status": "running", "arm": arm, "src_run": src_run.name, "seed": seed,
            "steps": steps, "reward_config": reward_config, "stages": stages, "lr": lr,
            "ent_coef_fixed": ent if auto_entropy is None else None, "auto_entropy": auto_entropy, "gamma": gamma, "shaping_x": shaping,
            "shaping_swing": shaping_swing, "start_eval": start, "pid": os.getpid(),
            "start_time": _dt.datetime.now().isoformat(timespec="seconds")}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    fields = ["step", "f_ref", "e_x", "v_b", "residual_deg", "E_ratio_zv", "failed", "primary",
              "steps_since_success", "event"]
    with open(run_dir / "eval.csv", "w", newline="", encoding="utf-8") as fh:
        csv.DictWriter(fh, fields).writeheader()

    def set_f(f: float | None) -> None:
        venv.env_method("set_reward_energy_ref", f)

    class Cb(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            self.stage = 0
            self.frozen = False
            self.f = stages[0] if stages else None
            self.last_success_ckpt = None
            self.last_success_step = 0
            self.next_eval = eval_every

        def _on_training_start(self) -> None:
            set_f(self.f)
            p = run_dir / "checkpoints" / "model_0.zip"
            self.model.save(p)
            if start["primary"]:
                self.last_success_ckpt, self.last_success_step = p, 0
            self._write(0, start, "start")

        def _write(self, step: int, ev: dict, event: str) -> None:
            row = {"step": step, "f_ref": self.f if self.f is not None else "", **ev,
                   "steps_since_success": step - self.last_success_step, "event": event}
            with open(run_dir / "eval.csv", "a", newline="", encoding="utf-8") as fh:
                csv.DictWriter(fh, fields).writerow({k: row[k] for k in fields})

        def _on_step(self) -> bool:
            n = self.num_timesteps
            if n < self.next_eval:
                return True
            self.next_eval += eval_every
            ev = evaluate(self.model, env_cfg, shaping, shaping_swing)
            p = run_dir / "checkpoints" / f"model_{n}.zip"
            self.model.save(p)
            event = ""
            if ev["primary"]:
                self.last_success_ckpt, self.last_success_step = p, n
            if stages and not self.frozen:
                stage_len = steps // len(stages)
                boundary = (self.stage + 1) * stage_len
                if n >= boundary and self.stage < len(stages) - 1:
                    if ev["primary"]:
                        self.stage += 1
                        self.f = stages[self.stage]
                        event = f"advance to f={self.f}"
                    else:
                        prev = stages[self.stage - 1] if self.stage > 0 else None
                        if self.last_success_ckpt is not None:
                            self.model.set_parameters(str(self.last_success_ckpt), exact_match=True)
                        self.f = prev
                        self.frozen = True
                        event = (f"rollback to {self.last_success_ckpt.name if self.last_success_ckpt else 'none'}"
                                 f", f={self.f}")
                    set_f(self.f)
            if n - self.last_success_step > 150_000 and "lost" not in event:
                event = (event + "; " if event else "") + "lost success > 150k"
            self._write(n, ev, event)
            return True

    cb = Cb()
    status = "done"
    try:
        model.learn(steps, callback=cb, reset_num_timesteps=True, progress_bar=False)
        model.save(run_dir / "final_model.zip")
    except Exception as exc:  # noqa: BLE001
        status = "crashed"
        (run_dir / "error.txt").write_text(repr(exc), encoding="utf-8")
    finally:
        venv.close()
    meta.update({"status": status, "end_time": _dt.datetime.now().isoformat(timespec="seconds"),
                 "last_success_ckpt": cb.last_success_ckpt.name if cb.last_success_ckpt else None,
                 "final_f": cb.f, "frozen": cb.frozen})
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def stage_list(text: str | None) -> list[float] | None:
    """'1.0,0.9,0.8' -> [1.0, 0.9, 0.8]."""
    if not text:
        return None
    vals = [float(v) for v in text.split(",")]
    if any(not math.isfinite(v) or v <= 0 for v in vals):
        raise ValueError("stages must be positive")
    return vals


__all__ = ["evaluate", "finetune", "stage_list", "np"]
