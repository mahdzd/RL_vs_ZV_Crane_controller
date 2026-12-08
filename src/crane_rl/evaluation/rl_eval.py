"""Evaluate trained agents and the baselines through the same env (PPO spec Section 5.1).

Each run is evaluated with **its own** saved env config (incl. reward) and the baselines are
rolled out in that same config, with the same seeds. One metrics row per controller x run x
setting x eval seed; settings: ``nominal`` (deterministic), ``stochastic`` (policy noise) and
``off_nominal`` (cable length sweep, deterministic).
"""

from __future__ import annotations

import glob
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from crane_rl.config import EnvConfig, config_hash, load_env_config, reward_hash
from crane_rl.envs.crane_env import CraneEnv
from crane_rl.evaluation.rollout import rollout
from crane_rl.evaluation.trajectory import Trajectory
from crane_rl.utils.io import load_json

BASELINES = ("unshaped", "zv", "zvd")


def expand_runs(patterns: list[str]) -> list[Path]:
    """Run dirs from paths or glob patterns (PowerShell does not expand globs)."""
    out: list[Path] = []
    for p in patterns:
        hits = sorted(glob.glob(p)) if any(c in p for c in "*?[") else [p]
        for h in hits:
            hp = Path(h)
            if hp.is_dir() and (hp / "meta.json").exists() and hp not in out:
                out.append(hp)
    return out


def load_eval_config(path: str | Path) -> dict[str, Any]:
    """The eval YAML as a dict."""
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


class NoisyPolicy:
    """Deterministic actor + Gaussian action noise (stochastic setting for td3/ddpg)."""

    def __init__(self, model: Any, sigma: float, seed: int) -> None:
        self.model = model
        self.sigma = sigma
        self.rng = np.random.default_rng(seed)

    def predict(self, obs: np.ndarray, state: Any = None, episode_start: Any = None,
                deterministic: bool = True) -> tuple[np.ndarray, None]:
        """Actor action plus N(0, sigma^2), clipped to [-1, 1]."""
        a, _ = self.model.predict(obs, deterministic=True)
        a = np.clip(a + self.sigma * self.rng.standard_normal(np.shape(a)), -1.0, 1.0)
        return a.astype(np.float32), None


def omega_ratio_to_l(cfg: EnvConfig, ratio: float) -> float:
    """Cable length [m] whose omega_n is ``ratio`` x the nominal omega_n."""
    omega_nom = math.sqrt(cfg.plant.g / cfg.plant.l)
    return cfg.plant.g / (ratio * omega_nom) ** 2


def variant_name(cfg: EnvConfig) -> str:
    """Obs mode, ``+oracle`` if the oracle flag is on."""
    return cfg.obs.mode + ("+oracle" if cfg.obs.oracle else "")


def _row(traj: Trajectory, **fields: Any) -> dict[str, Any]:
    m = {k: v for k, v in traj.metrics.items() if k != "params"}
    p = traj.params
    zeta = float(p.get("zeta", 0.0) or 0.0)
    T_d = 2 * math.pi / (p["omega_n"] * math.sqrt(1 - zeta**2))
    ps = m.get("pulse_split_s")
    row = dict(fields)
    row.update(m)
    row.update({"l_m": p["l"], "mp_kg": p["mp"], "omega_ratio": p["omega_ratio"],
                "pulse_split_err_s": (ps - T_d / 2) if ps is not None else math.nan,
                "failure": m.get("failure") or ""})
    return row


def _settings(ev: dict[str, Any], cfg: EnvConfig) -> list[tuple[str, list[int], bool,
                                                                  dict | None, float]]:
    """(setting, seeds, deterministic, reset options, omega_ratio)."""
    nom = ev["nominal"]["seeds"]
    out = [("nominal", nom, bool(ev["nominal"].get("deterministic", True)), None, 1.0)]
    if ev.get("stochastic", {}).get("enabled"):
        out.append(("stochastic", ev["stochastic"]["seeds"], False, None, 1.0))
    if ev.get("off_nominal", {}).get("enabled"):
        for r in ev["off_nominal"]["omega_ratios"]:
            out.append(("off_nominal", nom[:1], True,
                        {"params": {"l": omega_ratio_to_l(cfg, float(r))}}, float(r)))
    return out


def traj_tag(base: dict[str, Any], controller: str, setting: str) -> str:
    """Trajectory file stem: ``<run_id>_<which>_<controller>_<setting>`` (RL) or
    ``<config_hash>_<controller>_<setting>`` (baselines)."""
    if base.get("run_id"):
        return f"{base['run_id']}_{base['which']}_{controller}_{setting}"
    return f"{base['config_hash']}_{controller}_{setting}"


def evaluate_controller(policy: Any, cfg: EnvConfig, ev: dict[str, Any], controller: str,
                        algo: str | None, traj_dir: Path | None, base: dict[str, Any]
                        ) -> list[dict[str, Any]]:
    """All settings for one controller; returns metric rows (trajectories saved if traj_dir)."""
    env = CraneEnv(cfg, record=True)
    rows = []
    for setting, seeds, det, options, ratio in _settings(ev, cfg):
        for k, seed in enumerate(seeds):
            pol, det_flag, label = policy, det, setting
            if setting == "stochastic" and algo in ("td3", "ddpg"):
                sigma = float(ev["stochastic"].get("action_noise_sigma", 0.1))
                pol, det_flag = NoisyPolicy(policy, sigma, seed), True
                label = f"stochastic(noise={sigma})"
            if setting == "stochastic" and algo is None:
                continue  # baselines are deterministic
            traj = rollout(env, pol, seed, options, label=controller, deterministic=det_flag)
            rows.append(_row(traj, **base, controller=controller, setting=label,
                             deterministic=det_flag and setting != "stochastic", seed=seed))
            if traj_dir is not None and k == 0:
                tag = traj_tag(base, controller, setting)
                if setting == "off_nominal":
                    tag += f"_w{round(ratio * 100):03d}"
                traj.save(traj_dir / tag)
    return rows


def evaluate_run(run_dir: Path, ev: dict[str, Any], which: str, traj_dir: Path | None
                 ) -> tuple[list[dict[str, Any]], EnvConfig]:
    """Evaluate one trained run (``which`` = final | best) with its own env config."""
    from crane_rl.training.algos import load_model

    meta = load_json(run_dir / "meta.json")
    cfg = load_env_config(run_dir / "env_config.yaml")
    base = {"run_id": run_dir.name, "run_name": meta.get("run_name"),
            "algo": meta["algo"], "train_seed": meta.get("seed"), "which": which,
            "variant": variant_name(cfg), "reward_hash": reward_hash(cfg),
            "config_hash": config_hash(cfg), "env_steps": meta.get("env_steps"),
            "wall_clock_h": (meta.get("wall_clock_s") or math.nan) / 3600,
            "status": meta.get("status")}
    if meta.get("status") != "done":
        return [dict(base, controller=meta["algo"], setting="nominal", seed=-1)], cfg
    model = load_model(run_dir, which)
    rows = evaluate_controller(model, cfg, ev, meta["algo"], meta["algo"], traj_dir, base)
    return rows, cfg


def evaluate_baselines(cfg: EnvConfig, ev: dict[str, Any], names: list[str],
                       traj_dir: Path | None) -> list[dict[str, Any]]:
    """Baselines through the same env config and seeds."""
    from crane_rl.baselines.policies import make_baseline

    rows = []
    base = {"run_id": "", "run_name": "", "algo": "", "train_seed": None, "which": "",
            "variant": variant_name(cfg), "reward_hash": reward_hash(cfg),
            "config_hash": config_hash(cfg), "status": "done"}
    for n in names:
        rows += evaluate_controller(make_baseline(n, cfg), cfg, ev, n, None, traj_dir,
                                    dict(base, run_name=n))
    return rows


def add_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """``residual_ratio_zv`` = residual / residual(ZV) at the same config, setting and l."""
    zv = df[df["controller"] == "zv"]
    key = ["config_hash", "omega_ratio"]
    ref = zv.groupby(key)["residual_max_deg"].mean().rename("residual_zv_deg").reset_index()
    out = df.merge(ref, on=key, how="left")
    out["residual_ratio_zv"] = out["residual_max_deg"] / out["residual_zv_deg"]
    return out.drop(columns=["residual_zv_deg"])
