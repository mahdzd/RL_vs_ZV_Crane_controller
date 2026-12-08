"""ZV energy reference tables E_ZV(l) (spec Section 7.4).

``E_ZV(l)`` is the no-regeneration energy of the ZV baseline **designed at the true l** (oracle
shaper) run through the env at the nominal ``T_move``; it is the energy-budget reference ("what ZV
costs when it knows the frequency").

Tables are keyed by :func:`reference_hash`, a hash of only the physics/task parts of the config
(plant, motor, sim, task) and the tracking gains, so that configs differing only in observation,
reward or randomization settings share one table.
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from crane_rl.config import EnvConfig, config_from_dict
from crane_rl.utils.io import load_json, project_root, runs_root, save_json

_TABLE_CACHE: dict[str, pd.DataFrame | None] = {}
_NOMINAL_CACHE: dict[str, float] = {}
_WARNED: set[str] = set()


def reference_hash(cfg: EnvConfig, gains=None) -> str:
    """10-hex-char hash of plant, motor, sim, task and tracking gains."""
    from crane_rl.baselines.tracking import load_tracking_gains

    g = gains if gains is not None else load_tracking_gains()
    d = cfg.to_dict()
    payload = {k: d[k] for k in ("plant", "motor", "sim", "task")}
    payload["gains"] = {"Kp": g.Kp, "Kd": g.Kd}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:10]


def table_path(cfg: EnvConfig, root: Path | None = None) -> Path:
    """``configs/references/zv_reference_<reference_hash>.csv``."""
    root = root if root is not None else project_root()
    return root / "configs" / "references" / f"zv_reference_{reference_hash(cfg)}.csv"


def _reference_env_config(cfg: EnvConfig) -> EnvConfig:
    return config_from_dict(cfg.to_dict(), [
        "reward.energy_budget.mode=none",
        "reward.weights.step_energy=0.0",
        "reward.weights.energy_linear=0.0",
        "randomization.enabled=false",
    ])


def run_zv_oracle(cfg: EnvConfig, l: float) -> dict[str, float]:  # noqa: E741
    """Run the ZV baseline designed at cable length ``l`` [m] through the env at length ``l``."""
    from crane_rl.baselines.policies import ShaperPolicy, oracle_omega
    from crane_rl.envs.crane_env import CraneEnv
    from crane_rl.evaluation.rollout import rollout

    rcfg = _reference_env_config(cfg)
    env = CraneEnv(rcfg)
    pol = ShaperPolicy(rcfg, "zv", design_omega=oracle_omega(l, rcfg.plant.g))
    traj = rollout(env, pol, seed=0, options={"params": {"l": float(l)}}, label="zv_oracle")
    m = traj.metrics
    return {"l": float(l), "E_ZV_noregen": m["E_noregen_J"], "E_ZV_fullregen": m["E_fullregen_J"],
            "residual_ZV_deg": m["residual_max_deg"], "T_move": m["T_move_s"]}


def default_l_grid(cfg: EnvConfig, n: int = 25) -> np.ndarray:
    """25 points from 0.6 l_low to 1.4 l_high of the randomization range (nominal l if fixed)."""
    spec = cfg.randomization.l
    lo, hi = (spec.low, spec.high) if spec is not None else (cfg.plant.l, cfg.plant.l)
    return np.linspace(0.6 * lo, 1.4 * hi, n)


def build_zv_reference(cfg: EnvConfig, l_grid: np.ndarray | None = None) -> pd.DataFrame:
    """Table with columns ``l, E_ZV_noregen, E_ZV_fullregen, residual_ZV_deg, T_move``."""
    grid = default_l_grid(cfg) if l_grid is None else np.asarray(l_grid, dtype=float)
    return pd.DataFrame([run_zv_oracle(cfg, float(l)) for l in grid])  # noqa: E741


def save_reference_table(cfg: EnvConfig, df: pd.DataFrame, root: Path | None = None) -> Path:
    """Write the table to :func:`table_path` and refresh the in-process cache."""
    path = table_path(cfg, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")
    _TABLE_CACHE.pop(str(path), None)
    return path


def load_reference_table(cfg: EnvConfig) -> pd.DataFrame | None:
    """The table for ``cfg`` if it exists (cached), else ``None``."""
    path = table_path(cfg)
    key = str(path)
    if key not in _TABLE_CACHE:
        _TABLE_CACHE[key] = pd.read_csv(path).sort_values("l") if path.exists() else None
    return _TABLE_CACHE[key]


def _nominal_zv_energy(cfg: EnvConfig) -> float:
    h = reference_hash(cfg)
    if h in _NOMINAL_CACHE:
        return _NOMINAL_CACHE[h]
    path = runs_root() / "references" / f"zv_nominal_{h}.json"
    if path.exists():
        E = float(load_json(path)["E_ZV_noregen"])
    else:
        if h not in _WARNED:
            warnings.warn(
                f"ZV reference table missing for this config ({table_path(cfg).name}); computing "
                f"E_ZV at the nominal cable length and caching it to {path}. Run "
                "scripts/build_references.py for a table over cable lengths.", stacklevel=3)
            _WARNED.add(h)
        row = run_zv_oracle(cfg, cfg.plant.l)
        save_json(row, path)
        E = float(row["E_ZV_noregen"])
    _NOMINAL_CACHE[h] = E
    return E


def zv_energy(cfg: EnvConfig, l: float | None = None) -> float:  # noqa: E741
    """E_ZV (no regeneration) [J] at cable length ``l`` [m] (default nominal).

    Linear interpolation in the reference table if it exists; otherwise the nominal-l value
    (computed once, cached under ``runs/references/``), with a warning if ``l`` differs from it.
    """
    l = cfg.plant.l if l is None else float(l)  # noqa: E741
    df = load_reference_table(cfg)
    if df is not None:
        ls = df["l"].to_numpy()
        if (l < ls[0] or l > ls[-1]) and f"range{l}" not in _WARNED:
            warnings.warn(f"l = {l:.3f} m outside the reference table range; clamping",
                          stacklevel=2)
            _WARNED.add(f"range{l}")
        return float(np.interp(l, ls, df["E_ZV_noregen"].to_numpy()))
    E = _nominal_zv_energy(cfg)
    if not math.isclose(l, cfg.plant.l) and "nominal_only" not in _WARNED:
        warnings.warn("no reference table: using E_ZV at the nominal cable length for all l",
                      stacklevel=2)
        _WARNED.add("nominal_only")
    return E


def clear_caches() -> None:
    """Forget cached tables/energies (tests)."""
    _TABLE_CACHE.clear()
    _NOMINAL_CACHE.clear()
