"""Append-only results table ``results/results.csv`` (schema: spec Appendix C)."""

from __future__ import annotations

import csv
import datetime as _dt
import math
from pathlib import Path
from typing import Any

from crane_rl.utils.git import current_commit
from crane_rl.utils.io import project_root

RESULT_COLUMNS = (
    "run_id", "timestamp", "git_commit", "config_hash", "controller", "variant", "seed",
    "train_seed", "l_m", "mp_kg", "omega_ratio", "T_move_s", "success",
    "residual_max_deg", "residual_rms_deg", "residual_amp_lin_deg", "peak_swing_deg",
    "pos_err_m", "v_brake_mps", "E_noregen_J", "E_fullregen_J", "E_partial_J", "Q_cu_J",
    "W_fric_J", "E_ratio_zv", "peak_current_A", "peak_voltage_V", "peak_force_N",
    "sat_frac_i", "sat_frac_v", "settling_time_s", "zv_excitation", "zvness", "pulse_split_s",
    "episode_return", "notes",
)
REQUIRED = ("run_id", "config_hash", "controller", "variant", "seed")


def default_results_path() -> Path:
    """``<repo>/results/results.csv``."""
    return project_root() / "results" / "results.csv"


def _fmt(v: Any) -> Any:
    if v is None:
        return ""
    if isinstance(v, float):
        return "nan" if math.isnan(v) else repr(v)
    return v


def row_from_metrics(metrics: dict[str, Any], **fields: Any) -> dict[str, Any]:
    """Results row from ``episode_metrics`` plus explicit fields (unknown metric keys dropped)."""
    row = {k: metrics[k] for k in RESULT_COLUMNS if k in metrics}
    params = metrics.get("params", {})
    row.setdefault("l_m", params.get("l"))
    row.setdefault("mp_kg", params.get("mp"))
    row.update(fields)
    return row


def append_result(row: dict[str, Any], path: str | Path | None = None) -> None:
    """Validate ``row`` against the schema and append it (header written for a new file).

    Fills ``timestamp`` and ``git_commit`` if missing. ``config_hash`` must be supplied. Never
    rewrites existing rows.
    """
    path = Path(path) if path is not None else default_results_path()
    unknown = set(row) - set(RESULT_COLUMNS)
    if unknown:
        raise ValueError(f"unknown result columns: {sorted(unknown)}")
    missing = [k for k in REQUIRED if row.get(k) in (None, "")]
    if missing:
        raise ValueError(f"missing required result columns: {missing}")
    row = dict(row)
    row.setdefault("timestamp", _dt.datetime.now().isoformat(timespec="seconds"))
    row.setdefault("git_commit", current_commit())
    new = not path.exists() or path.stat().st_size == 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=RESULT_COLUMNS, lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerow({k: _fmt(row.get(k)) for k in RESULT_COLUMNS})


def append_results(rows: list[dict[str, Any]], path: str | Path | None = None) -> None:
    """Append several rows."""
    for r in rows:
        append_result(r, path)


def result_row_from_trajectory(traj: Any, *, run_id: str, config_hash: str, controller: str,
                               variant: str, seed: int, notes: str = "",
                               train_seed: int | None = None) -> dict[str, Any]:
    """Results row for a finished episode (``traj.metrics`` and ``traj.params`` from the env)."""
    return row_from_metrics(
        traj.metrics, run_id=run_id, config_hash=config_hash, controller=controller,
        variant=variant, seed=seed, train_seed=train_seed, l_m=traj.params.get("l"),
        mp_kg=traj.params.get("mp"), omega_ratio=traj.params.get("omega_ratio"), notes=notes)
