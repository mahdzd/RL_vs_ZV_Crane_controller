"""Phase 1 episode metrics and success definitions (SI units; degrees only in ``*_deg`` keys).

Three success flags are reported side by side:

* ``success_loose``: the env's original definition, |e_x| <= tol_pos, |v_b| <= tol_vel and
  residual <= tol_residual (kept for continuity with earlier results);
* ``success`` (primary from Phase 1 on): ``success_loose`` and E_noregen <= E_budget
  (= 1.2 E_ZV at the episode's cable length);
* ``zv_comparable``: ``success`` and residual <= 2 x the ZV residual at nominal conditions.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from crane_rl.evaluation.trajectory import Trajectory

ZV_RESIDUAL_NOMINAL_DEG = 0.0712  # ZV baseline, nominal env (results/algo_comparison_v6.md)


def primary_success(success_loose: bool, E_J: float, E_budget_J: float) -> bool:
    """D-034 primary success: the env's loose success and E_noregen <= E_budget [J]."""
    return bool(success_loose) and math.isfinite(E_budget_J) and E_J <= E_budget_J + 1e-9


def control_effort(u: np.ndarray, dt: float) -> tuple[float, float]:
    """``J_u = int u^2 dt`` [s] and ``J_du = int (du/dt)^2 dt`` [1/s] of a ZOH action sequence.

    ``u``: normalized applied actions, one per control step; ``dt``: control period [s]. The
    first difference is taken from u = 0 at rest (the env starts with u_prev = 0).
    """
    u = np.asarray(u, dtype=float)
    if u.size == 0:
        return 0.0, 0.0
    J_u = float(np.sum(u * u) * dt)
    du = np.diff(np.concatenate(([0.0], u)))
    J_du = float(np.sum((du / dt) ** 2) * dt)
    return J_u, J_du


def episode_metrics(traj: Trajectory, dt_ctrl: float,
                    zv_residual_deg: float = ZV_RESIDUAL_NOMINAL_DEG) -> dict[str, Any]:
    """Phase 1 metrics of one finished episode.

    Args:
        traj: trajectory with ``traj.metrics`` filled by the env.
        dt_ctrl: control period [s] (for ``J_u``, ``J_du``).
        zv_residual_deg: ZV residual [deg] used by ``zv_comparable`` (2x this value).

    Returns:
        Dict with position error [m], brake speed [m/s], residual and hold max |theta| [deg],
        energy [J], E/E_ZV and E/E_budget [-], J_u [s], J_du [1/s], failure and the three
        success flags.
    """
    m, p = traj.metrics, traj.params
    E = float(m.get("E_noregen_J", math.nan))
    E_budget = float(p.get("E_budget", math.nan))
    hold = traj.hold_mask
    hold_max = float(np.degrees(np.max(np.abs(traj.theta[hold])))) if np.any(hold) else math.nan
    loose = bool(m.get("success", False))
    success = primary_success(loose, E, E_budget)
    res = float(m.get("residual_max_deg", math.nan))
    J_u, J_du = control_effort(traj.u, dt_ctrl)
    return {
        "pos_err_m": float(m.get("pos_err_m", math.nan)),
        "v_brake_mps": float(m.get("v_brake_mps", math.nan)),
        "residual_deg": res,
        "hold_max_abs_theta_deg": hold_max,
        "E_J": E,
        "E_ratio_zv": float(m.get("E_ratio_zv", math.nan)),
        "E_ratio_budget": E / E_budget if math.isfinite(E_budget) and E_budget > 0 else math.nan,
        "J_u_s": J_u,
        "J_du_per_s": J_du,
        "zvness": float(m.get("zvness", math.nan)),
        "failure": m.get("failure"),
        "success_loose": loose,
        "success": success,
        "zv_comparable": bool(success and res <= 2.0 * zv_residual_deg),
    }
