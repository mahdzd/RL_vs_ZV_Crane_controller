"""Episode metrics (spec Section 7.1). Keys match ``episode_metrics`` and the results CSV.

:func:`compute_metrics` needs only a :class:`Trajectory`; the scalars it needs (tolerances,
true omega_n, energies at the end of the move, brake-time values, ...) are stored by the env in
``traj.params`` so that saved trajectories can be re-evaluated.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from crane_rl.dynamics.plant import linear_residual_amplitude
from crane_rl.evaluation import spectral
from crane_rl.evaluation.trajectory import Trajectory

METRIC_KEYS = (
    "residual_max_deg", "residual_rms_deg", "residual_amp_lin_deg", "peak_swing_deg",
    "pos_err_m", "v_brake_mps", "success",
    "E_noregen_J", "E_fullregen_J", "E_partial_J", "Q_cu_J", "W_fric_J", "E_ratio_zv",
    "peak_current_A", "peak_voltage_V", "peak_force_N", "sat_frac_i", "sat_frac_v",
    "settling_time_s", "T_move_s", "zv_excitation", "zvness", "pulse_split_s",
)

NAN = float("nan")


def residual_max_deg(theta: np.ndarray) -> float:
    """Max |theta| [deg] of an angle array [rad] (NaN if empty)."""
    return float(np.degrees(np.max(np.abs(theta)))) if len(theta) else NAN


def residual_rms_deg(theta: np.ndarray) -> float:
    """RMS of theta [deg] of an angle array [rad] (NaN if empty)."""
    return float(np.degrees(np.sqrt(np.mean(np.square(theta))))) if len(theta) else NAN


def settling_time(t: np.ndarray, x: np.ndarray, theta: np.ndarray, x_target: float,
                  tol_pos: float, theta_tol: float) -> float:
    """First time [s] after which |x - x_target| < tol_pos and |theta| < theta_tol [rad] hold for
    the rest of the record; NaN if the final sample violates them."""
    ok = (np.abs(x - x_target) < tol_pos) & (np.abs(theta) < theta_tol)
    if len(ok) == 0 or not ok[-1]:
        return NAN
    bad = np.where(~ok)[0]
    return float(t[0] if len(bad) == 0 else t[bad[-1] + 1])


def is_success(failure: str | None, pos_err: float, v_brake: float, residual_max_rad: float,
               tol_pos: float, tol_vel: float, theta_tol: float) -> bool:
    """Protocol P-9: no failure and all three end conditions within tolerance."""
    if failure is not None:
        return False
    return bool(abs(pos_err) <= tol_pos and abs(v_brake) <= tol_vel
                and residual_max_rad <= theta_tol)


def compute_metrics(traj: Trajectory) -> dict[str, Any]:
    """All Section 7.1 metrics for ``traj`` (requires the env-provided ``traj.params``)."""
    p = traj.params
    move, hold = traj.move_mask, traj.hold_mask
    theta_tol = math.radians(p["tol_residual_deg"])
    failure = p.get("failure")
    th_hold = traj.theta[hold]
    has_hold = bool(np.any(hold))

    res_max = residual_max_deg(th_hold) if has_hold else NAN
    if has_hold:
        k0 = int(np.argmax(hold))
        amp_lin = math.degrees(linear_residual_amplitude(
            float(traj.theta[k0]), float(traj.thetadot[k0]), p["omega_n"], p["zeta"]))
    else:
        amp_lin = NAN
    pos_err = p.get("pos_err", NAN)
    v_brake = p.get("v_brake", NAN)
    success = is_success(failure, pos_err, v_brake,
                         math.radians(res_max) if has_hold else math.inf,
                         p["tol_pos"], p["tol_vel"], theta_tol)

    E = float(traj.E_noregen[-1]) if len(traj.E_noregen) else 0.0
    E_zv = p.get("E_zv", NAN)
    a_move = traj.xddot[move]
    dt = p["dt_phys"]
    X_ref = p.get("X_unshaped", NAN)
    if a_move.size and X_ref and math.isfinite(X_ref) and X_ref > 0:
        zv_exc = spectral.excitation(a_move, dt, p["omega_n"], p["zeta"]) / X_ref
    else:
        zv_exc = NAN
    n_ctrl = len(traj.sat_i)
    i_abs = np.abs(traj.i[move]) if np.any(move) else np.zeros(1)
    return {
        "residual_max_deg": res_max,
        "residual_rms_deg": residual_rms_deg(th_hold) if has_hold else NAN,
        "residual_amp_lin_deg": amp_lin,
        "peak_swing_deg": residual_max_deg(traj.theta[move]),
        "pos_err_m": pos_err,
        "v_brake_mps": v_brake,
        "success": success,
        "E_noregen_J": E,
        "E_fullregen_J": p.get("E_fullregen_J", NAN),
        "E_partial_J": p.get("E_partial_J", NAN),
        "Q_cu_J": p.get("Q_cu_J", NAN),
        "W_fric_J": p.get("W_fric_J", NAN),
        "E_ratio_zv": E / E_zv if E_zv and math.isfinite(E_zv) else NAN,
        "peak_current_A": float(np.max(i_abs)),
        "peak_voltage_V": float(np.max(np.abs(traj.V[move]))) if np.any(move) else 0.0,
        "peak_force_N": float(p.get("kF", NAN) * np.max(i_abs)),
        "sat_frac_i": float(np.mean(traj.sat_i)) if n_ctrl else 0.0,
        "sat_frac_v": float(np.mean(traj.sat_v)) if n_ctrl else 0.0,
        "settling_time_s": settling_time(traj.t, traj.x, traj.theta, p["x_target"],
                                         p["tol_pos"], theta_tol),
        "T_move_s": p["T_move"],
        "zv_excitation": zv_exc,
        "zvness": 1.0 - zv_exc if math.isfinite(zv_exc) else NAN,
        "pulse_split_s": spectral.pulse_split(a_move, dt, p["T_move"]) if a_move.size else NAN,
    }
