"""Observation construction (protocol P-10).

| Mode           | Entries                                                                   |
|----------------|---------------------------------------------------------------------------|
| ``full``       | x/s_x, xd/s_xd, th/s_th, thd/s_thd, (x_target - x)/D, tau_rem, [E/E_b], [u]|
| ``trolley_only``| x/s_x, xd/s_xd, (x_target - x)/D, tau_rem, [E/E_b], [u]                  |
| ``open_loop``  | tau_elapsed only                                                          |
| ``full_v8``    | e_x/D, xd/v_ref, sin th, cos th, thd/omega_n, i/i_max, tau_rem, E/E_b (D-036)|

``oracle`` appends omega_n / omega_n,nominal in any mode. The energy and previous-action entries
are never included in ``open_loop`` (they would leak plant feedback).
"""

from __future__ import annotations

import numpy as np

from crane_rl.config import EnvConfig, ObsParams

OBS_CLIP = 10.0


def _includes(op: ObsParams) -> tuple[bool, bool]:
    if op.mode == "open_loop":
        return False, False
    return op.include_energy, op.include_prev_action


def observation_names(cfg: EnvConfig) -> list[str]:
    """Names of the observation entries for ``cfg`` (same order as the vector)."""
    op = cfg.obs
    if op.mode == "open_loop":
        names = ["tau_elapsed"]
    elif op.mode == "full_v8":
        names = ["dist_to_target", "xdot", "sin_theta", "cos_theta", "thetadot_over_wn",
                 "current_frac", "tau_rem", "energy_frac"]
    else:
        names = ["x", "xdot", "theta", "thetadot"] if op.mode == "full" else ["x", "xdot"]
        names += ["dist_to_target", "tau_rem"]
        inc_e, inc_u = _includes(op)
        if inc_e:
            names.append("energy_frac")
        if inc_u:
            names.append("prev_action")
    if op.oracle:
        names.append("omega_ratio")
    return names


def build_observation(
    op: ObsParams,
    state: tuple[float, float, float, float],
    t: float,
    T_move: float,
    x_target: float,
    D: float,
    E_used: float,
    E_budget: float,
    u_prev: float,
    omega_ratio: float,
    current_frac: float = 0.0,
    omega_n: float = 1.0,
    v_ref: float = 1.0,
) -> np.ndarray:
    """Normalized float32 observation, clipped to +-10.

    Args:
        op: observation config.
        state: measured (possibly noisy) ``(x, xdot, theta, thetadot)`` [m, m/s, rad, rad/s].
        t: time since episode start [s].
        T_move: move horizon [s].
        x_target: target position [m].
        D: travel distance [m] (signed).
        E_used: energy used so far (no regeneration) [J].
        E_budget: energy budget [J] (inf disables the entry's information: ratio 0).
        u_prev: previously applied normalized action [-].
        omega_ratio: omega_n / omega_n,nominal [-] (oracle only).
        current_frac: motor current / i_max [-] (``full_v8`` only).
        omega_n: natural frequency used to scale thetadot [rad/s] (``full_v8`` only).
        v_ref: speed scale [m/s] (``full_v8`` only).
    """
    tau_rem = min(max((T_move - t) / T_move, 0.0), 1.0)
    if op.mode == "open_loop":
        vals = [1.0 - tau_rem]
    elif op.mode == "full_v8":
        x, xd, th, thd = state
        e_frac = E_used / E_budget if np.isfinite(E_budget) and E_budget > 0 else 0.0
        vals = [(x_target - x) / abs(D), xd / v_ref, float(np.sin(th)), float(np.cos(th)),
                thd / omega_n, current_frac, tau_rem, e_frac]
    else:
        x, xd, th, thd = state
        sc = op.scales
        vals = [x / sc.x, xd / sc.xdot]
        if op.mode == "full":
            vals += [th / sc.theta, thd / sc.thetadot]
        vals += [(x_target - x) / abs(D), tau_rem]
        inc_e, inc_u = _includes(op)
        if inc_e:
            vals.append(E_used / E_budget if np.isfinite(E_budget) and E_budget > 0 else 0.0)
        if inc_u:
            vals.append(u_prev)
    if op.oracle:
        vals.append(omega_ratio)
    obs = np.asarray(vals, dtype=np.float32)
    np.clip(obs, -OBS_CLIP, OBS_CLIP, out=obs)
    return obs
