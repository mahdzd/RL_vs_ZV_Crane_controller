"""PD + feedforward voltage tracking controller (spec Section 6.3).

At control step k (time t_k), with the reference sampled at the physics rate::

    a_ff  = mean of a_ref over [t_k, t_k + dt_ctrl)
    v_mid = v_ref(t_k + dt_ctrl / 2)
    F_ff  = (m_eff + m_p,nom) a_ff + b v_ref(t_k) + F_c tanh(v_ref(t_k) / eps)
    V     = (R / k_F) F_ff + k_v v_mid + K_p (x_ref(t_k) - x) + K_d (v_ref(t_k) - xdot)
    u     = clip(V / V_max, -1, 1)

The feedforward uses **nominal** parameters (the controller does not know randomized values). It
uses only the trolley position and velocity, never the swing angle.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from crane_rl.baselines.profiles import Reference
from crane_rl.config import EnvConfig, compute_derived
from crane_rl.utils.io import project_root


@dataclass(frozen=True)
class TrackingGains:
    """PD gains: Kp [V/m], Kd [V s/m]."""

    Kp: float = 200.0
    Kd: float = 30.0


def load_tracking_gains(path: str | Path | None = None) -> TrackingGains:
    """Read gains from ``configs/baselines/shapers.yaml`` (or ``path``)."""
    path = Path(path) if path is not None else project_root() / "configs/baselines/shapers.yaml"
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    tr = data.get("tracking", {})
    return TrackingGains(Kp=float(tr.get("Kp", 200.0)), Kd=float(tr.get("Kd", 30.0)))


@dataclass(frozen=True)
class FeedforwardTable:
    """Per-control-step reference values: x_ref [m], v_ref [m/s], v_mid [m/s], V_ff [V]."""

    x_ref: np.ndarray
    v_ref: np.ndarray
    v_mid: np.ndarray
    V_ff: np.ndarray


def build_feedforward(cfg: EnvConfig, ref: Reference, n_steps: int) -> FeedforwardTable:
    """Precompute the feedforward voltage and reference samples for ``n_steps`` control steps.

    ``cfg`` supplies the nominal plant/motor parameters used by the feedforward.
    """
    d = compute_derived(cfg)
    p, m = cfg.plant, cfg.motor
    n_sub = d.n_sub
    N = len(ref.t) - 1
    k_idx = np.arange(n_steps) * n_sub
    pad = max(0, int(k_idx[-1]) + n_sub - N) if n_steps else 0
    a = np.concatenate((ref.a_ref[:N], np.zeros(pad)))
    a_ff = a[: n_steps * n_sub].reshape(n_steps, n_sub).mean(axis=1)
    t_k = k_idx * ref.dt
    x_ref = np.interp(t_k, ref.t, ref.x_ref)
    v_ref = np.interp(t_k, ref.t, ref.v_ref)
    v_mid = np.interp(t_k + 0.5 * n_sub * ref.dt, ref.t, ref.v_ref)
    F_ff = (d.m_eff + p.mp) * a_ff + p.b_visc * v_ref + p.f_coulomb * np.tanh(
        v_ref / p.coulomb_eps)
    V_ff = (m.R / d.kF) * F_ff + d.kv * v_mid
    return FeedforwardTable(x_ref, v_ref, v_mid, V_ff)


def tracking_action(k: int, x: float, x_dot: float, ff: FeedforwardTable, gains: TrackingGains,
                    V_max: float) -> float:
    """Normalized action at control step ``k`` for trolley position ``x`` [m], speed [m/s]."""
    kk = min(k, len(ff.V_ff) - 1)
    V = ff.V_ff[kk] + gains.Kp * (ff.x_ref[kk] - x) + gains.Kd * (ff.v_ref[kk] - x_dot)
    return float(min(max(V / V_max, -1.0), 1.0))
