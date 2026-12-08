"""D-053 Step 0.3: unshaped base command for arm R1 (residual RL on an open-loop command).

Candidates: the trapezoid base move time-stretched to a duration T_b (8.5 s down to 6.0 s,
unshaped), tracked by the baseline PD + feedforward controller; the applied normalized voltage
u_base[0..169] is recorded and replayed open loop. The first candidate whose replay lands
(|e_x| <= 0.02 m, |v_b| <= 0.05 m/s), uses E <= 1.2 E_ZV and leaves >= 2 deg residual (relaxed to
>= 1 deg if none) is saved to configs/base_commands/unshaped_8p5.npy. The ZV-shaped version of the
same base (same tracker; base compressed to fit the horizon as in D-014) is saved next to it as
R1's comparison target (voltage and achieved acceleration).

Usage:
    python scripts/make_base_command.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

from crane_rl.analysis import mechanism as M
from crane_rl.analysis.metrics import episode_metrics
from crane_rl.analysis.tools import ReplayPolicy, rollout_obs
from crane_rl.baselines.policies import ShaperPolicy
from crane_rl.baselines.profiles import Reference, base_acceleration, integrate_acceleration
from crane_rl.baselines.shapers import delays_in_samples, make_shaper
from crane_rl.baselines.tracking import build_feedforward
from crane_rl.config import compute_derived, load_env_config
from crane_rl.envs.crane_env import CraneEnv

NOM = "configs/env/crane_nominal.yaml"
RC = "configs/reward/shared_v10_1.yaml"
OUT = Path("configs/base_commands")


class StretchedPolicy(ShaperPolicy):
    """Shaper tracker whose base trapezoid lasts ``T_b`` [s] (stretched or compressed)."""

    def __init__(self, cfg, shaper_name: str, T_b: float) -> None:  # noqa: ANN001
        super().__init__(cfg, shaper_name)
        self.T_b = T_b

    def reset(self, env) -> None:  # noqa: ANN001
        """Build the reference with the requested base duration."""
        super().reset(env)
        cfg, dt = self.cfg, self.cfg.sim.dt_phys
        d = compute_derived(cfg)
        N = int(round(self.env.T_move / dt))
        scale = d.T_base / self.T_b
        a_base = base_acceleration(d.D, cfg.task.base_profile, dt, scale)
        delays = delays_in_samples(self.shaper, dt)
        a = np.zeros(N + 1)
        for A, k in zip(self.shaper.amplitudes, delays, strict=True):
            n = min(len(a_base), N - k)
            a[k:k + n] += A * a_base[:n]
        v, x = integrate_acceleration(a[:N], dt, cfg.task.x0)
        self.reference = Reference(np.arange(N + 1) * dt, a, v, x, scale, self.shaper)
        self.ff = build_feedforward(cfg, self.reference, int(round(self.env.T_move / cfg.sim.dt_ctrl)))


def episode(cfg, pol):  # noqa: ANN001, ANN201
    """Deterministic episode -> (trajectory, metrics)."""
    tr, _ = rollout_obs(CraneEnv(cfg, record=True), pol, 0, None, True)
    return tr, episode_metrics(tr, cfg.sim.dt_ctrl)


def main() -> int:
    """Entry point."""
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_env_config(NOM, reward_config=RC)
    d = compute_derived(cfg)
    rows, chosen = [], None
    for min_res in (2.0, 1.0):
        for T_b in np.round(np.arange(8.5, 5.99, -0.25), 2):
            tr, m = episode(cfg, StretchedPolicy(cfg, "unshaped", float(T_b)))
            u = np.asarray(tr.u, float)[:170]
            trr, mr = episode(cfg, ReplayPolicy(u))
            ok = (abs(mr["pos_err_m"]) <= 0.02 and abs(mr["v_brake_mps"]) <= 0.05
                  and mr["E_ratio_zv"] <= 1.2 and mr["residual_deg"] >= min_res)
            rows.append({"T_b": float(T_b), "min_res": min_res, "pos_err_m": mr["pos_err_m"],
                         "v_b": mr["v_brake_mps"], "residual_deg": mr["residual_deg"],
                         "E_ratio_zv": mr["E_ratio_zv"], "ok": bool(ok)})
            if ok:
                chosen = (float(T_b), min_res, u, trr, mr)
                break
        if chosen:
            break
    if chosen is None:
        print(json.dumps(rows, indent=1))
        raise SystemExit("no candidate qualifies")
    T_b, min_res, u, trr, mr = chosen
    np.save(OUT / "unshaped_8p5.npy", u)
    T_zv = min(T_b, float(d.T_move - np.pi / d.omega_n_nominal) - 0.005)
    trz, mz = episode(cfg, StretchedPolicy(cfg, "zv", T_zv))
    uz = np.asarray(trz.u, float)[:170]
    np.save(OUT / "zv_shaped_8p5.npy", uz)
    a_u, dt = M.full_acceleration(trr)
    a_z, _ = M.full_acceleration(trz)
    np.savez(OUT / "base_accelerations.npz", unshaped=a_u, zv=a_z, dt=dt)
    wn = d.omega_n_nominal
    info = {"T_b_s": T_b, "residual_threshold_deg": min_res,
            "unshaped": {k: mr[k] for k in ("pos_err_m", "v_brake_mps", "residual_deg",
                                            "E_ratio_zv")}
            | {"notch": M.notch_metrics(a_u, dt, wn)},
            "zv_shaped": {"T_b_s": T_zv} | {k: mz[k] for k in ("pos_err_m", "v_brake_mps",
                                                              "residual_deg", "E_ratio_zv")}
            | {"notch": M.notch_metrics(a_z, dt, wn)},
            "candidates": rows}
    (OUT / "unshaped_8p5.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in info.items() if k != "candidates"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
