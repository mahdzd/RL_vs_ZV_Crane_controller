"""Reward-optimum oracle (final-review plan 4.3, D-045): does each reward's optimum over open-loop
commands have its spectral zero at omega_n? No RL.

Command: normalized voltage on a piecewise-linear spline with ``--knots`` knots over the move,
sampled at the 170 control steps, clipped to [-1, 1]; run through the same env and reward code
(`rewards.py`), return = sum of env rewards (no shaping: potential terms do not move the optimum).
CMA-ES (``cma``; sigma0 0.05 for warm starts, 0.3 otherwise), restarts warm-started from ZV's applied voltage, the 1.2 E_ZV optimal-control
voltage, zero and a constant 0.3. Reports per reward: best return, D-034 metrics, notch metrics of
the full achieved acceleration and the lobe-spacing prediction.

Usage:
    python scripts/oracle_cmaes.py --rewards shared_v6 shared_v6_transit shared_v11 --workers 3
"""

from __future__ import annotations

import argparse
import math
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from crane_rl.analysis import mechanism as M  # noqa: E402
from crane_rl.analysis.metrics import episode_metrics  # noqa: E402
from crane_rl.analysis.tables import md_table  # noqa: E402
from crane_rl.analysis.tools import ReplayPolicy, rollout_obs  # noqa: E402
from crane_rl.baselines.policies import make_baseline  # noqa: E402
from crane_rl.config import compute_derived, load_env_config  # noqa: E402
from crane_rl.envs.crane_env import CraneEnv  # noqa: E402

NOM = "configs/env/crane_nominal.yaml"
N_STEPS = 170
_ENV: dict[str, CraneEnv] = {}


def spline(z: np.ndarray, n: int = N_STEPS) -> np.ndarray:
    """Knot values -> control sequence (linear interpolation, clipped to [-1, 1])."""
    tk = np.linspace(0.0, 1.0, len(z))
    return np.clip(np.interp(np.linspace(0.0, 1.0, n), tk, z), -1.0, 1.0)


def knots_of(u: np.ndarray, n_knots: int) -> np.ndarray:
    """Least-squares knot values approximating a control sequence."""
    tk = np.linspace(0.0, 1.0, n_knots)
    ts = np.linspace(0.0, 1.0, len(u))
    B = np.stack([np.interp(ts, tk, np.eye(n_knots)[j]) for j in range(n_knots)], axis=1)
    return np.linalg.lstsq(B, u, rcond=None)[0]


def episode_return(args: tuple[str, np.ndarray]) -> float:
    """Undiscounted env return of a knot vector under reward config ``rc`` (worker-cached env)."""
    rc, z = args
    if rc not in _ENV:
        warnings.filterwarnings("ignore")
        _ENV[rc] = CraneEnv(load_env_config(NOM, reward_config=f"configs/reward/{rc}.yaml"))
    env = _ENV[rc]
    env.reset(seed=0)
    total, done, k = 0.0, False, 0
    u = spline(np.asarray(z, float))
    while not done:
        _, r, done, _, _ = env.step(np.array([u[min(k, N_STEPS - 1)]], np.float32))
        total += float(r)
        k += 1
    return total


def main() -> int:  # noqa: PLR0915
    """Entry point."""
    import cma

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rewards", nargs="+", default=["shared_v6", "shared_v6_transit", "shared_v11"])
    ap.add_argument("--knots", type=int, default=30)
    ap.add_argument("--evals", type=int, default=6000, help="per restart")
    ap.add_argument("--popsize", type=int, default=32)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="results/final")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg0 = load_env_config(NOM, reward_config="configs/reward/shared_v6.yaml")
    d = compute_derived(cfg0)
    wn = d.omega_n_nominal
    tr_zv, _ = rollout_obs(CraneEnv(cfg0, record=True), make_baseline("zv", cfg0), 0, None, True)
    starts = {"ZV": knots_of(np.asarray(tr_zv.u, float), args.knots)}
    try:
        V = np.load("results/oc/front_solutions.npz")["b_1.2_V"]
        starts["OC"] = knots_of(np.asarray(V, float) / cfg0.motor.V_max, args.knots)
    except Exception:  # noqa: BLE001
        pass
    starts["zero"] = np.zeros(args.knots)
    starts["const0.3"] = np.full(args.knots, 0.3)
    rows, best_u = [], {}
    with ProcessPoolExecutor(args.workers) as pool:
        for rc in args.rewards:
            best = (-math.inf, None, "")
            for sname, x0 in starts.items():
                f0 = episode_return((rc, x0))  # the start itself is a candidate
                if f0 > best[0]:
                    best = (f0, x0, f"{sname} (start)")
                sig = 0.05 if sname in ("ZV", "OC") else 0.3  # warm starts: local search
                es = cma.CMAEvolutionStrategy(x0, sig, {"popsize": args.popsize, "bounds": [-1.0, 1.0],
                                                        "maxfevals": args.evals, "verbose": -9,
                                                        "seed": 1})
                while not es.stop():
                    X = es.ask()
                    f = list(pool.map(episode_return, [(rc, np.asarray(x)) for x in X]))
                    es.tell(X, [-v for v in f])
                xb = np.asarray(es.result.xbest)
                fb = -float(es.result.fbest)
                print(f"{rc} start {sname}: best return {fb:.4f} ({es.result.evaluations} evals)",
                      flush=True)
                if fb > best[0]:
                    best = (fb, xb, sname)
            fb, xb, sname = best
            cfg = load_env_config(NOM, reward_config=f"configs/reward/{rc}.yaml")
            u = spline(xb)
            tr, _ = rollout_obs(CraneEnv(cfg, record=True), ReplayPolicy(u), 0, None, True)
            m = episode_metrics(tr, cfg.sim.dt_ctrl)
            a, dt = M.full_acceleration(tr)
            nm = M.notch_metrics(a, dt, wn)
            ls = M.lobe_spacing(a, dt)
            best_u[rc] = u
            rows.append({"reward": rc, "best_start": sname, "best_return": fb,
                         "pos_err_m": m["pos_err_m"], "v_brake": m["v_brake_mps"],
                         "residual_deg": m["residual_deg"], "E_ratio_zv": m["E_ratio_zv"],
                         "success": m["success"], "notch_centre": nm["centre"],
                         "R_at_wn_deg": nm["R_at_wn_deg"], "band_width": nm["band_width"],
                         "zero_order": nm["zero_order"], "lobe_zero_ratio": ls["omega_pred"] / wn})
    df = pd.DataFrame(rows)
    df.to_csv(out / "oracle_cmaes.csv", index=False)
    np.savez(out / "oracle_cmaes_u.npz", **best_u)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    t = np.arange(N_STEPS) * cfg0.sim.dt_ctrl
    ax.step(t, np.asarray(tr_zv.u, float)[:N_STEPS], where="post", label="ZV (applied)", lw=1.2)
    for rc, u in best_u.items():
        ax.step(t, u, where="post", label=f"oracle {rc}", lw=1.0)
    ax.set_xlabel("t [s]")
    ax.set_ylabel("u = V / V_max")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "oracle_cmaes_u.png", dpi=150)
    plt.close(fig)
    text = ["# Reward-optimum oracle (CMA-ES over open-loop commands)", "",
            f"Generated by `scripts/oracle_cmaes.py`: {args.knots}-knot linear spline, CMA-ES "
            f"popsize {args.popsize}, sigma0 0.05 (ZV/OC starts) or 0.3, {args.evals} evaluations per restart, restarts "
            f"from {', '.join(starts)}; same env and reward code as training, no shaping terms. "
            "If the oracle's optimum has its zero at omega_n but RL's agents do not, the optimizer "
            "is to blame; if not, the reward. Acceptance: on v6 the oracle must reach D-034 "
            "success.", "", md_table(df, "{:.4f}"), "", "Figure `oracle_cmaes_u.png`."]
    (out / "oracle_cmaes.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
