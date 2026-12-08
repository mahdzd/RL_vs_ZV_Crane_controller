"""Phase 2: model-based references. Outputs go to results/oc/.

Usage:
    python scripts/phase2.py repr                      # 2.1 representability of ZV vs control period
    python scripts/phase2.py front --delta 0.05        # 2.2 optimal-control front (+ env validation)
    python scripts/phase2.py lqr --delta 0.05          # 2.3 OC+LQR and its sensitivity sweep
    python scripts/phase2.py figure                    # main figure: residual vs E/E_ZV
"""  # noqa: E501

from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from crane_rl.analysis.metrics import episode_metrics  # noqa: E402
from crane_rl.analysis.tables import md_table  # noqa: E402
from crane_rl.analysis.tools import ReplayPolicy, rollout_obs  # noqa: E402
from crane_rl.baselines.policies import make_baseline  # noqa: E402
from crane_rl.config import EnvConfig, load_env_config  # noqa: E402
from crane_rl.envs.crane_env import CraneEnv  # noqa: E402

NOMINAL = "configs/env/crane_nominal.yaml"
REWARD = "configs/reward/shared_v6.yaml"
OUT = Path("results/oc")
T_MOVE = 8.5
A_MAX_DEG = [0.5, 0.2, 0.1, 0.05, 0.02, 0.01]
E_FRACS = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3]
ALGO_COLOR = {"ppo": "#E07B00", "sac": "#7B3FA0", "td3": "#C62828", "ddpg": "#8D5524"}


def env_cfg(delta: float = 0.05) -> EnvConfig:
    """Nominal env at control period ``delta`` [s] with the move time fixed at 8.5 s."""
    ov = [f"sim.dt_ctrl={delta}", "task.duration_match=fixed", f"task.T_fixed={T_MOVE}"]
    return load_env_config(NOMINAL, ov, reward_config=REWARD)


def run(cfg: EnvConfig, policy, options=None):
    env = CraneEnv(cfg, record=True)
    tr, _ = rollout_obs(env, policy, 0, options, True)
    return tr, episode_metrics(tr, cfg.sim.dt_ctrl)


def zv_episode(cfg: EnvConfig):
    return run(cfg, make_baseline("zv", cfg))


# ------------------------------------------------------------------------- 2.1 repr
def cmd_repr() -> None:
    base = env_cfg(0.05)
    zv, mzv = zv_episode(base)
    mv = zv.move_mask
    V, dt = zv.V[mv], base.sim.dt_phys
    rows = [{"delta_ms": 0, "note": "ZV baseline (PD tracker, 50 ms)", "residual_deg":
             mzv["residual_deg"], "pos_err_m": mzv["pos_err_m"], "E_ratio_zv": mzv["E_ratio_zv"]}]
    for delta in (0.01, 0.02, 0.025, 0.05, 0.1, 0.25):
        n = int(round(delta / dt))
        N = int(round(T_MOVE / delta))
        Vz = np.array([V[k * n:(k + 1) * n].mean() for k in range(N)])
        cfg = env_cfg(delta)
        _, m = run(cfg, ReplayPolicy(Vz / cfg.motor.V_max))
        rows.append({"delta_ms": int(round(delta * 1000)), "note": "ZV applied voltage, ZOH replay",
                     "residual_deg": m["residual_deg"], "pos_err_m": m["pos_err_m"],
                     "E_ratio_zv": m["E_ratio_zv"]})
    df = pd.DataFrame(rows)
    ok = df[(df["delta_ms"] > 0) & (df["delta_ms"] <= 50) & (df["residual_deg"] <= 0.1)
            & (df["pos_err_m"].abs() <= 0.02)]
    chosen = int(ok["delta_ms"].max()) if len(ok) else None
    df.to_csv(OUT / "representability.csv", index=False)
    lines = ["# Phase 2.1 representability of the ZV command", "",
             "ZV's applied terminal voltage (5 ms samples of the baseline episode) averaged over "
             "windows of Delta and replayed open loop as ZOH in the env at control period Delta "
             "(move time fixed at 8.5 s).", "", md_table(df, "{:.4f}"), "",
             f"Largest Delta in {{10, 20, 25, 50}} ms with residual <= 0.1 deg and |pos err| <= "
             f"0.02 m: **{chosen} ms**."]
    (OUT / "representability.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


# ------------------------------------------------------------------------- 2.2 front
def cmd_front(delta: float) -> None:
    from crane_rl.oc.model import build_model
    from crane_rl.oc.solver import solve_oc

    cfg = env_cfg(delta)
    model = build_model(cfg, delta)
    zv, mzv = zv_episode(cfg)
    E_zv = float(zv.params["E_zv"])
    n = model.n_sub
    N = int(round(T_MOVE / delta))
    st = np.column_stack([zv.x, zv.xdot, zv.theta, zv.thetadot])
    guess = (st[[min(k * n, len(st) - 1) for k in range(N + 1)]],
             np.array([zv.V[k * n:(k + 1) * n].mean() for k in range(N)]))
    rows, sols = [], {}
    jobs = [("a", a, None) for a in A_MAX_DEG] + [("b", None, f) for f in E_FRACS]
    for fam, a_deg, frac in jobs:
        kw = ({"A_max": math.radians(a_deg)} if fam == "a" else {"E_max": frac * E_zv})
        sol = solve_oc(cfg, model, T_MOVE, guess=guess, **kw)
        _, m = run(cfg, ReplayPolicy(sol.V / cfg.motor.V_max))
        key = f"{fam}_{a_deg if fam == 'a' else frac}"
        sols[key] = sol
        rows.append({"family": fam, "A_max_deg": a_deg, "E_max_frac": frac,
                     "status": sol.status, "solver_E_ratio": sol.E_solver / E_zv,
                     "solver_A_deg": math.degrees(sol.A_solver),
                     "env_residual_deg": m["residual_deg"], "env_pos_err_m": m["pos_err_m"],
                     "env_v_brake_mps": m["v_brake_mps"], "env_E_ratio_zv": m["E_ratio_zv"],
                     "env_success": m["success"], "env_zv_comparable": m["zv_comparable"]})
        print(key, sol.status, f"E/E_zv solver {sol.E_solver / E_zv:.3f} env "
              f"{m['E_ratio_zv']:.3f}, A {math.degrees(sol.A_solver):.4f} env res "
              f"{m['residual_deg']:.4f}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "front.csv", index=False)
    np.savez(OUT / "front_solutions.npz",
             **{f"{k}_X": s.X for k, s in sols.items()}, **{f"{k}_V": s.V for k, s in sols.items()})
    lines = ["# Phase 2.2 optimal-control front", "",
             f"Direct multiple shooting, N = {N} intervals of {delta * 1000:.0f} ms (ZOH voltage), "
             "RK4 substeps of 5 ms, the env's own nonlinear model (tanh Coulomb friction is the "
             "env's model, not an extra smoothing), |V| <= 24 V, |i| <= 12 A, exact no-regen "
             "energy via slacks. Every solution is replayed in the env; **env columns are the "
             "reported numbers**.", "", f"E_ZV = {E_zv:.3f} J (env, nominal).", "",
             md_table(df, "{:.4f}")]
    (OUT / "front.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT / 'front.md'}")


# ------------------------------------------------------------------------- 2.3 lqr
def cmd_lqr(delta: float) -> None:
    from crane_rl.oc.model import build_model
    from crane_rl.oc.solver import TvLqrPolicy, tvlqr_gains

    cfg = env_cfg(delta)
    model = build_model(cfg, delta)
    data = np.load(OUT / "front_solutions.npz")
    X, V = data["b_1.2_X"], data["b_1.2_V"]
    Q = np.diag([1 / 0.02**2, 1 / 0.05**2, 1 / math.radians(0.5) ** 2,
                 1 / math.radians(1.0) ** 2])
    K = tvlqr_gains(model, X, V, Q, 1.0 / 2.0**2, 10 * Q)
    np.save(OUT / "oc_lqr_gains.npy", K)
    l0, mp0, fc0 = cfg.plant.l, cfg.plant.mp, cfg.plant.f_coulomb
    sweeps = [("L", r, {"l": l0 * r}) for r in np.round(np.arange(0.7, 1.31, 0.1), 2)]
    sweeps += [("mp", r, {"mp": mp0 * r}) for r in (0.8, 0.9, 1.0, 1.1, 1.2)]
    sweeps += [("f_coulomb", r, {"f_coulomb": fc0 * r}) for r in (0.8, 0.9, 1.0, 1.1, 1.2)]
    rows = []
    for name, factory in (("OC+LQR", lambda: TvLqrPolicy(cfg, X, V, K)),
                          ("OC (1.2 E_ZV) open loop", lambda: ReplayPolicy(V / cfg.motor.V_max))):
        for param, r, ov in sweeps:
            _, m = run(cfg, factory(), {"params": ov})
            rows.append({"controller": name, "kind": "oc", "param": param, "ratio": float(r),
                         **{k: m[k] for k in ("residual_deg", "success", "success_loose",
                                              "pos_err_m", "E_ratio_zv", "failure")}})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sensitivity_oclqr.csv", index=False)
    nom = df[(df["param"] == "L") & (df["ratio"] == 1.0)]
    lines = ["# Phase 2.3 OC+LQR", "",
             "TV-LQR on the discrete linearization of the interval map along the 1.2 E_ZV "
             "optimal-control solution (family b). Q = diag(1/0.02^2, 1/0.05^2, 1/0.5deg^2, "
             "1/1deg^2), R = 1/(2 V)^2, Qf = 10 Q; full true state; saturated at +-24 V.", "",
             "## Nominal", "", md_table(nom, "{:.4f}"), "",
             "## Sensitivity", "", md_table(df, "{:.4f}")]
    (OUT / "oc_lqr.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:8]))
    _sens_figure(df)


def _sens_figure(oc: pd.DataFrame) -> None:
    p1 = Path("results/phase1/sensitivity_v6.csv")
    df = pd.concat([pd.read_csv(p1), oc]) if p1.exists() else oc
    e = df[df["param"] == "L"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, g in e.groupby("controller", sort=False):
        rep = name.endswith("replay") or "open loop" in name
        style = {"ZV": ("#1F5FBF", "-", "s"), "ZVD": ("#2E7D32", "-", "s"),
                 "OC+LQR": ("k", "-", "D")}.get(name, (None, ":" if rep else "--",
                                                        "x" if rep else "o"))
        ax.plot(g["ratio"], g["residual_deg"].clip(lower=5e-3), style[1], marker=style[2],
                color=style[0],
                label=name, ms=4, alpha=0.6 if rep else 1.0)
    ax.set_yscale("log")
    ax.axhline(0.5, color="k", lw=0.7, ls="--")
    ax.set_xlabel("L / L_nom")
    ax.set_ylabel("residual [deg]")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6, ncol=2)
    ax.set_ylim(4e-3, 5)
    ax.set_title("Residual vs cable length: RL, replays, ZV/ZVD, OC+LQR "
                 "(< 0.005 deg drawn at 0.005)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "sensitivity_L_with_oclqr.png", dpi=140)
    fig.savefig(OUT / "sensitivity_L_with_oclqr.pdf")
    plt.close(fig)


# ------------------------------------------------------------------------- figure
def cmd_figure() -> None:
    front = pd.read_csv(OUT / "front.csv")
    ok = front[front["status"] == "solved"].sort_values("env_E_ratio_zv")
    fig, ax = plt.subplots(figsize=(8, 5))
    floor = 5e-3
    ax.plot(ok["env_E_ratio_zv"], ok["env_residual_deg"].clip(lower=floor), "k-", marker="D",
            ms=4, label=f"optimal-control front (env-validated; < {floor} deg drawn at {floor})")
    resc = Path("results/phase1/rescore_v6_episodes.csv")
    if resc.exists():
        r = pd.read_csv(resc)
        det = r[r["mode"] == "deterministic"]
        for _, row in det.iterrows():
            a = row["algo"]
            if a in ("zv", "zvd", "unshaped"):
                ax.plot(row["E_ratio_zv"], row["residual_deg"], "s", ms=8,
                        color={"zv": "#1F5FBF", "zvd": "#2E7D32", "unshaped": "#777"}[a])
                ax.annotate(a.upper() if a != "unshaped" else "unshaped",
                            (row["E_ratio_zv"], row["residual_deg"]), fontsize=7,
                            xytext=(4, 4), textcoords="offset points")
            elif math.isfinite(row["residual_deg"]):
                ax.plot(row["E_ratio_zv"], row["residual_deg"], "o" if row["success"] else "x",
                        color=ALGO_COLOR.get(a, "k"), ms=6, mfc="none" if not row["success"]
                        else ALGO_COLOR.get(a, "k"))
    for a, c in ALGO_COLOR.items():
        ax.plot([], [], "o", color=c, label=f"{a.upper()} (filled = success, x = not)")
    ax.axvline(1.2, color="r", lw=0.8, ls="--", label="budget 1.2 E_ZV")
    ax.axhline(0.5, color="gray", lw=0.8, ls=":", label="success tolerance 0.5 deg")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("E / E_ZV (no regeneration)")
    ax.set_ylabel("residual swing [deg]")
    ax.grid(alpha=0.3, which="both")
    ax.set_ylim(floor * 0.8, 40)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("Residual vs energy at T = 8.5 s (deterministic, nominal)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "front_vs_controllers.png", dpi=140)
    fig.savefig(OUT / "front_vs_controllers.pdf")
    plt.close(fig)
    print(f"wrote {OUT / 'front_vs_controllers.png'}")


def main() -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["repr", "front", "lqr", "figure"])
    ap.add_argument("--delta", type=float, default=0.05, help="control period [s]")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", message=".*reference table.*")
    OUT.mkdir(parents=True, exist_ok=True)
    {"repr": cmd_repr, "front": lambda: cmd_front(args.delta),
     "lqr": lambda: cmd_lqr(args.delta), "figure": cmd_figure}[args.command]()
    _ = json
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
