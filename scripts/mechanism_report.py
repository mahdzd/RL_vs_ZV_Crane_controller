"""Mechanism report (final-review plan 4.2, D-045): what did the successful agents learn?

Per controller (deterministic, nominal plant): brake decomposition of the residual, notch of the
full achieved acceleration (centre / depth / 0.5-deg bandwidth / zero order), lobe-spacing
prediction of the zero, actuator usage, feedforward vs feedback (closed loop vs open-loop replay
of the recorded voltage at L 0.8-1.2 x and after a 2-deg initial swing), mean |du/dtheta|.

Usage:
    python scripts/mechanism_report.py --runs "runs/*_P2-SN_sac_s9" "runs/*_T3_*_s1" ... --out results/final
"""

from __future__ import annotations

import argparse
import glob
import math
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from crane_rl.analysis import mechanism as M  # noqa: E402
from crane_rl.analysis.metrics import episode_metrics  # noqa: E402
from crane_rl.analysis.tables import md_table  # noqa: E402
from crane_rl.analysis.tools import ReplayPolicy, feedback_gains, rollout_obs  # noqa: E402
from crane_rl.baselines.policies import make_baseline  # noqa: E402
from crane_rl.config import compute_derived, load_env_config  # noqa: E402
from crane_rl.envs.crane_env import CraneEnv  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
G = 9.81
L_SET = (0.8, 0.9, 1.0, 1.1, 1.2)
NOM = "configs/env/crane_nominal.yaml"
RC = "configs/reward/shared_v6.yaml"


def run(cfg, pol, options=None):  # noqa: ANN001, ANN201
    """Deterministic episode -> (trajectory, observations, metrics)."""
    tr, obs = rollout_obs(CraneEnv(cfg, record=True), pol, 0, options, True)
    return tr, obs, episode_metrics(tr, cfg.sim.dt_ctrl)


def main() -> int:  # noqa: PLR0915
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="results/final")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    import torch

    torch.set_num_threads(1)
    from phase1 import Agent

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg0 = load_env_config(NOM, reward_config=RC)
    d = compute_derived(cfg0)
    wn, L0 = d.omega_n_nominal, cfg0.plant.l
    ctrls = [("ZV", cfg0, lambda: make_baseline("zv", cfg0), None, None),
             ("ZVD", cfg0, lambda: make_baseline("zvd", cfg0), None, None)]
    try:
        from phase2 import env_cfg

        from crane_rl.oc.solver import TvLqrPolicy

        oc_cfg = env_cfg(0.05)
        data = np.load("results/oc/front_solutions.npz")
        X, V = data["b_1.2_X"], data["b_1.2_V"]
        K = np.load("results/oc/oc_lqr_gains.npy")
        ctrls += [("OC open loop", oc_cfg, lambda: ReplayPolicy(V / oc_cfg.motor.V_max), None, None),
                  ("OC+LQR", oc_cfg, lambda: TvLqrPolicy(oc_cfg, X, V, K), None, None)]
    except Exception as exc:  # noqa: BLE001
        print("OC skipped:", exc)
    runs = [Path(m) for p in args.runs for m in sorted(glob.glob(p))
            if Path(m, "final_model.zip").exists()]
    for r in runs:
        ag = Agent(r)
        ctrls.append((f"{ag.group} s{ag.seed}", ag.cfg, (lambda a=ag: a.model), ag, ag.algo))
    rows, ff_rows, specs, trajs = [], [], {}, {}
    ratios = np.linspace(0.5, 1.5, 401)
    th0 = {"initial_state": [0.0, 0.0, math.radians(2.0), 0.0]}
    for name, cfg, fac, ag, algo in ctrls:
        tr, obs, m = run(cfg, fac())
        trajs[name] = tr
        a, dt = M.full_acceleration(tr)
        specs[name] = np.degrees(M.predicted_residual(a, dt, ratios * wn, G))
        row = {"controller": name, "pos_err_m": m["pos_err_m"], "residual_deg": m["residual_deg"],
               "E_ratio_zv": m["E_ratio_zv"], "success": m["success"]}
        row.update(M.brake_decomposition(tr, cfg.plant.l, wn))
        nm = M.notch_metrics(a, dt, wn)
        row.update({f"notch_{k}": v for k, v in nm.items()})
        ls = M.lobe_spacing(a, dt)
        row.update({"T_s": ls["T_s"], "lobe_zero_ratio": ls["omega_pred"] / wn})
        row.update(M.actuator_usage(tr, cfg.motor.i_max))
        if ag is not None:
            g = feedback_gains(ag.model, algo, obs, ag.cfg)
            row["mean_abs_du_dtheta"] = float(np.mean(np.abs(g["theta"])))
        rows.append(row)
        u = np.asarray(tr.u, float).copy()
        ff = {"controller": name}
        for r_ in L_SET:
            ov = {"params": {"l": L0 * r_}}
            _, _, mc = run(cfg, fac(), ov)
            _, _, mr = run(cfg, ReplayPolicy(u), ov)
            ff[f"L{r_}_closed"] = mc["residual_deg"]
            ff[f"L{r_}_replay"] = mr["residual_deg"]
        _, _, mc = run(cfg, fac(), th0)
        _, _, mr = run(cfg, ReplayPolicy(u), th0)
        ff["swing2deg_closed"] = mc["residual_deg"]
        ff["swing2deg_replay"] = mr["residual_deg"]
        ff_rows.append(ff)
        print("done", name, flush=True)
    df, fdf = pd.DataFrame(rows), pd.DataFrame(ff_rows)
    tag = f"_{args.tag}" if args.tag else ""
    df.to_csv(out / f"mechanism{tag}.csv", index=False)
    fdf.to_csv(out / f"feedforward{tag}.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, v in specs.items():
        ax.plot(ratios, v, "-" if name in ("ZV", "ZVD", "OC open loop", "OC+LQR") else "--",
                lw=1.3, label=name)
    ax.axhline(0.5, color="k", ls=":", lw=0.8)
    ax.axvline(1.0, color="k", ls=":", lw=0.5)
    ax.set_yscale("log")
    ax.set_xlabel(r"$\omega/\omega_n$ (= $\sqrt{L_{nom}/L}$)")
    ax.set_ylabel("predicted residual R [deg]")
    ax.set_title("Full achieved trolley acceleration incl. brake: R = |A(jw)| w / g", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(out / f"spectra_full{tag}.png", dpi=150)
    plt.close(fig)

    keys = [k for k in trajs if k in ("ZV", "ZVD", "OC open loop") or "P2-SN_sac s9" in k
            or "swingshaping s1" in k]
    fig, axs = plt.subplots(6, 1, figsize=(8, 12), sharex=True)
    for k in keys:
        tr = trajs[k]
        mv = np.asarray(tr.move_mask, bool)
        t = np.asarray(tr.t)[mv]
        for ax, (val, lab) in zip(axs, ((np.asarray(tr.xddot)[mv], "a [m/s$^2$]"),
                                       (np.asarray(tr.xdot)[mv], "v [m/s]"),
                                       (np.asarray(tr.x)[mv], "x [m]"),
                                       (np.degrees(np.asarray(tr.theta)[mv]), r"$\theta$ [deg]"),
                                       (np.asarray(tr.V)[mv], "V [V]"),
                                       (np.asarray(tr.i)[mv], "i [A]")), strict=False):
            ax.plot(t, val, lw=1.1, label=k)
            ax.set_ylabel(lab, fontsize=8)
    for ax in axs:
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7)
    axs[-1].set_xlabel("t [s] (move phase)")
    fig.tight_layout()
    fig.savefig(out / f"timeseries{tag}.png", dpi=150)
    plt.close(fig)

    cols1 = ["controller", "residual_deg", "E_ratio_zv", "A_pre_deg", "A_post_deg",
             "brake_kick_deg", "brake_share"]
    cols2 = ["controller", "notch_centre", "notch_R_at_wn_deg", "notch_band_width",
             "notch_zero_order", "notch_deepest", "T_s", "lobe_zero_ratio"]
    cols3 = ["controller", "u_sat_frac", "i_sat_frac", "i_peak_A", "E_acc_share",
             "E_coast_share", "E_dec_share", "mean_abs_du_dtheta"]
    text = ["# Mechanism report (final-review plan 4.2)", "",
            "Generated by `scripts/mechanism_report.py`; deterministic, nominal plant. "
            "R(omega) = |A(j omega)| omega / g of the full achieved trolley acceleration "
            "(move + brake impulse); R(omega_n) predicts the hold residual (linear theory).", "",
            "## Residual decomposition (brake kick)", "",
            "A_pre = swing amplitude just before braking; A_post = after the brake's thetadot jump "
            "v_b / L (sign from `brake_transition`); brake_share = (A_post - A_pre) / A_post "
            "(negative: the brake cancels part of the swing).", "",
            md_table(df[cols1], "{:.4f}"), "",
            "## Notch and lobe spacing", "",
            "notch_centre = local minimum of R nearest omega_n (ratio); band = contiguous R <= 0.5 "
            "deg range (ratio); zero_order ~1 simple (ZV-like), ~2 double (ZVD-like); deepest = "
            "global minimum on 0.6-1.4; lobe_zero_ratio = 2 pi / T_s / omega_n with T_s the "
            "spacing of the accelerating and braking lobe centroids.", "",
            md_table(df[[c for c in cols2 if c in df]], "{:.4f}"), "",
            "## Actuator usage", "", md_table(df[[c for c in cols3 if c in df]], "{:.4f}"), "",
            "## Feedforward vs feedback (residual deg, closed loop vs open-loop replay of the "
            "nominal voltage)", "", md_table(fdf, "{:.3f}"), "",
            f"Figures: `spectra_full{tag}.png`, `timeseries{tag}.png`."]
    (out / f"mechanism{tag}.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
