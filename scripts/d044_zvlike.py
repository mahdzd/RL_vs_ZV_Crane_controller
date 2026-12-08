"""D-044 analysis: how ZV-like is each agent's command? (no training)

For each run (deterministic final model, nominal plant) and the ZV / ZVD / unshaped baselines:
voltage-profile correlation with ZV and ZVD over the move, notch depth V(omega_n) and the
"0.5 deg band" (range of omega/omega_n where the excitation relative to the unshaped profile is
below the v11 x_tol = 0.085, about the 0.5 deg residual level), peak and integrated transit swing,
J_du, and the closed-loop vs open-loop-replay residual at L = 0.8 / 1.0 / 1.2 x.

Usage:
    python scripts/d044_zvlike.py --runs "runs/*_T3_*_s1" "runs/*_T1_*_s2" ... --out results/d044
"""

from __future__ import annotations

import argparse
import glob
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
from crane_rl.envs.crane_env import CraneEnv  # noqa: E402
from crane_rl.evaluation.spectral import excitation_spectrum  # noqa: E402

SEED = 29999
X_TOL = 0.085
RATIOS = np.linspace(0.5, 1.5, 201)


def episode(cfg, policy, options=None):  # noqa: ANN001, ANN201
    """(trajectory, metrics) of one deterministic episode."""
    tr, _ = rollout_obs(CraneEnv(cfg, record=True), policy, SEED, options, True)
    return tr, episode_metrics(tr, cfg.sim.dt_ctrl)


def features(tr, ref_spec, zv_V, zvd_V, cfg) -> dict:  # noqa: ANN001
    """ZV-likeness features of one trajectory (SI units; degrees in *_deg)."""
    mv = tr.move_mask
    dt = cfg.sim.dt_phys
    wn = tr.params["omega_n"]
    spec = excitation_spectrum(tr.xddot[mv], dt, RATIOS * wn, cfg.plant.zeta) / ref_spec
    below = spec <= X_TOL
    i1 = int(np.argmin(np.abs(RATIOS - 1.0)))
    if below[i1]:
        lo = i1
        while lo > 0 and below[lo - 1]:
            lo -= 1
        hi = i1
        while hi < len(RATIOS) - 1 and below[hi + 1]:
            hi += 1
        band = (float(RATIOS[lo]), float(RATIOS[hi]))
    else:
        band = (math.nan, math.nan)
    V = tr.V[mv]
    u = np.asarray(tr.u, float)
    du = np.diff(np.concatenate(([0.0], u))) / cfg.sim.dt_ctrl
    return {"corr_V_ZV": float(np.corrcoef(V, zv_V[: len(V)])[0, 1]),
            "corr_V_ZVD": float(np.corrcoef(V, zvd_V[: len(V)])[0, 1]),
            "X_at_wn": float(np.interp(1.0, RATIOS, spec)),
            "min_X_ratio": float(RATIOS[np.argmin(spec)]),
            "band_lo": band[0], "band_hi": band[1],
            "band_width": band[1] - band[0] if np.isfinite(band[0]) else 0.0,
            "transit_peak_deg": float(np.degrees(np.max(np.abs(tr.theta[mv])))),
            "transit_int_theta2": float(np.sum(tr.theta[mv] ** 2) * dt),
            "J_du": float(np.sum(du * du) * cfg.sim.dt_ctrl)}, spec


def main() -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="results/d044")
    ap.add_argument("--tag", default="d044")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    import torch

    torch.set_num_threads(1)
    from phase1 import Agent  # same nominal-plant agent loader as phase1.py

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [Path(m) for p in args.runs for m in sorted(glob.glob(p))
            if Path(m, "final_model.zip").exists()]
    agents = [Agent(r) for r in runs]
    cfg0 = agents[0].cfg
    base = {n: episode(cfg0, make_baseline(n, cfg0)) for n in ("unshaped", "zv", "zvd")}
    wn = base["zv"][0].params["omega_n"]
    tu = base["unshaped"][0]
    ref_spec = excitation_spectrum(tu.xddot[tu.move_mask], cfg0.sim.dt_phys, RATIOS * wn,
                                   cfg0.plant.zeta)
    zv_V = base["zv"][0].V[base["zv"][0].move_mask]
    zvd_V = base["zvd"][0].V[base["zvd"][0].move_mask]
    rows, specs, profiles = [], {}, {}
    entries = [(n.upper(), cfg0, make_baseline(n, cfg0), base[n]) for n in ("zv", "zvd",
                                                                          "unshaped")]
    entries += [(f"{ag.group} s{ag.seed}", ag.cfg, ag.model, None) for ag in agents]
    for name, cfg, pol, done in entries:
        tr, m = done if done is not None else episode(cfg, pol)
        f, spec = features(tr, ref_spec, zv_V, zvd_V, cfg)
        specs[name] = spec
        profiles[name] = tr
        row = {"controller": name, "pos_err_m": m["pos_err_m"], "residual_deg": m["residual_deg"],
               "E_ratio_zv": m["E_ratio_zv"], "success": m["success"], **f}
        for r in (0.8, 1.2):
            ov = {"params": {"l": cfg.plant.l * r}}
            _, mc = episode(cfg, pol, ov)
            _, mr = episode(cfg, ReplayPolicy(tr.u), ov)
            row[f"res_L{r}_closed_deg"] = mc["residual_deg"]
            row[f"res_L{r}_replay_deg"] = mr["residual_deg"]
        rows.append(row)
        print("done", name, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / f"zvlike_{args.tag}.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for name, v in specs.items():
        ls = "-" if name in ("ZV", "ZVD", "UNSHAPED") else "--"
        ax.plot(RATIOS, v, ls, lw=1.4, label=name)
    ax.axhline(X_TOL, color="k", lw=0.7, ls=":")
    ax.axvline(1.0, color="k", lw=0.5, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\omega/\omega_n$")
    ax.set_ylabel("excitation / unshaped excitation")
    ax.set_title("Notch of the trolley acceleration (dotted: ~0.5 deg level)", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(out / f"notch_{args.tag}.png", dpi=150)
    plt.close(fig)

    fig, axs = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for name, tr in profiles.items():
        if name == "UNSHAPED":
            continue
        ls = "-" if name in ("ZV", "ZVD") else "--"
        axs[0].plot(tr.t, tr.V, ls, lw=1.1, label=name)
        axs[1].plot(tr.t, np.degrees(tr.theta), ls, lw=1.1, label=name)
    axs[0].set_ylabel("V [V]")
    axs[1].set_ylabel(r"$\theta$ [deg]")
    axs[1].set_xlabel("t [s]")
    for ax in axs:
        ax.axvline(profiles["ZV"].params["T_move"], color="k", lw=0.6, ls=":")
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=6, ncol=3)
    fig.tight_layout()
    fig.savefig(out / f"voltage_{args.tag}.png", dpi=150)
    plt.close(fig)

    text = ["# D-044: how ZV-like are the agents' commands?", "",
            "Generated by `scripts/d044_zvlike.py`; deterministic final models, nominal plant. "
            "corr_V_* = Pearson correlation of the motor voltage over the move with ZV / ZVD; "
            "X_at_wn = excitation at omega_n relative to the unshaped profile (0 = perfect notch); "
            "band = omega/omega_n range around 1 with relative excitation <= 0.085 (~0.5 deg); "
            "res_L*_closed / replay = residual at L x 0.8 / 1.2 in closed loop and when the "
            "nominal voltage sequence is replayed open loop (similar = feedforward shaping, "
            "replay much worse = feedback).", "", md_table(df), "",
            f"Figures: `notch_{args.tag}.png`, `voltage_{args.tag}.png`."]
    (out / f"zvlike_{args.tag}.md").write_text("\n".join(text), encoding="utf-8")
    print(md_table(df[["controller", "residual_deg", "corr_V_ZV", "corr_V_ZVD", "X_at_wn",
                       "band_width", "transit_peak_deg", "J_du", "res_L0.8_closed_deg",
                       "res_L0.8_replay_deg"]]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
