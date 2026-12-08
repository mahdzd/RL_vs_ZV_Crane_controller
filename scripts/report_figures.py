"""Figures for the final report (figures/final/). No training.

1. sensitivity_L_final: residual vs cable length (command / policy fixed) for the baselines
   (from results/final/audit_*_Lsweep.csv) and the best closed-loop agents (simulated here).
2. success_arms: deterministic primary success per arm with Wilson 95 % CIs
   (results/final/stats_arms.csv).

Usage:
    python scripts/report_figures.py
"""

from __future__ import annotations

import glob
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from crane_rl.analysis.metrics import episode_metrics  # noqa: E402
from crane_rl.analysis.tools import rollout_obs  # noqa: E402
from crane_rl.envs.crane_env import CraneEnv  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
OUT = Path("figures/final")
AGENTS = {"SAC SN s9": "runs/2026120[23]-*_P2-SN_sac_s9", "SAC SN s1": "runs/2026120[23]-*_P2-SN_sac_s1",
          "SAC S4 s1": "runs/2026120[23]-*_P2-S4_sac_s1", "SAC T3 s5": "runs/2026120[45]-*_T3_sac_sn_swingshaping_s5",
          "SAC T3 s8": "runs/2026120[45]-*_T3_sac_sn_swingshaping_s8"}
RATIOS = np.round(np.arange(0.7, 1.31, 0.05), 2)
LABELS = {"P2-Z4": "PPO v6", "P2-Z3": "PPO v6+$\\Phi_x$", "P2-Z1": "PPO v10.1",
          "P2-Z2": "PPO v10.1+$\\Phi_x$ (Z2)", "P2-N": "PPO v6, $\\sigma$ anneal",
          "P2-S4": "SAC v6", "P2-S3": "SAC v6+$\\Phi_x$", "P2-S1": "SAC v10.1",
          "P2-SN": "SAC v6, entropy anneal (SN)", "PV11": "PPO v11", "P1": "Z2 trolley-only",
          "T1": "SN trolley-only", "T2": "T1 + random L", "T2o": "T2 + oracle $\\omega_n$",
          "T3": "SN + swing $\\Phi_\\theta$ (T3)", "T4": "SN, transit factor",
          "T5": "T1 + smoothness", "T6": "T3 time-only", "P6": "Z2+$\\Phi_\\theta$ time-only",
          "P6c": "Z2 time-only", "P7": "Z2 + $\\Phi_\\theta$", "D1": "DDPG v6 + $\\Phi_\\theta$",
          "R1": "Z2 time-only residual on base", "P7L": "Z2 + $\\Phi_\\theta$, $\\lambda$ 0.99"}


def sensitivity() -> None:
    """Figure 1."""
    from phase1 import Agent

    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    sh = pd.read_csv("results/final/audit_shapers_Lsweep.csv")
    styles = {"ZV": ("#1F5FBF", "-"), "ZVD (8.5 s, compressed base)": ("#2E7D32", "-"),
              "ZVD (own move time)": ("#2E7D32", ":")}
    for name, (c, ls) in styles.items():
        g = sh[sh["controller"] == name]
        ax.plot(g["ratio"], g["residual_deg"], ls, color=c, marker="s", ms=3, label=name)
    oc = pd.read_csv("results/final/audit_oclqr_Lsweep.csv")
    g = oc[oc["controller"].str.startswith("OC+LQR (published")]
    ax.plot(g["ratio"], g["residual_deg"], "-", color="#555555", marker="^", ms=3,
            label="OC + TV-LQR")
    fb = pd.read_csv("results/final/audit_zvfb_Lsweep.csv")
    col = [c for c in fb.columns if c.startswith("ZV+FB (")][0]
    ax.plot(fb["ratio"], fb[col], "-.", color="#1F5FBF", label="ZV + swing feedback")
    cmap = plt.get_cmap("plasma")
    for i, (lab, pat) in enumerate(AGENTS.items()):
        ag = Agent(Path(sorted(glob.glob(pat))[-1]))
        res = []
        for r in RATIOS:
            tr, _ = rollout_obs(CraneEnv(ag.cfg, record=True), ag.model, 0,
                                {"params": {"l": ag.cfg.plant.l * float(r)}}, True)
            res.append(episode_metrics(tr, ag.cfg.sim.dt_ctrl)["residual_deg"])
        ax.plot(RATIOS, res, "--", color=cmap(0.1 + 0.18 * i), marker="o", ms=3, label=lab)
    ax.axhline(0.5, color="k", lw=0.7, ls="--")
    ax.set_yscale("log")
    ax.set_ylim(5e-3, 10)  # OC's exact nominal zero (3e-7 deg) is clipped
    ax.set_xlabel(r"cable length $L/L_\mathrm{nom}$ (command or policy fixed)")
    ax.set_ylabel(r"residual swing [deg]")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"sensitivity_L_final.{ext}", dpi=170)
    plt.close(fig)


def success_arms() -> None:
    """Figure 2."""
    st = pd.read_csv("results/final/stats_arms.csv")
    rows = []
    for _, r in st.iterrows():
        k, n = (int(v) for v in r["final_success"].split("/"))
        lo, hi = (float(v) for v in r["wilson95"].split("-"))
        rows.append((LABELS.get(r["arm"], r["arm"]), k / n, lo, hi, n, r["arm"]))
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(6.6, 0.22 * len(rows) + 0.8))
    y = np.arange(len(rows))
    p = np.array([r[1] for r in rows])
    err = np.array([[r[1] - r[2] for r in rows], [r[3] - r[1] for r in rows]])
    cols = ["#7B3FA0" if r[5].startswith(("P2-S", "T", "D")) and not r[5].startswith("T6")
            or r[5] == "T6" else "#E07B00" for r in rows]
    ax.barh(y, p, color=cols, alpha=0.75)
    ax.errorbar(p, y, xerr=err, fmt="none", ecolor="k", lw=0.8, capsize=2)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r[0]} (n={r[4]})" for r in rows], fontsize=6.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("deterministic primary success (final models), 95 % Wilson CI")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"success_arms.{ext}", dpi=170)
    plt.close(fig)


def main() -> int:
    """Entry point."""
    warnings.filterwarnings("ignore")
    import torch

    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    success_arms()
    sensitivity()
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
