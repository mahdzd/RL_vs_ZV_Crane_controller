"""Compact report figures (figures/report/): baselines and ZV-comparable agents only. No training.

Reads the saved rollouts and summaries of the impulse analysis (results/impulse/*, D-057), so
it needs no simulation:

1. fig_motion: move-phase velocity, swing and voltage of ZV, ZVD and three ZV-comparable agents.
2. fig_shaping: (a) phasor P(t) of the trolley acceleration (incl. brake), (b) equivalent shaper
   impulses, (c) closed-loop residual vs cable length.

Usage:
    python scripts/report_figures_v2.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from crane_rl.analysis import impulse as ia  # noqa: E402

SRC = Path("results/impulse")
OUT = Path("figures/report")
# label, folder, colour, line style. Only baselines and ZV-comparable agents (<= 0.142 deg).
POL = [("ZV", "ZV_baseline", "#1F5FBF", "-"),
       ("ZVD (8.5 s)", "ZVD_baseline", "#2E7D32", "-"),
       ("SAC SN s9", "P2-SN_sac_s9", "#C2185B", "--"),
       ("SAC SN s1", "P2-SN_sac_s1", "#F57C00", "--"),
       ("SAC T3 s5", "T3_s5", "#7B1FA2", "--"),
       ("SAC T3 s8", "T3_s8", "#8D6E63", "--"),
       ("PPO ROC s3", "ROC_s3", "#000000", "-.")]
MOTION = ("ZV", "ZVD (8.5 s)", "SAC SN s9", "SAC T3 s5", "PPO ROC s3")
PHASOR = ("ZV", "ZVD (8.5 s)", "SAC SN s9", "PPO ROC s3")

plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "legend.fontsize": 6,
                     "xtick.labelsize": 6, "ytick.labelsize": 6})


def _load(folder: str) -> tuple[pd.DataFrame, dict]:
    """Rollout table and summary of one analysed policy."""
    return (pd.read_csv(SRC / folder / "rollout.csv"),
            json.loads((SRC / folder / "summary.json").read_text(encoding="utf-8")))


def motion() -> None:
    """Figure 1: velocity [m/s], swing [deg] and voltage [V] in the move phase."""
    fig, axs = plt.subplots(3, 1, figsize=(3.45, 3.3), sharex=True)
    for lab, folder, c, ls in POL:
        if lab not in MOTION:
            continue
        df, _ = _load(folder)
        mv = df[df["phase"] == 0]
        for ax, col, scale in zip(axs, ("v", "theta", "V"), (1.0, 180 / np.pi, 1.0), strict=True):
            ax.plot(mv["t"], mv[col] * scale, ls, color=c, lw=1.0, label=lab)
    for ax, lab in zip(axs, ("$v$ [m/s]", r"$\theta$ [deg]", "$V$ [V]"), strict=True):
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    h, lb = axs[0].get_legend_handles_labels()
    fig.legend(h, lb, ncol=3, loc="upper center", frameon=False, bbox_to_anchor=(0.55, 1.0))
    axs[-1].set_xlabel("t [s] (move phase, $T_d$ = 4.91 s)")
    fig.tight_layout(pad=0.3, h_pad=0.2, rect=(0, 0, 1, 0.9))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_motion.{ext}", dpi=200)
    plt.close(fig)


def shaping() -> None:
    """Figure 2: phasor, equivalent shaper and closed-loop cable-length sensitivity."""
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.15),
                            gridspec_kw={"width_ratios": [1.0, 1.15, 1.3]})
    for lab, folder, c, ls in POL:
        df, s = _load(folder)
        p = ia.Pendulum(L=s["L"], zeta=s["zeta"])
        dt = float(df["t"].iloc[1] - df["t"].iloc[0])
        a = df.loc[df["phase"] == 0, "a"].to_numpy()
        if lab in PHASOR:
            _, P = ia.phasor(a, dt, p, [(s["T_move"], -s["v_brake"])])
            axs[0].plot(P.real, P.imag, ls, color=c, lw=1.0, label=lab)
            axs[0].plot(P.real[-1], P.imag[-1], "o", color=c, ms=2.5)
        A, t = np.asarray(s["eq"]["A"]), np.asarray(s["eq"]["t_Td"])
        big = A >= 0.05
        off = (POL.index((lab, folder, c, ls)) - 3) * 0.018
        axs[1].vlines(t[big] + off, 0, A[big], color=c, lw=1.4)
        axs[1].plot(t[big] + off, A[big], "o", color=c, ms=2.5)
        cl = s["closed_loop"]
        r = np.array([float(k) for k in cl])
        v = np.array([float(x) for x in cl.values()])
        axs[2].plot(r, np.where(np.isfinite(v), v, np.nan), ls, color=c, marker="o", ms=2, lw=1.0,
                    label=lab)
    axs[0].axhline(0, color="k", lw=0.4)
    axs[0].axvline(0, color="k", lw=0.4)
    axs[0].set_xlabel("Re $P$ [m/s]")
    axs[0].set_ylabel("Im $P$ [m/s]")
    axs[0].set_title("(a) phasor $P(t)$, dot = end (0 = no swing)", fontsize=7)
    axs[0].set_aspect("equal", adjustable="datalim")
    axs[0].legend(frameon=False, loc="lower left")
    axs[1].set_xlabel("impulse time $t/T_d$")
    axs[1].set_ylabel("impulse amplitude")
    axs[1].set_xticks([0, 0.25, 0.5, 0.75, 1.0, 1.25])
    axs[1].set_title("(b) equivalent shaper (NNLS fit)", fontsize=7)
    axs[2].legend(frameon=False, fontsize=5.2, loc="upper center", ncol=2)
    axs[2].axhline(0.5, color="k", lw=0.7, ls=":")
    axs[2].set_yscale("log")
    axs[2].set_ylim(1e-2, 60)
    axs[2].set_xlabel(r"cable length $L/L_\mathrm{nom}$ (policy fixed)")
    axs[2].set_ylabel("residual [deg]")
    axs[2].set_title("(c) closed loop vs cable length", fontsize=7)
    for ax in axs:
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout(pad=0.3, w_pad=0.6)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_shaping.{ext}", dpi=200)
    plt.close(fig)


def main() -> int:
    """Entry point."""
    OUT.mkdir(parents=True, exist_ok=True)
    motion()
    shaping()
    print("wrote", sorted(p.name for p in OUT.iterdir()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
