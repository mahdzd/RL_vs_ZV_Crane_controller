"""Static report plots. Every function takes data (+ optional ``ax``), returns the figure and
never calls ``plt.show()``. Units: SI in data, degrees only in labels/axes for angles."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from crane_rl.baselines.profiles import Reference
from crane_rl.evaluation.spectral import excitation_spectrum
from crane_rl.evaluation.trajectory import Trajectory
from crane_rl.viz import style

PANELS = ("x", "xdot", "theta", "V", "i", "E")
_YLABEL = {
    "x": "x [m]", "xdot": r"$\dot x$ [m/s]", "theta": r"$\theta$ [deg]", "V": "V [V]",
    "i": "i [A]", "E": r"$E_{\mathrm{noregen}}$ [J]",
}


def _hold_start(traj: Trajectory) -> float | None:
    hold = traj.hold_mask
    return float(traj.t[np.argmax(hold)]) if np.any(hold) else None


def _decorate_phases(ax: Axes, traj: Trajectory) -> None:
    t_h = _hold_start(traj)
    if t_h is not None:
        ax.axvspan(t_h, traj.t[-1], color=style.HOLD_SHADE, zorder=0, lw=0)
        ax.axvline(t_h, color=style.MUTED, lw=0.8, ls=":", zorder=1)


def _series(traj: Trajectory, key: str) -> np.ndarray:
    if key == "theta":
        return np.degrees(traj.theta)
    if key == "E":
        return traj.E_noregen
    return getattr(traj, key)


def _label(traj: Trajectory) -> str:
    return traj.label or "episode"


def _episode_axes(n: int = len(PANELS), wide: bool = False) -> tuple[Figure, np.ndarray]:
    style.apply_style()
    w = style.FIG_WIDTH_WIDE_IN if wide else style.FIG_WIDTH_IN
    fig, axes = plt.subplots(n, 1, sharex=True, figsize=(w, 1.1 * n + 0.4))
    return fig, np.atleast_1d(axes)


def _draw_episode(axes: np.ndarray, trajs: Sequence[Trajectory],
                  refs: Sequence[Reference | None] | None = None) -> None:
    refs = refs if refs is not None else [None] * len(trajs)
    first = trajs[0]
    for ax in axes:
        _decorate_phases(ax, first)
    for traj, ref in zip(trajs, refs, strict=True):
        lab = _label(traj)
        kw = {"color": style.color(lab), "ls": style.linestyle(lab), "lw": 1.2}
        for ax, key in zip(axes, PANELS, strict=True):
            ax.plot(traj.t, _series(traj, key), label=lab, **kw)
        if ref is not None:
            axes[0].plot(ref.t, ref.x_ref, color=style.color(lab), lw=0.7, alpha=0.6,
                         ls=(0, (1, 1)))
    p = first.params
    if "x_target" in p:
        axes[0].axhline(p["x_target"], color=style.MUTED, lw=0.7, ls="--")
    if "tol_residual_deg" in p and _hold_start(first) is not None:
        tol = p["tol_residual_deg"]
        axes[2].fill_between([_hold_start(first), first.t[-1]], -tol, tol,
                             color=style.COLORS["zv"], alpha=0.08, lw=0)
    budget = p.get("E_budget")
    if budget is not None and np.isfinite(budget):
        axes[5].axhline(budget, color=style.INK, lw=0.8, ls="--")
        axes[5].annotate("budget", (first.t[-1], budget), ha="right", va="bottom",
                         fontsize=6, color=style.MUTED)
    for ax, key in zip(axes, PANELS, strict=True):
        ax.set_ylabel(_YLABEL[key])
    axes[-1].set_xlabel("t [s]")


def plot_episode(traj: Trajectory, ref: Reference | None = None) -> Figure:
    """Stacked panels: x (+reference, target), xdot, theta (hold tolerance band), V, i, energy
    (+budget). Hold phase shaded, vertical line at T_move. Voltage and current use separate
    panels (one y-scale per axis)."""
    fig, axes = _episode_axes()
    _draw_episode(axes, [traj], [ref])
    axes[0].set_title(_label(traj))
    return fig


def plot_comparison(trajs: Sequence[Trajectory],
                    refs: Sequence[Reference | None] | None = None) -> Figure:
    """Same panels as :func:`plot_episode` with all controllers overlaid (main figure)."""
    fig, axes = _episode_axes(wide=True)
    _draw_episode(axes, trajs, refs)
    axes[0].legend(loc="lower right", ncol=len(trajs))
    return fig


def plot_velocity_profiles(trajs: Sequence[Trajectory], T_d: float,
                           ax: Axes | None = None) -> Figure:
    """Trolley velocity of the move phase with markers at t = 0 and t = T_d/2 [s]."""
    style.apply_style()
    if ax is None:
        fig, ax = plt.subplots(figsize=(style.FIG_WIDTH_IN, 2.0))
    else:
        fig = ax.figure
    for traj in trajs:
        lab = _label(traj)
        m = traj.move_mask
        ax.plot(traj.t[m], traj.xdot[m], color=style.color(lab), ls=style.linestyle(lab),
                label=lab)
    for tm, txt in ((0.0, "0"), (T_d / 2, r"$T_d/2$")):
        ax.axvline(tm, color=style.MUTED, lw=0.8, ls=":")
        ax.annotate(txt, (tm, ax.get_ylim()[1]), ha="left", va="top", fontsize=7,
                    color=style.MUTED)
    ax.set_xlabel("t [s]")
    ax.set_ylabel(r"$\dot x$ [m/s]")
    if len(trajs) > 1:
        ax.legend()
    return fig


def plot_sensitivity(df: pd.DataFrame, analytical: dict[str, tuple[np.ndarray, np.ndarray]]
                     | None = None, theta_tol_deg: float | None = None,
                     ax: Axes | None = None, logy: bool = True) -> Figure:
    """Residual (max |theta| in hold, deg) vs omega/omega_design per controller.

    ``df`` needs columns ``controller, omega_ratio, residual_max_deg``. ``analytical`` maps a
    controller to ``(ratios, residual_deg)`` drawn as thin lines (env results as markers).
    """
    style.apply_style()
    if ax is None:
        fig, ax = plt.subplots(figsize=(style.FIG_WIDTH_IN, 2.4))
    else:
        fig = ax.figure
    for name, g in df.groupby("controller", sort=False):
        g = g.groupby("omega_ratio", as_index=False)["residual_max_deg"].mean()
        c = style.color(str(name))
        ax.plot(g["omega_ratio"], g["residual_max_deg"], color=c, ls=style.linestyle(str(name)),
                marker=style.MARKERS.get(style.controller_key(str(name)), "o"), ms=2.8,
                lw=1.2, label=f"{name} (env)")
        if analytical and name in analytical:
            r, v = analytical[name]
            ax.plot(r, v, color=c, lw=0.7, alpha=0.7, ls="-", label=f"{name} (analytical)")
    ax.axvline(1.0, color=style.MUTED, lw=0.6, ls=":")
    if logy:
        ax.set_yscale("log")
        vals = df["residual_max_deg"].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals) & (vals > 0)]
        if vals.size:  # analytical notches go to ~0: clamp to the measured range
            ax.set_ylim(vals.min() / 3.0, vals.max() * 2.0)
    if theta_tol_deg is not None:
        ax.axhline(theta_tol_deg, color=style.INK, lw=0.8, ls="--")
        ax.annotate(r"$\theta_{tol}$", (ax.get_xlim()[1], theta_tol_deg), ha="right",
                    va="bottom", fontsize=7, color=style.MUTED)
    ax.set_xlabel(r"$\omega / \omega_{\mathrm{design}}$")
    ax.set_ylabel("residual max [deg]")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=6)
    return fig


def plot_excitation_spectrum(trajs: Sequence[Trajectory],
                             ratios: np.ndarray | None = None,
                             ax: Axes | None = None) -> Figure:
    """|X(omega)| of the trolley acceleration vs omega/omega_n (log y), line at 1."""
    style.apply_style()
    if ax is None:
        fig, ax = plt.subplots(figsize=(style.FIG_WIDTH_IN, 2.2))
    else:
        fig = ax.figure
    ratios = np.linspace(0.3, 3.0, 400) if ratios is None else ratios
    for traj in trajs:
        lab = _label(traj)
        w_n = traj.params["omega_n"]
        m = traj.move_mask
        spec = excitation_spectrum(traj.xddot[m], traj.params["dt_phys"], ratios * w_n,
                                   traj.params.get("zeta", 0.0))
        ax.plot(ratios, np.maximum(spec, 1e-6), color=style.color(lab),
                ls=style.linestyle(lab), label=lab)
    ax.axvline(1.0, color=style.MUTED, lw=0.8, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\omega / \omega_n$")
    ax.set_ylabel(r"$|X(\omega)|$ [m/s]")
    if len(trajs) > 1:
        ax.legend()
    return fig


def plot_energy_residual(df: pd.DataFrame, budget: float | None = None,
                         ax: Axes | None = None) -> Figure:
    """Scatter of E_noregen [J] vs residual_max [deg] per controller (one point per seed)."""
    style.apply_style()
    if ax is None:
        fig, ax = plt.subplots(figsize=(style.FIG_WIDTH_IN, 2.4))
    else:
        fig = ax.figure
    for name, g in df.groupby("controller", sort=False):
        key = style.controller_key(str(name))
        ax.scatter(g["E_noregen_J"], g["residual_max_deg"], s=22, color=style.color(str(name)),
                   marker=style.MARKERS.get(key, "o"), edgecolors="white", linewidths=1.0,
                   label=str(name), zorder=3)
    if budget is not None and np.isfinite(budget):
        ax.axvline(budget, color=style.INK, lw=0.8, ls="--")
        ax.annotate("budget", (budget, ax.get_ylim()[1]), ha="left", va="top", fontsize=7,
                    color=style.MUTED)
    ax.set_yscale("log")
    ax.set_xlabel(r"$E_{\mathrm{noregen}}$ [J]")
    ax.set_ylabel("residual max [deg]")
    ax.legend()
    return fig
