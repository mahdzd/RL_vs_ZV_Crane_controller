"""Report figures for trained agents (PPO spec Section 6, off-policy spec Section 3.4).

Every function takes saved data (eval logs, metrics tables, trajectories) and returns a Figure;
nothing here reads live training.
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from crane_rl.evaluation.trajectory import Trajectory
from crane_rl.viz import style

CURVE_PANELS = (("residual_max_deg", "residual max [deg]", True),
                ("success", "success rate", False),
                ("E_ratio_zv", r"$E / E_{ZV}$", False),
                ("ep_return", "episode return", False))


def _group_color(name: str, k: int) -> str:
    key = style.controller_key(name)
    if key == "rl" and k % 2 == 1:
        key = "rl2"
    return style.COLORS[key]


def plot_learning_curves(logs: dict[str, list[pd.DataFrame]], x: str = "timesteps",
                         refs: dict[str, float] | None = None, tol_deg: float = 0.5,
                         logx: bool = False, panels: Sequence = CURVE_PANELS) -> Figure:
    """Eval metrics vs ``x`` (``timesteps`` or ``wall_clock_h``): thin line per seed, mean ±
    std band per group. ``logs`` maps a group name to the eval_log DataFrames of its seeds;
    ``refs`` maps a metric to the ZV value (horizontal line)."""
    style.apply_style()
    fig, axes = plt.subplots(1, len(panels), figsize=(style.FIG_WIDTH_WIDE_IN, 2.0))
    axes = np.atleast_1d(axes)
    for k, (name, runs) in enumerate(logs.items()):
        c = _group_color(name, k)
        ls = style.linestyle(name)
        grid = None
        for ax, (col, _, _) in zip(axes, panels, strict=True):
            ys = []
            for e in runs:
                if col not in e or x not in e:
                    continue
                ax.plot(e[x], e[col], color=c, lw=0.5, alpha=0.35)
                ys.append(e[[x, col]].dropna())
            if not ys:
                continue
            grid = np.unique(np.concatenate([y[x].to_numpy() for y in ys]))
            mat = np.array([np.interp(grid, y[x], y[col], left=np.nan, right=np.nan)
                            for y in ys])
            mean, sd = np.nanmean(mat, axis=0), np.nanstd(mat, axis=0)
            ax.plot(grid, mean, color=c, ls=ls, lw=1.3, label=f"{name} (n={len(ys)})")
            ax.fill_between(grid, mean - sd, mean + sd, color=c, alpha=0.15, lw=0)
    for ax, (col, lab, logy) in zip(axes, panels, strict=True):
        if refs and col in refs and np.isfinite(refs[col]):
            ax.axhline(refs[col], color=style.COLORS["zv"], lw=0.9, ls="-", label="ZV")
        if col == "residual_max_deg":
            ax.axhline(tol_deg, color=style.INK, lw=0.7, ls="--", label=r"$\theta_{tol}$")
        if logy:
            ax.set_yscale("log")
        if logx:
            ax.set_xscale("log")
        ax.set_ylabel(lab)
        ax.set_xlabel("env steps" if x == "timesteps" else "wall-clock [h]")
    axes[0].legend(fontsize=6, loc="best")
    return fig


def plot_energy_residual_seeds(seeds: pd.DataFrame, base: pd.DataFrame,
                               budget_ratio: float | None = 1.2, tol_deg: float = 0.5) -> Figure:
    """E/E_ZV vs residual: one point per RL seed (per group), baselines as large markers."""
    style.apply_style()
    fig, ax = plt.subplots(figsize=(style.FIG_WIDTH_IN, 2.5))
    for k, (name, g) in enumerate(seeds[seeds["status"] == "done"].groupby("run_name",
                                                                          sort=False)):
        key = style.controller_key(str(name))
        ax.scatter(g["E_ratio_zv"], g["residual_max_deg"], s=18, color=_group_color(name, k),
                   marker=style.MARKERS.get(key, "D"), edgecolors="white", linewidths=0.6,
                   label=str(name), zorder=3)
    for _, b in base.iterrows():
        key = style.controller_key(b["controller"])
        ax.scatter([b["E_ratio_zv"]], [b["residual_max_deg"]], s=45, color=style.COLORS[key],
                   marker=style.MARKERS.get(key, "o"), edgecolors=style.INK, linewidths=0.6,
                   label=b["controller"], zorder=4)
    if budget_ratio:
        ax.axvline(budget_ratio, color=style.INK, lw=0.8, ls="--")
    ax.axhline(tol_deg, color=style.MUTED, lw=0.7, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel(r"$E_{\mathrm{noregen}} / E_{ZV}$")
    ax.set_ylabel("residual max [deg]")
    ax.legend(fontsize=6, ncol=2)
    return fig


def plot_offnominal(off: pd.DataFrame, tol_deg: float = 0.5) -> Figure:
    """Residual vs omega/omega_design: mean ± std over seeds per group (columns group,
    omega_ratio, mean, std)."""
    style.apply_style()
    fig, ax = plt.subplots(figsize=(style.FIG_WIDTH_IN, 2.4))
    for k, (name, g) in enumerate(off.groupby("group", sort=False)):
        g = g.sort_values("omega_ratio")
        key = style.controller_key(str(name))
        c = _group_color(str(name), k) if key not in ("zv", "zvd", "unshaped") \
            else style.COLORS[key]
        ax.plot(g["omega_ratio"], g["mean"], color=c, ls=style.linestyle(str(name)),
                marker=style.MARKERS.get(key, "o"), ms=3, lw=1.1, label=str(name))
        if g["std"].notna().any():
            ax.fill_between(g["omega_ratio"], g["mean"] - g["std"].fillna(0),
                            g["mean"] + g["std"].fillna(0), color=c, alpha=0.15, lw=0)
    ax.axhline(tol_deg, color=style.INK, lw=0.7, ls="--")
    ax.axvline(1.0, color=style.MUTED, lw=0.6, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\omega / \omega_{\mathrm{design}}$")
    ax.set_ylabel("residual max [deg]")
    ax.legend(fontsize=6, ncol=2)
    return fig


def plot_q_diagnostics(logs: dict[str, list[pd.DataFrame]]) -> Figure:
    """Critic estimate Q(s0, pi(s0)) vs actual discounted return from s0 during training."""
    style.apply_style()
    fig, ax = plt.subplots(figsize=(style.FIG_WIDTH_IN, 2.4))
    for k, (name, runs) in enumerate(logs.items()):
        c = _group_color(name, k)
        for j, e in enumerate(runs):
            if "q_init" not in e or not np.isfinite(e["q_init"]).any():
                continue
            ax.plot(e["timesteps"], e["q_init"], color=c, lw=1.0, ls="-",
                    label=f"{name} Q" if j == 0 else None)
            ax.plot(e["timesteps"], e["return_init"], color=c, lw=0.8, ls=":",
                    label=f"{name} return" if j == 0 else None)
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_xlabel("env steps")
    ax.set_ylabel(r"$Q(s_0,\pi(s_0))$ vs return")
    ax.legend(fontsize=6)
    return fig


def plot_summary_bars(seeds: pd.DataFrame, base: pd.DataFrame) -> Figure:
    """Residual and E/E_ZV per group (bar = mean, dots = seeds), baselines as bars."""
    style.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(style.FIG_WIDTH_WIDE_IN, 2.2))
    names = list(base["controller"]) + list(dict.fromkeys(seeds["run_name"]))
    for ax, col, lab in ((axes[0], "residual_max_deg", "residual max [deg]"),
                         (axes[1], "E_ratio_zv", r"$E / E_{ZV}$")):
        for i, n in enumerate(names):
            if n in set(base["controller"]):
                v = base.loc[base["controller"] == n, col].to_numpy(float)
                c = style.COLORS[style.controller_key(n)]
            else:
                v = seeds.loc[(seeds["run_name"] == n) & (seeds["status"] == "done"),
                              col].to_numpy(float)
                c = _group_color(n, i)
            if v.size:
                ax.bar(i, np.nanmean(v), color=c, alpha=0.6, width=0.7)
                ax.scatter(np.full(v.size, i), v, color=c, s=10, zorder=3, edgecolors="white",
                           linewidths=0.5)
        ax.set_xticks(range(len(names)), names, rotation=30, ha="right", fontsize=6)
        ax.set_ylabel(lab)
    axes[0].set_yscale("log")
    return fig


def plot_failure_gallery(trajs: Sequence[Trajectory], titles: Sequence[str]) -> Figure:
    """One column per flagged failure type: trolley position and swing angle over time."""
    style.apply_style()
    n = max(len(trajs), 1)
    fig, axes = plt.subplots(2, n, figsize=(min(style.FIG_WIDTH_WIDE_IN, 2.4 * n), 2.8),
                             squeeze=False, sharex="col")
    for j, (tr, title) in enumerate(zip(trajs, titles, strict=True)):
        axes[0, j].plot(tr.t, tr.x, color=style.COLORS["rl"], lw=1.0)
        axes[0, j].axhline(tr.params.get("x_target", np.nan), color=style.MUTED, lw=0.6, ls=":")
        axes[1, j].plot(tr.t, np.degrees(tr.theta), color=style.COLORS["rl"], lw=1.0)
        hs = tr.t[tr.hold_mask][0] if tr.hold_mask.any() else None
        for ax in axes[:, j]:
            if hs is not None:
                ax.axvspan(hs, tr.t[-1], color=style.HOLD_SHADE, lw=0)
        axes[0, j].set_title(title, fontsize=7)
        axes[1, j].set_xlabel("t [s]")
    axes[0, 0].set_ylabel("x [m]")
    axes[1, 0].set_ylabel(r"$\theta$ [deg]")
    return fig


def plot_action_distribution(U: dict[str, np.ndarray], U_det: dict[str, np.ndarray],
                             u_ref: np.ndarray | None, dt: float, ncols: int = 3) -> Figure:
    """One panel per policy: u(t) over the stochastic episodes (thin lines, median, 5-95%
    band), the deterministic episode (solid) and the ZV command (``u_ref``, blue)."""
    style.apply_style()
    n = len(U)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(style.FIG_WIDTH_WIDE_IN, 1.8 * nrows),
                             sharex=True, sharey=True, squeeze=False)
    c = style.COLORS["rl"]
    for ax, (name, u) in zip(axes.flat, U.items(), strict=False):
        t = np.arange(u.shape[1]) * dt
        c = style.COLORS[style.controller_key(name)]
        for row in u:
            ax.plot(t, row, color=c, lw=0.3, alpha=0.25)
        with np.errstate(all="ignore"):
            lo, med, hi = np.nanpercentile(u, [5, 50, 95], axis=0)
        ax.fill_between(t, lo, hi, color=c, alpha=0.25, lw=0, label="5-95% (stoch.)")
        ax.plot(t, med, color=c, lw=1.0, ls="--", label="median (stoch.)")
        if name in U_det:
            ax.plot(t, U_det[name], color=style.INK, lw=0.9, label="deterministic")
        if u_ref is not None:
            ax.plot(np.arange(len(u_ref)) * dt, u_ref, color=style.COLORS["zv"], lw=0.9,
                    label="ZV")
        ax.set_title(name, fontsize=7)
        ax.set_ylim(-1.05, 1.05)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("t [s]")
    for ax in axes[:, 0]:
        ax.set_ylabel("u = V / V_max")
    axes.flat[0].legend(fontsize=5, loc="lower right")
    return fig


def plot_action_density(u: np.ndarray, u_ref: np.ndarray | None, dt: float, title: str = "",
                        bins: int = 41) -> Figure:
    """Heatmap of the action distribution over time (all episodes of a group): column k is
    the histogram of u at control step k, normalized per column."""
    style.apply_style()
    fig, ax = plt.subplots(figsize=(style.FIG_WIDTH_IN, 2.2))
    edges = np.linspace(-1.0, 1.0, bins + 1)
    H = np.zeros((bins, u.shape[1]))
    for k in range(u.shape[1]):
        col = u[:, k]
        col = col[np.isfinite(col)]
        if col.size:
            h, _ = np.histogram(np.clip(col, -1, 1), bins=edges)
            H[:, k] = h / col.size
    t_edges = np.arange(u.shape[1] + 1) * dt
    m = ax.pcolormesh(t_edges, edges, H, cmap="Oranges", vmin=0, vmax=max(H.max(), 1e-9),
                      shading="flat")
    if u_ref is not None:
        ax.plot((np.arange(len(u_ref)) + 0.5) * dt, u_ref, color=style.COLORS["zv"], lw=0.9,
                label="ZV")
        ax.legend(fontsize=6, loc="lower right")
    fig.colorbar(m, ax=ax, label="fraction of episodes")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("u = V / V_max")
    if title:
        ax.set_title(title, fontsize=7)
    return fig


def plot_episode_snapshot(traj: Trajectory, ref: Trajectory | None = None,
                          title: str = "") -> Figure:
    """Compact 3-panel view of one episode (x, theta, u) with an optional ZV reference; used
    for TensorBoard images during training."""
    style.apply_style()
    fig, axes = plt.subplots(3, 1, figsize=(4.5, 4.2), sharex=True)
    for tr, c, lab in ((ref, style.COLORS["zv"], "ZV"), (traj, style.COLORS["rl"], "policy")):
        if tr is None:
            continue
        axes[0].plot(tr.t, tr.x, color=c, lw=1.1, label=lab)
        axes[1].plot(tr.t, np.degrees(tr.theta), color=c, lw=1.1)
        axes[2].step(tr.t_ctrl, tr.u, where="post", color=c, lw=1.0)
    hs = traj.t[traj.hold_mask][0] if traj.hold_mask.any() else None
    for ax in axes:
        if hs is not None:
            ax.axvspan(hs, traj.t[-1], color=style.HOLD_SHADE, lw=0)
    axes[0].axhline(traj.params.get("x_target", np.nan), color=style.MUTED, lw=0.6, ls=":")
    axes[0].set_ylabel("x [m]")
    axes[1].set_ylabel(r"$\theta$ [deg]")
    axes[2].set_ylabel("u")
    axes[2].set_ylim(-1.05, 1.05)
    axes[2].set_xlabel("t [s]")
    axes[0].legend(fontsize=6, loc="lower right")
    m = traj.metrics
    res, er = m.get("residual_max_deg", float("nan")), m.get("E_ratio_zv", float("nan"))
    axes[0].set_title(title or (f"success={bool(m.get('success'))}  residual={res:.3f} deg  "
                                f"E/E_ZV={er:.2f}  fail={m.get('failure')}"), fontsize=7)
    return fig


LOSS_KEYS = ("train/loss", "train/value_loss", "train/policy_gradient_loss",
             "train/critic_loss", "train/actor_loss")


def plot_training_progress(progress: pd.DataFrame, evals: pd.DataFrame,
                           zv_residual_deg: float | None = None,
                           tol_deg: float = 0.5) -> Figure:
    """Loss vs env steps (left; PPO: total / value / policy-gradient loss, off-policy: critic /
    actor loss, symlog y) and residual angle vs env steps (right; eval residual of the
    deterministic policy, rolling training residual, ZV and tolerance lines, log y)."""
    style.apply_style()
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(7.0, 2.6))
    x = "time/total_timesteps"
    colors = ("#d9700a", "#1f5fbf", "#17703a", "#6a3d9a", "#c0282d")
    for k, c in zip(LOSS_KEYS, colors, strict=True):
        if k in progress and x in progress and progress[k].notna().any():
            d = progress[[x, k]].dropna()
            a0.plot(d[x], d[k], color=c, lw=1.0, label=k.split("/")[1])
    a0.set_yscale("symlog", linthresh=1.0)
    a0.set_xlabel("env steps")
    a0.set_ylabel("loss")
    a0.set_title("training loss", fontsize=8)
    if a0.lines:
        a0.legend(fontsize=6)
    if "train/residual_max_deg" in progress and x in progress:
        d = progress[[x, "train/residual_max_deg"]].dropna()
        a1.plot(d[x], d["train/residual_max_deg"], color=style.COLORS["rl"], lw=0.8, alpha=0.5,
                label="train (rolling, noisy policy)")
    if len(evals) and "residual_max_deg" in evals:
        a1.plot(evals["timesteps"], evals["residual_max_deg"], color=style.COLORS["rl"], lw=1.3,
                marker="o", ms=2.5, label="eval (deterministic)")
    if zv_residual_deg is not None and np.isfinite(zv_residual_deg):
        a1.axhline(zv_residual_deg, color=style.COLORS["zv"], lw=0.9, label="ZV")
    a1.axhline(tol_deg, color=style.INK, lw=0.7, ls="--", label=r"$\theta_{tol}$")
    a1.set_yscale("log")
    a1.set_xlabel("env steps")
    a1.set_ylabel("residual max [deg]")
    a1.set_title("residual swing after the move (NaN = failed episode)", fontsize=8)
    a1.legend(fontsize=6)
    return fig


def plot_policy_vs_zv(u_stoch: np.ndarray, u_det: np.ndarray, dt_ctrl: float,
                      traj: Trajectory, zv: Trajectory, a_ref: np.ndarray | None,
                      t_ref: np.ndarray | None, impulses: tuple[np.ndarray, np.ndarray] | None,
                      T_d: float, name: str = "policy") -> Figure:
    """Policy (deterministic episode) vs ZV, stacked:
    (1) action u(t): stochastic 5-95% band + median, deterministic, ZV command;
    (2) trolley acceleration xddot(t): policy, ZV measured, ZV reference a_ref, markers at 0
        and T_d/2 (two-pulse check);
    (3) motor current i(t);
    (4) excitation spectrum |X(omega)| vs omega/omega_n (ZV notch at 1), with the ZV shaper
        impulses as an inset (stems).
    """
    from crane_rl.evaluation.spectral import excitation_spectrum

    style.apply_style()
    fig, axes = plt.subplots(4, 1, figsize=(style.FIG_WIDTH_WIDE_IN, 8.0),
                             gridspec_kw={"height_ratios": [1, 1, 1, 1.1]})
    c_p, c_z = style.COLORS["rl"], style.COLORS["zv"]
    # (1) action
    ax = axes[0]
    t = np.arange(u_stoch.shape[1]) * dt_ctrl
    with np.errstate(all="ignore"):
        lo, med, hi = np.nanpercentile(u_stoch, [5, 50, 95], axis=0)
    ax.fill_between(t, lo, hi, color=c_p, alpha=0.25, lw=0, label=f"{name} 5-95% (stoch.)")
    ax.plot(t, med, color=c_p, lw=0.9, ls="--", label=f"{name} median (stoch.)")
    ax.step(t, u_det, where="post", color=style.INK, lw=1.0, label=f"{name} deterministic")
    ax.step(zv.t_ctrl, zv.u, where="post", color=c_z, lw=1.0, label="ZV")
    ax.set_ylabel("u = V / V_max")
    ax.set_ylim(-1.05, 1.05)
    ax.legend(fontsize=6, ncol=4, loc="upper right")
    # (2) acceleration
    ax = axes[1]
    mp, mz = traj.move_mask, zv.move_mask
    ax.plot(zv.t[mz], zv.xddot[mz], color=c_z, lw=0.6, alpha=0.6, label="ZV (measured)")
    if a_ref is not None and t_ref is not None:
        ax.step(t_ref, a_ref, where="post", color=c_z, lw=1.6, label=r"ZV $a_{ref}$")
    ax.plot(traj.t[mp], traj.xddot[mp], color=c_p, lw=0.9, label=name)
    for tm, txt in ((0.0, "0"), (T_d / 2, r"$T_d/2$")):
        ax.axvline(tm, color=style.MUTED, lw=0.8, ls=":")
        ax.annotate(txt, (tm, 1.0), xycoords=("data", "axes fraction"), ha="left", va="top",
                    fontsize=7, color=style.MUTED)
    ax.set_ylabel(r"$\ddot x$ [m/s$^2$]")
    ax.legend(fontsize=6, loc="upper right")
    # (3) current
    ax = axes[2]
    ax.plot(zv.t[mz], zv.i[mz], color=c_z, lw=0.9, label="ZV")
    ax.plot(traj.t[mp], traj.i[mp], color=c_p, lw=0.9, label=name)
    ax.set_ylabel("i [A]")
    ax.set_xlabel("t [s]")
    ax.legend(fontsize=6, loc="upper right")
    for a in axes[:3]:
        a.set_xlim(0, float(traj.params.get("T_move", t[-1] + dt_ctrl)))
    # (4) excitation spectrum
    ax = axes[3]
    ratios = np.linspace(0.3, 3.0, 400)
    w_n = traj.params["omega_n"]
    dt = traj.params["dt_phys"]
    zeta = traj.params.get("zeta", 0.0)
    for tr, c, lab in ((zv, c_z, "ZV (measured)"), (traj, c_p, name)):
        spec = excitation_spectrum(tr.xddot[tr.move_mask], dt, ratios * w_n, zeta)
        ax.plot(ratios, np.maximum(spec, 1e-6), color=c, lw=1.1, label=lab)
    if a_ref is not None:
        spec = excitation_spectrum(a_ref[:-1], float(t_ref[1] - t_ref[0]), ratios * w_n, zeta)
        ax.plot(ratios, np.maximum(spec, 1e-6), color=c_z, lw=0.8, ls="--",
                label=r"ZV $a_{ref}$")
    ax.axvline(1.0, color=style.MUTED, lw=0.8, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\omega / \omega_n$")
    ax.set_ylabel(r"$|X(\omega)|$ [m/s]")
    ax.legend(fontsize=6, loc="lower left")
    if impulses is not None:
        ins = ax.inset_axes([0.74, 0.52, 0.24, 0.42])
        amps, times = impulses
        ins.stem(times, amps, basefmt=" ", linefmt=c_z, markerfmt="o")
        for a_, t_ in zip(amps, times, strict=True):
            ins.annotate(f"{a_:.3f}", (t_, a_), textcoords="offset points", xytext=(3, 2),
                         fontsize=6)
        ins.set_xlim(-0.3, max(times) + 0.6)
        ins.set_ylim(0, 0.7)
        ins.set_title("ZV impulses", fontsize=6)
        ins.tick_params(labelsize=5)
        ins.set_xlabel("t [s]", fontsize=6)
    return fig
