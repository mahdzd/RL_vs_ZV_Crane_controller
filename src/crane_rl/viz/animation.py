"""Cart + pendulum drawing, single and side-by-side animations (GIF via Pillow), env frames.

Geometry is to scale (metres): trolley 0.4 m x 0.2 m, payload circle of radius 0.15 m, cable of
length l. Payload position ``(x + l sin(theta), -l cos(theta))``.
"""

from __future__ import annotations

import math
import shutil
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from matplotlib import animation
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle

from crane_rl.config import EnvConfig, PlantParams
from crane_rl.evaluation.trajectory import Trajectory
from crane_rl.viz import style

TROLLEY_W, TROLLEY_H = 0.4, 0.2  # [m]
PAYLOAD_R = 0.15  # [m]
TRACE_SECONDS = 3.0  # length of the fading payload trace [s]


def scene_params(l: float, rail_min: float, rail_max: float, x_target: float) -> dict[str, float]:
    """Drawing parameters: cable length, rail limits and target [m]."""
    return {"l": float(l), "rail_min": float(rail_min), "rail_max": float(rail_max),
            "x_target": float(x_target)}


def scene_from_trajectory(traj: Trajectory) -> dict[str, float]:
    """Scene parameters from a trajectory's params (falls back to its x range)."""
    p = traj.params
    return scene_params(p.get("l", 6.0), p.get("rail_min", float(np.min(traj.x)) - 1.0),
                        p.get("rail_max", float(np.max(traj.x)) + 1.0),
                        p.get("x_target", float(traj.x[-1])))


def setup_axes(ax: Axes, params: dict[str, float]) -> None:
    """Fixed limits from rail limits and cable length, equal aspect, no ticks clutter."""
    ax.set_xlim(params["rail_min"] - 0.5, params["rail_max"] + 0.5)
    ax.set_ylim(-params["l"] - 0.6, 0.6)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_yticks([])
    ax.tick_params(labelsize=6)
    for side in ("left", "top", "right"):
        ax.spines[side].set_visible(False)


def draw_crane(ax: Axes, x: float, theta: float, params: dict[str, float], *, color: str,
               alpha: float = 1.0) -> dict[str, Any]:
    """Draw rail, trolley, cable, payload and target marker; returns the artists.

    ``x`` trolley position [m], ``theta`` cable angle [rad], ``params`` from :func:`scene_params`.
    """
    l = params["l"]
    rail = Line2D([params["rail_min"], params["rail_max"]], [0.0, 0.0], color=style.MUTED, lw=1.5,
                  zorder=1)
    ax.add_line(rail)
    target = ax.plot([params["x_target"]], [-0.12], marker="^", color=style.INK, ms=5,
                     zorder=1)[0]
    trolley = Rectangle((x - TROLLEY_W / 2, -TROLLEY_H / 2), TROLLEY_W, TROLLEY_H, color=color,
                        alpha=alpha, zorder=3)
    ax.add_patch(trolley)
    px, py = x + l * math.sin(theta), -l * math.cos(theta)
    cable = Line2D([x, px], [0.0, py], color=style.INK, lw=0.8, alpha=alpha, zorder=2)
    ax.add_line(cable)
    payload = Circle((px, py), PAYLOAD_R, color=color, alpha=alpha, zorder=4)
    ax.add_patch(payload)
    return {"rail": rail, "target": target, "trolley": trolley, "cable": cable,
            "payload": payload, "l": l}


def update_crane(artists: dict[str, Any], x: float, theta: float) -> None:
    """Move previously drawn artists to a new state."""
    l = artists["l"]
    px, py = x + l * math.sin(theta), -l * math.cos(theta)
    artists["trolley"].set_x(x - TROLLEY_W / 2)
    artists["cable"].set_data([x, px], [0.0, py])
    artists["payload"].center = (px, py)


def render_frame(state: np.ndarray, plant: PlantParams, cfg: EnvConfig, t: float = 0.0,
                 width_px: int = 480, height_px: int = 400) -> np.ndarray:
    """RGB uint8 frame (H, W, 3) of a crane state on an off-screen Agg canvas."""
    fig = Figure(figsize=(width_px / 100, height_px / 100), dpi=100)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    params = scene_params(plant.l, cfg.failure.rail_min, cfg.failure.rail_max, cfg.task.x_target)
    setup_axes(ax, params)
    draw_crane(ax, float(state[0]), float(state[2]), params, color=style.COLORS["rl"])
    ax.set_title(f"t = {t:5.2f} s", fontsize=8)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[..., :3].copy()


def _frame_indices(t: np.ndarray, fps: float, speed: float) -> np.ndarray:
    times = np.arange(t[0], t[-1] + 1e-9, speed / fps)
    return np.clip(np.searchsorted(t, times), 0, len(t) - 1)


def _payload_xy(traj: Trajectory, l: float) -> tuple[np.ndarray, np.ndarray]:
    return traj.x + l * np.sin(traj.theta), -l * np.cos(traj.theta)


def _writer(out_path: Path, fps: float) -> tuple[Any, Path]:
    if out_path.suffix.lower() == ".mp4":
        if shutil.which("ffmpeg") and animation.FFMpegWriter.isAvailable():
            return animation.FFMpegWriter(fps=fps), out_path
        warnings.warn("ffmpeg not available: writing a GIF instead", stacklevel=3)
        out_path = out_path.with_suffix(".gif")
    return animation.PillowWriter(fps=fps), out_path


class _Panel:
    """One crane panel (+ optional theta strip and control-action strip) driven by a trajectory."""

    def __init__(self, ax: Axes, traj: Trajectory, params: dict[str, float], trace: bool,
                 strip_ax: Axes | None, title: str, action_ax: Axes | None = None) -> None:
        self.traj, self.params = traj, params
        lab = traj.label or "rl"
        self.color = style.color(lab)
        setup_axes(ax, params)
        ax.set_title(title, fontsize=7, loc="left")
        self.artists = draw_crane(ax, traj.x[0], traj.theta[0], params, color=self.color)
        self.text = ax.text(0.99, 0.97, "", transform=ax.transAxes, ha="right", va="top",
                            fontsize=7, color=style.INK)
        self.px, self.py = _payload_xy(traj, params["l"])
        self.trace = None
        if trace:
            self.trace = LineCollection([], linewidths=1.0, zorder=2)
            ax.add_collection(self.trace)
        self.cursors: list[Any] = []
        if strip_ax is not None:
            strip_ax.plot(traj.t, np.degrees(traj.theta), color=self.color, lw=0.8)
            strip_ax.set_ylabel(r"$\theta$ [deg]", fontsize=6)
            strip_ax.tick_params(labelsize=6)
            self.cursors.append(strip_ax.axvline(traj.t[0], color=style.INK, lw=0.8))
        if action_ax is not None:
            # control action = motor terminal voltage V(t) [V] (physics rate, ZOH steps visible)
            action_ax.plot(traj.t, traj.V, color=self.color, lw=0.8)
            action_ax.axhline(0.0, color=style.MUTED, lw=0.5)
            action_ax.set_ylabel("V [V]", fontsize=6)
            action_ax.set_xlabel("t [s]", fontsize=6)
            action_ax.tick_params(labelsize=6)
            self.cursors.append(action_ax.axvline(traj.t[0], color=style.INK, lw=0.8))
        dt = float(np.median(np.diff(traj.t))) if len(traj.t) > 1 else 0.005
        self.n_trace = max(2, int(TRACE_SECONDS / dt))

    def update(self, t_now: float) -> list[Any]:
        tr = self.traj
        k = int(np.clip(np.searchsorted(tr.t, t_now), 0, len(tr.t) - 1))
        update_crane(self.artists, tr.x[k], tr.theta[k])
        phase = "hold" if tr.phase[k] == 1 else "move"
        self.text.set_text(f"t = {tr.t[k]:5.2f} s  [{phase}]")
        out = [self.artists["trolley"], self.artists["cable"], self.artists["payload"], self.text]
        if self.trace is not None:
            k0 = max(0, k - self.n_trace)
            step = max(1, (k - k0) // 120)
            xs, ys = self.px[k0:k + 1:step], self.py[k0:k + 1:step]
            if len(xs) > 1:
                segs = np.stack([np.column_stack([xs[:-1], ys[:-1]]),
                                 np.column_stack([xs[1:], ys[1:]])], axis=1)
                rgba = np.tile(matplotlib.colors.to_rgba(self.color), (len(segs), 1))
                rgba[:, 3] = np.linspace(0.05, 0.6, len(segs))
                self.trace.set_segments(segs)
                self.trace.set_color(rgba)
            out.append(self.trace)
        for cur in self.cursors:
            cur.set_xdata([tr.t[k], tr.t[k]])
            out.append(cur)
        return out


def _title(traj: Trajectory) -> str:
    m = traj.metrics
    lab = traj.label or "episode"
    if m:
        return (f"{lab}: residual {m.get('residual_max_deg', float('nan')):.2f} deg, "
                f"E {m.get('E_noregen_J', float('nan')):.0f} J")
    return lab


def animate_episode(traj: Trajectory, out_path: str | Path, fps: float = 20, speed: float = 1.0,
                    trace: bool = True, dpi: int = 80) -> Path:
    """Animate one trajectory to a GIF (or MP4 if ffmpeg exists). Returns the written path.

    Frames are subsampled from the physics rate to ``fps / speed`` (``speed`` > 1 = faster than
    real time).
    """
    return animate_comparison([traj], out_path, fps=fps, speed=speed, trace=trace, strip=False,
                              dpi=dpi)


def animate_comparison(trajs: Sequence[Trajectory], out_path: str | Path, fps: float = 20,
                       speed: float = 1.0, trace: bool = True, strip: bool = True,
                       dpi: int = 80, action: bool = False, side_by_side: bool = False) -> Path:
    """Up to 3 crane panels stacked vertically (``side_by_side``: in columns), synchronized in
    time, each titled with the controller label, residual and energy; optional theta(t) strip
    and, with ``action``, a control-action strip (motor voltage V(t) [V]), both with a moving
    time cursor."""
    import matplotlib.pyplot as plt

    trajs = list(trajs)[:3]
    if not trajs:
        raise ValueError("need at least one trajectory")
    style.apply_style()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(trajs)
    params = scene_from_trajectory(trajs[0])
    params["l"] = max(scene_from_trajectory(t)["l"] for t in trajs)
    aspect = (params["l"] + 1.2) / (params["rail_max"] - params["rail_min"] + 1.0)
    w = 4.2
    panel_h = w * aspect * 0.8
    rows_per = [panel_h] + ([0.6] if strip else []) + ([0.6] if action else [])
    ratios: list[float] = []
    for _ in range(1 if side_by_side else n):
        ratios += rows_per
    ncol = n if side_by_side else 1
    fig = plt.figure(figsize=(w * ncol, sum(ratios) + 0.2), dpi=dpi, constrained_layout=True)
    gs = fig.add_gridspec(len(ratios), ncol, height_ratios=ratios)
    panels = []
    for i, traj in enumerate(trajs):
        row, col = (0, i) if side_by_side else (len(rows_per) * i, 0)
        ax = fig.add_subplot(gs[row, col])
        sax = fig.add_subplot(gs[row + 1, col]) if strip else None
        aax = fig.add_subplot(gs[row + 1 + int(strip), col]) if action else None
        p = dict(params, l=scene_from_trajectory(traj)["l"])
        panels.append(_Panel(ax, traj, p, trace, sax, _title(traj), aax))
    t_ref = max(trajs, key=lambda tr: tr.t[-1]).t
    idx = _frame_indices(t_ref, fps, speed)
    panels[0].update(float(t_ref[-1]))  # widest text, so the layout fits every frame
    fig.canvas.draw()
    fig.set_layout_engine("none")  # freeze the solved layout: re-solving per frame is slow

    def update(j: int) -> list[Any]:
        t_now = float(t_ref[idx[j]])
        arts: list[Any] = []
        for pnl in panels:
            arts += pnl.update(t_now)
        return arts

    anim = animation.FuncAnimation(fig, update, frames=len(idx), blit=False)
    writer, out_path = _writer(out_path, fps)
    anim.save(str(out_path), writer=writer, dpi=dpi)
    plt.close(fig)
    return out_path
