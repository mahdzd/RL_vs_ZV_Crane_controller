"""One consistent matplotlib style for report figures (IEEE two-column friendly).

Controller colors are fixed everywhere (validated for colorblind separation and >= 3:1 contrast
on white with the dataviz palette validator; grey is intentionally neutral for the unshaped
reference). Line styles are fixed too, so figures read in black and white.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure

COLORS = {
    "unshaped": "#6b6b6b",
    "zv": "#1f5fbf",
    "zvd": "#17703a",
    "rl": "#d9700a",
    "rl2": "#8a4200",
    "sac": "#6a3d9a",
    "td3": "#c0282d",
    "ddpg": "#7a4b2a",
    "zero": "#9e9e9e",
    "random": "#9e9e9e",
}
LINESTYLES = {
    "unshaped": (0, (1, 1.5)),  # dotted
    "zv": "-",
    "zvd": (0, (5, 2)),  # dashed
    "rl": (0, (5, 1.5, 1, 1.5)),  # dash-dot
    "rl2": (0, (8, 2, 1, 2, 1, 2)),
    "sac": (0, (3, 1)),
    "td3": (0, (6, 1.5, 1.5, 1.5)),
    "ddpg": (0, (1, 1)),
    "zero": (0, (2, 2)),
    "random": (0, (2, 2)),
}
MARKERS = {"unshaped": "o", "zv": "s", "zvd": "^", "rl": "D", "rl2": "v", "sac": "P",
           "td3": "X", "ddpg": "h"}
INK = "#222222"
MUTED = "#666666"
GRID = "#e3e3e3"
HOLD_SHADE = "#efefef"
FIG_WIDTH_IN = 3.5  # IEEE single column
FIG_WIDTH_WIDE_IN = 7.16  # IEEE double column


def controller_key(label: str) -> str:
    """Map a trajectory label (e.g. ``zv_seed0``, ``ppo_lstm``) to a style key."""
    lab = label.lower()
    for key in ("unshaped", "zvd", "zv", "zero", "random"):
        if lab.startswith(key):
            return key
    for key in ("sac", "td3", "ddpg"):  # algorithm colors (PPO = "rl", orange)
        if key in lab:
            return key
    if "lstm" in lab:
        return "rl2"
    if "ppo" in lab:
        return "rl"
    return "rl2" if lab.endswith("2") else "rl"


def color(label: str) -> str:
    """Fixed color for a controller label."""
    return COLORS[controller_key(label)]


def linestyle(label: str) -> str | tuple:
    """Fixed line style for a controller label."""
    return LINESTYLES[controller_key(label)]


def apply_style() -> None:
    """Set rcParams: 8-9 pt fonts at 3.5 in width, light grid, thin lines, tight layout."""
    mpl.rcParams.update({
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "lines.linewidth": 1.4,
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "figure.autolayout": False,
        "figure.constrained_layout.use": True,
        "pdf.fonttype": 42,
    })


def save_figure(fig: Figure, path_stem: str | Path) -> list[Path]:
    """Save ``fig`` as ``<stem>.png`` (200 dpi) and ``<stem>.pdf``; returns the paths."""
    stem = Path(path_stem).with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)
    out = [stem.with_suffix(".png"), stem.with_suffix(".pdf")]
    fig.savefig(out[0], dpi=200)
    fig.savefig(out[1])
    return out
