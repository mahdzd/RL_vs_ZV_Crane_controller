"""Episode trajectory container with .npz + .json persistence."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from crane_rl.utils.io import _jsonable

ARRAY_FIELDS = ("t", "x", "xdot", "theta", "thetadot", "V", "i", "P_el", "E_noregen", "xddot",
                "phase", "t_ctrl", "u", "reward", "sat_i", "sat_v")


@dataclass
class Trajectory:
    """One episode, physics-rate and control-rate signals (SI units).

    Physics rate (move samples at each substep start, then hold samples from the brake instant):
    ``t`` [s], ``x`` [m], ``xdot`` [m/s], ``theta`` [rad], ``thetadot`` [rad/s], ``V`` terminal
    voltage [V], ``i`` [A], ``P_el`` [W], ``E_noregen`` cumulative [J], ``xddot`` [m/s^2],
    ``phase`` (0 = move, 1 = hold).
    Control rate: ``t_ctrl`` [s], ``u`` applied normalized action, ``reward``, ``sat_i`` and
    ``sat_v`` (saturation flags as 0/1).
    ``params``: episode parameters and scalars needed to compute metrics; ``metrics``: results.
    """

    t: np.ndarray
    x: np.ndarray
    xdot: np.ndarray
    theta: np.ndarray
    thetadot: np.ndarray
    V: np.ndarray
    i: np.ndarray
    P_el: np.ndarray
    E_noregen: np.ndarray
    xddot: np.ndarray
    phase: np.ndarray
    t_ctrl: np.ndarray
    u: np.ndarray
    reward: np.ndarray
    sat_i: np.ndarray = field(default_factory=lambda: np.zeros(0))
    sat_v: np.ndarray = field(default_factory=lambda: np.zeros(0))
    params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    label: str = ""

    @property
    def move_mask(self) -> np.ndarray:
        """Boolean mask of move-phase samples."""
        return self.phase == 0

    @property
    def hold_mask(self) -> np.ndarray:
        """Boolean mask of hold-phase samples."""
        return self.phase == 1

    def save(self, path: str | Path) -> None:
        """Save arrays to ``<path>.npz`` and params/metrics/label to ``<path>.json``."""
        path = Path(path).with_suffix("")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path.with_suffix(".npz"), **{k: getattr(self, k) for k in ARRAY_FIELDS})
        meta = {"label": self.label, "params": self.params, "metrics": self.metrics}
        with open(path.with_suffix(".json"), "w", encoding="utf-8") as fh:
            json.dump(_jsonable(meta), fh, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> Trajectory:
        """Load a trajectory saved by :meth:`save` (``path`` with or without extension)."""
        path = Path(path).with_suffix("")
        with np.load(path.with_suffix(".npz")) as data:
            arrays = {k: data[k] for k in ARRAY_FIELDS}
        meta: dict[str, Any] = {}
        if path.with_suffix(".json").exists():
            with open(path.with_suffix(".json"), encoding="utf-8") as fh:
                meta = json.load(fh)
        return cls(**arrays, params=_restore(meta.get("params", {})),
                   metrics=_restore(meta.get("metrics", {})), label=meta.get("label", ""))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Trajectory):
            return NotImplemented
        for f in fields(self):
            a, b = getattr(self, f.name), getattr(other, f.name)
            if isinstance(a, np.ndarray):
                if not np.array_equal(a, b, equal_nan=a.dtype.kind == "f"):
                    return False
            elif _restore(_jsonable(a)) != _restore(_jsonable(b)):
                return False
        return True


def _restore(obj: Any) -> Any:
    """Undo the string encoding of non-finite floats from JSON."""
    if isinstance(obj, dict):
        return {k: _restore(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_restore(v) for v in obj]
    if obj in ("nan", "inf", "-inf"):
        return float(obj)
    return obj
