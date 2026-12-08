"""Run directories and saving helpers."""

from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np


def project_root() -> Path:
    """Repository root (directory containing ``pyproject.toml``), else the current directory."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists() and (parent / "configs").is_dir():
            return parent
    return Path.cwd()


RUNS_DIR_ENV = "CRANE_RL_RUNS_DIR"


def runs_root() -> Path:
    """Folder for run outputs: ``$CRANE_RL_RUNS_DIR`` if set (e.g. outside OneDrive, so the
    heavy training outputs are not synced), else ``<repo>/runs``."""
    env = os.environ.get(RUNS_DIR_ENV)
    return Path(env).expanduser() if env else project_root() / "runs"


def make_run_dir(name: str, root: str | Path | None = None) -> Path:
    """Create ``<runs_root>/<YYYYmmdd-HHMMSS>_<name>/`` (suffix ``-2``, ``-3`` on collision)."""
    base = Path(root) if root is not None else runs_root()
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = base / f"{stamp}_{name}"
    k = 2
    while path.exists():
        path = base / f"{stamp}_{name}-{k}"
        k += 1
    path.mkdir(parents=True)
    return path


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if np.isfinite(f) else str(f)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(data: dict[str, Any], path: str | Path) -> None:
    """Write ``data`` as pretty JSON (NumPy types converted, non-finite floats as strings)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_jsonable(data), fh, indent=2)


def load_json(path: str | Path) -> dict[str, Any]:
    """Read JSON written by :func:`save_json`."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def package_versions() -> dict[str, str]:
    """Versions of the main dependencies (missing packages omitted)."""
    from importlib import metadata

    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for pkg in ("numpy", "scipy", "gymnasium", "matplotlib", "pandas", "stable-baselines3",
                "sb3-contrib", "torch", "crane-rl"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return out


def write_meta(run_dir: Path, cfg_hash: str, extra: dict[str, Any] | None = None) -> None:
    """Write ``meta.json`` (git commit, config hash, command line, versions)."""
    from crane_rl.utils.git import current_commit

    meta = {
        "git_commit": current_commit(),
        "config_hash": cfg_hash,
        "command": " ".join(sys.argv),
        "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
        "versions": package_versions(),
    }
    meta.update(extra or {})
    save_json(meta, run_dir / "meta.json")


def markdown_table(df: Any, floatfmt: str = ".3f") -> str:
    """Render a pandas DataFrame as a GitHub Markdown table (index included if named)."""
    import pandas as pd

    d = df.reset_index() if (df.index.name or any(df.index.names)) else df
    cols = [str(c) for c in d.columns]

    def fmt(v: Any) -> str:
        if isinstance(v, (float, np.floating)):
            return format(float(v), floatfmt)
        return "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)

    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines)
