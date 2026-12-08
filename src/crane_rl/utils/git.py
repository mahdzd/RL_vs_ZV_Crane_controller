"""Git helpers."""

from __future__ import annotations

import subprocess
from functools import lru_cache

from crane_rl.utils.io import project_root


@lru_cache(maxsize=1)
def current_commit() -> str:
    """Short hash of HEAD, or ``"nogit"``.

    ``-dirty`` is appended if tracked files changed, ignoring the script output folders
    ``results/`` and ``figures/`` (so a second script run is not marked dirty by the first one's
    appended results).
    """
    root = project_root()
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", ".",
             ":(exclude)results", ":(exclude)figures"],
            cwd=root, capture_output=True, text=True, check=True).stdout
        return commit + ("-dirty" if dirty.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "nogit"
