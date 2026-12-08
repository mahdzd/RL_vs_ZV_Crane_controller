"""Build the E_ZV(l) reference table used for the RL energy budget.

Runs the ZV baseline designed at each cable length (oracle shaper) through the env at the
nominal T_move, for 25 lengths from 0.6 l_low to 1.4 l_high of the randomization range, and
writes ``configs/references/zv_reference_<reference_hash>.csv`` (commit it).

Usage:
    python scripts/build_references.py --config configs/env/crane_randomized.yaml
"""

from __future__ import annotations

import argparse
import warnings

from crane_rl.config import load_env_config
from crane_rl.evaluation.references import (
    build_zv_reference,
    clear_caches,
    default_l_grid,
    reference_hash,
    save_reference_table,
)
from crane_rl.utils.io import markdown_table


def main() -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/env/crane_randomized.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--n", type=int, default=25, help="number of cable lengths")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", message=".*reference table.*")

    cfg = load_env_config(args.config, args.set)
    grid = default_l_grid(cfg, args.n)
    df = build_zv_reference(cfg, grid)
    path = save_reference_table(cfg, df)
    clear_caches()
    print(f"reference hash {reference_hash(cfg)} -> {path}")
    print(markdown_table(df.set_index("l")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
