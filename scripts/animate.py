"""Animate a controller (or up to three side by side) to a GIF.

Usage:
    python scripts/animate.py --config configs/env/crane_nominal.yaml --controller zv --out figures/zv.gif
    python scripts/animate.py --config configs/env/crane_nominal.yaml --compare unshaped zv zvd --out figures/compare.gif
    python scripts/animate.py --trajectory runs/<run>/trajectories/zv_seed0.npz --out figures/zv.gif
    python scripts/animate.py --config runs/<run>/env_config.yaml --compare unshaped zv runs/<run>/final_model.zip --out figures/ppo/compare_unshaped_zv_ppo.gif
    python scripts/animate.py --config runs/<run>/env_config.yaml --compare zv runs/<run>/final_model.zip --action --out figures/algos/sac_vs_zv.gif
"""  # noqa: E501

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

from crane_rl.baselines.policies import make_baseline  # noqa: E402
from crane_rl.config import EnvConfig, load_env_config  # noqa: E402
from crane_rl.envs.crane_env import CraneEnv  # noqa: E402
from crane_rl.evaluation.rollout import rollout  # noqa: E402
from crane_rl.evaluation.trajectory import Trajectory  # noqa: E402
from crane_rl.viz.animation import animate_comparison, animate_episode  # noqa: E402

BASELINES = ("unshaped", "zv", "zvd", "zero", "random")


def load_policy(spec: str, cfg: EnvConfig, seed: int = 0) -> Any:
    """Policy from a spec string.

    ``unshaped | zv | zvd | zero | random``, or a trained model: a run dir or a ``.zip``
    (``final_model.zip``, ``best_model.zip``, ``checkpoints/*.zip``); the algorithm is read
    from the run's ``meta.json``. The env config should be the run's own
    (``--config <run>/env_config.yaml``) so the observation matches training.
    """
    if spec in BASELINES:
        return make_baseline(spec, cfg, seed=seed)
    if spec.endswith(".zip") or Path(spec).exists():
        from crane_rl.training.algos import load_model

        return load_model(Path(spec))
    raise ValueError(f"unknown controller {spec!r}; use one of {BASELINES} or a model path")


def spec_label(spec: str) -> str:
    """Plot label: the baseline name, or ``<algo> (<run name>)`` for a model path."""
    if spec in BASELINES:
        return spec
    from crane_rl.training.algos import find_meta, model_path
    from crane_rl.utils.io import load_json

    meta = load_json(find_meta(model_path(Path(spec))))
    return f"{meta['algo']} ({meta.get('run_name', '')} s{meta.get('seed', '')})"


def main() -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/env/crane_nominal.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--controller", default=None, help=f"one of {BASELINES}")
    src.add_argument("--compare", nargs="+", default=None,
                     help="up to 3 controllers (baseline names or model paths)")
    src.add_argument("--model", default=None, help="a trained run dir or model .zip")
    src.add_argument("--trajectory", nargs="+", default=None, help="saved .npz trajectories")
    ap.add_argument("--l", type=float, default=None, help="cable length for the episode [m]")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=20)
    ap.add_argument("--speed", type=float, default=1.0, help=">1 plays faster than real time")
    ap.add_argument("--no-trace", action="store_true")
    ap.add_argument("--dpi", type=int, default=80, help="GIF resolution")
    ap.add_argument("--side-by-side", action="store_true", help="compare in columns, not rows")
    ap.add_argument("--action", action="store_true",
                    help="add a control-action strip (motor voltage V(t)) under each panel")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", message=".*reference table.*")

    if args.trajectory:
        trajs = [Trajectory.load(p) for p in args.trajectory]
    else:
        cfg = load_env_config(args.config, args.set)
        env = CraneEnv(cfg)
        specs = args.compare or [args.model or args.controller or "zv"]
        options = {"params": {"l": args.l}} if args.l else None
        trajs = [rollout(env, load_policy(s, cfg, args.seed), args.seed, options,
                         label=spec_label(s)) for s in specs]
    if len(trajs) == 1:
        out = (animate_comparison(trajs, args.out, fps=args.fps, speed=args.speed,
                                  trace=not args.no_trace, action=True, dpi=args.dpi)
               if args.action else
               animate_episode(trajs[0], args.out, fps=args.fps, speed=args.speed,
                               trace=not args.no_trace, dpi=args.dpi))
    else:
        out = animate_comparison(trajs, args.out, fps=args.fps, speed=args.speed,
                                 trace=not args.no_trace, action=args.action, dpi=args.dpi,
                                 side_by_side=args.side_by_side)
    for tr in trajs:
        m = tr.metrics
        print(f"{tr.label:<10} residual_max {m.get('residual_max_deg', float('nan')):.3f} deg, "
              f"E_noregen {m.get('E_noregen_J', float('nan')):.1f} J")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
