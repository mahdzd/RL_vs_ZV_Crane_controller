"""Measure env steps per second (random actions, single core).

Usage:
    python scripts/benchmark_env.py [--config configs/env/crane_nominal.yaml] [--episodes 20]
"""

from __future__ import annotations

import argparse
import time
import warnings

import numpy as np

from crane_rl.envs.crane_env import CraneEnv

TARGET_STEPS_PER_S = 2000.0


def main() -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/env/crane_nominal.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--action-scale", type=float, default=1.0,
                    help="random actions ~ U(-s, s); s = 0.1 gives full-length episodes")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")

    env = CraneEnv(args.config, args.set)
    rng = np.random.default_rng(args.seed)
    env.reset(seed=args.seed)  # warm-up (reference energy lookup)
    steps = 0
    t0 = time.perf_counter()
    for ep in range(args.episodes):
        env.reset(seed=args.seed + ep)
        s = args.action_scale
        actions = rng.uniform(-s, s, (env.n_move, 1)).astype(np.float32)
        for a in actions:
            _, _, term, trunc, _ = env.step(a)
            steps += 1
            if term or trunc:
                break
    dt = time.perf_counter() - t0
    rate = steps / dt
    print(f"{args.episodes} episodes, {steps} steps in {dt:.3f} s -> {rate:,.0f} env steps/s "
          f"({rate * env.n_sub:,.0f} physics substeps/s), incl. hold phase + metrics per episode")
    print(f"[{'PASS' if rate >= TARGET_STEPS_PER_S else 'WARN'}] target {TARGET_STEPS_PER_S:,.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
