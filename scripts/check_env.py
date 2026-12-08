"""Run the Gymnasium env checker for every observation mode and a random rollout.

Usage:
    python scripts/check_env.py [--config configs/env/crane_nominal.yaml] [--set key=value ...]
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np
from gymnasium.utils.env_checker import check_env

from crane_rl.envs.crane_env import CraneEnv
from crane_rl.envs.observations import observation_names


def main() -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/env/crane_nominal.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    warnings.filterwarnings("ignore", message=".*Box observation space m.*")

    ok = True
    for mode in ("full", "trolley_only", "open_loop"):
        for oracle in (False, True):
            ov = [*args.set, f"obs.mode={mode}", f"obs.oracle={oracle}"]
            env = CraneEnv(args.config, ov)
            tag = f"{mode:<13} oracle={oracle!s:<5}"
            try:
                check_env(env.unwrapped, skip_render_check=True)
            except Exception as exc:  # noqa: BLE001  (report every failure)
                ok = False
                print(f"[FAIL] {tag} {exc}")
                continue
            rng = np.random.default_rng(args.seed)
            obs, _ = env.reset(seed=args.seed)
            steps, ret, term = 0, 0.0, False
            while not term:
                obs, r, term, trunc, info = env.step(rng.uniform(-1, 1, 1).astype(np.float32))
                steps += 1
                ret += r
                term = term or trunc
            m = info["episode_metrics"]
            print(f"[PASS] {tag} obs={observation_names(env.cfg)} | random rollout: "
                  f"{steps} steps, return {ret:.1f}, failure={m['failure']}, "
                  f"E={m['E_noregen_J']:.1f} J")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
