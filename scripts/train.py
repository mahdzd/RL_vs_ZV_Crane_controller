"""Train one RL agent (PPO / SAC / TD3 / DDPG) on the crane env.

Usage:
    python scripts/train.py --config configs/train/ppo_baseline.yaml --seed 0 --run-name e1_full_b12
        [--reward-config configs/reward/shared_v1_tight.yaml]
        [--set ppo.ent_coef=0.005 obs.mode=open_loop] [--total-timesteps 300000]
        [--vec dummy] [--n-envs 2] [--threads 1]

``--set`` keys starting with an env group (plant., motor., sim., task., obs., action., reward.,
failure., randomization.) go to the env/reward config; all others (ppo., sac., eval., n_envs ...)
go to the train config. Creates ``runs/<timestamp>_<run-name>_s<seed>/``.
"""

from __future__ import annotations

import argparse
import warnings

import matplotlib

matplotlib.use("Agg")

from crane_rl.training.config import load_train_config, split_overrides  # noqa: E402


def main() -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/train/ppo_baseline.yaml", help="train config")
    ap.add_argument("--seed", type=int, default=None, help="overrides the train config seed")
    ap.add_argument("--run-name", default=None, help="default: <algo>")
    ap.add_argument("--reward-config", default=None, help="overrides the train config's")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--total-timesteps", type=int, default=None)
    ap.add_argument("--vec", choices=["subproc", "dummy"], default=None)
    ap.add_argument("--n-envs", type=int, default=None)
    ap.add_argument("--threads", type=int, default=1, help="torch threads in the main process")
    ap.add_argument("--runs-root", default=None, help="default: runs/")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", message=".*reference table.*")

    train_ov, env_ov = split_overrides(args.set)
    if args.total_timesteps is not None:
        train_ov.append(f"total_timesteps={args.total_timesteps}")
    if args.vec is not None:
        train_ov.append(f"vec={args.vec}")
    if args.n_envs is not None:
        train_ov.append(f"n_envs={args.n_envs}")
    cfg = load_train_config(args.config, train_ov)

    from crane_rl.training.train_agent import train

    run_dir, status = train(cfg, args.run_name or cfg.algo, args.seed, env_ov,
                            args.reward_config, args.threads, args.runs_root)
    print(f"run dir: {run_dir} ({status})")
    return 0 if status == "done" else 1


if __name__ == "__main__":
    raise SystemExit(main())
