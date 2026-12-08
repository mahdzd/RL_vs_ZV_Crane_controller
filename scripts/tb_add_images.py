"""Add the "training progress" image (loss + residual angle over training) to finished runs.

New runs log it automatically at every evaluation (TensorBoard Images tab, ``eval/progress``).
This script back-fills it for runs trained before that existed, from their saved
``progress.csv`` and ``eval/eval_log.csv`` (one image per evaluation step, plus the final
policy's episode vs ZV as ``eval/episode``).

Usage:
    python scripts/tb_add_images.py --runs "runs/*_ppo_v2_500k_s0"
"""

from __future__ import annotations

import argparse
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from crane_rl.baselines.policies import ShaperPolicy  # noqa: E402
from crane_rl.config import load_env_config  # noqa: E402
from crane_rl.envs.crane_env import CraneEnv  # noqa: E402
from crane_rl.evaluation.rl_eval import expand_runs  # noqa: E402
from crane_rl.evaluation.rollout import rollout  # noqa: E402
from crane_rl.training.algos import load_model  # noqa: E402
from crane_rl.viz.rl_plots import plot_episode_snapshot, plot_training_progress  # noqa: E402


def main() -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    from torch.utils.tensorboard import SummaryWriter

    for run in expand_runs(args.runs):
        prog_p, ev_p = run / "progress.csv", run / "eval" / "eval_log.csv"
        if not (prog_p.exists() and ev_p.exists()):
            print(f"skip {run.name}: no progress.csv / eval_log.csv")
            continue
        prog, ev = pd.read_csv(prog_p), pd.read_csv(ev_p)
        cfg = load_env_config(run / "env_config.yaml")
        env = CraneEnv(cfg, record=True)
        zv = rollout(env, ShaperPolicy(cfg, "zv"), 10_000, label="zv")
        zv_res = zv.metrics["residual_max_deg"]
        w = SummaryWriter(str(run / "tb"))
        for _, r in ev.iterrows():
            t = int(r["timesteps"])
            fig = plot_training_progress(prog[prog["time/total_timesteps"] <= t],
                                         ev[ev["timesteps"] <= t], zv_res,
                                         cfg.task.tol_residual_deg)
            w.add_figure("eval/progress", fig, global_step=t, close=True)
            plt.close(fig)
        if (run / "final_model.zip").exists():
            tr = rollout(env, load_model(run), 10_000, label="policy")
            fig = plot_episode_snapshot(tr, zv)
            w.add_figure("eval/episode", fig, global_step=int(ev["timesteps"].iloc[-1]),
                         close=True)
            plt.close(fig)
        w.close()
        print(f"{run.name}: {len(ev)} progress images written to {run / 'tb'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
