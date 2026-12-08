"""Run the unshaped / ZV / ZVD baselines through the env, save trajectories, metrics, figures.

Creates ``runs/<timestamp>_baselines/`` (config.yaml, meta.json, metrics.csv, trajectories/,
figures/), appends one row per episode to ``results/results.csv`` and prints a Markdown table.

Usage:
    python scripts/run_baselines.py --config configs/env/crane_nominal.yaml --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd  # noqa: E402

from crane_rl.baselines.policies import ShaperPolicy  # noqa: E402
from crane_rl.config import compute_derived, config_hash, load_env_config, save_config  # noqa: E402
from crane_rl.envs.crane_env import CraneEnv  # noqa: E402
from crane_rl.evaluation.results import append_results, result_row_from_trajectory  # noqa: E402
from crane_rl.evaluation.rollout import rollout  # noqa: E402
from crane_rl.utils.io import (  # noqa: E402
    make_run_dir,
    markdown_table,
    project_root,
    write_meta,
)
from crane_rl.viz.plots import (  # noqa: E402
    plot_comparison,
    plot_energy_residual,
    plot_excitation_spectrum,
    plot_velocity_profiles,
)
from crane_rl.viz.style import save_figure  # noqa: E402

TABLE_COLS = ["residual_max_deg", "residual_amp_lin_deg", "E_noregen_J", "E_fullregen_J",
              "peak_current_A", "pos_err_m", "v_brake_mps", "success", "zv_excitation",
              "episode_return", "time_scale"]


def main() -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/env/crane_nominal.yaml")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--controllers", nargs="+", default=["unshaped", "zv", "zvd"])
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--results-path", default=None, help="default: results/results.csv")
    ap.add_argument("--runs-root", default=None, help="default: runs/")
    ap.add_argument("--figures-dir", default=str(project_root() / "figures"),
                    help="where to also save report figures ('' to skip)")
    ap.add_argument("--no-results", action="store_true")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", message=".*reference table.*")

    cfg = load_env_config(args.config, args.set)
    h = config_hash(cfg)
    variant = Path(args.config).stem.replace("crane_", "")
    run_dir = make_run_dir("baselines", args.runs_root)
    save_config(cfg, run_dir / "config.yaml")
    write_meta(run_dir, h, {"controllers": args.controllers, "seeds": args.seeds})

    env = CraneEnv(cfg)
    rows, results, first = [], [], {}
    for name in args.controllers:
        for seed in args.seeds:
            pol = ShaperPolicy(cfg, name)
            traj = rollout(env, pol, seed, label=name)
            traj.save(run_dir / "trajectories" / f"{name}_seed{seed}")
            row = {"controller": name, "seed": seed}
            row.update({k: v for k, v in traj.metrics.items() if k != "params"})
            row["time_scale"] = pol.reference.time_scale
            rows.append(row)
            results.append(result_row_from_trajectory(
                traj, run_id=run_dir.name, config_hash=h, controller=name, variant=variant,
                seed=seed, notes=f"base-profile time_scale={pol.reference.time_scale:.4f}"))
            first.setdefault(name, (traj, pol.reference))
    df = pd.DataFrame(rows)
    df.to_csv(run_dir / "metrics.csv", index=False, lineterminator="\n")
    if not args.no_results:
        append_results(results, args.results_path)

    trajs = [first[n][0] for n in args.controllers]
    refs = [first[n][1] for n in args.controllers]
    d = compute_derived(cfg)
    figs = {
        "comparison": plot_comparison(trajs, refs),
        "velocity_profiles": plot_velocity_profiles(trajs, d.T_d),
        "excitation_spectrum": plot_excitation_spectrum(trajs),
        "energy_residual": plot_energy_residual(df, trajs[0].params.get("E_budget")),
    }
    for fname, fig in figs.items():
        save_figure(fig, run_dir / "figures" / fname)
        if args.figures_dir:
            save_figure(fig, Path(args.figures_dir) / f"baselines_{variant}_{fname}")

    summary = df.groupby("controller", sort=False)[TABLE_COLS].mean(numeric_only=False)
    summary["success"] = df.groupby("controller", sort=False)["success"].mean()
    print(f"run dir: {run_dir}")
    print(f"config: {args.config} (hash {h}), T_move = {d.T_move:.2f} s, "
          f"seeds {args.seeds}, E_budget = {trajs[0].params.get('E_budget', float('nan')):.1f} J")
    print(markdown_table(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
