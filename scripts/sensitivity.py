"""Sensitivity sweep: residual vs plant frequency ratio for shapers designed at nominal.

For omega/omega_design in [0.6, 1.4] the cable length is set to l = g / omega^2 via
``reset(options={"params": {"l": ...}})``; unshaped, ZV and ZVD (designed at the nominal
frequency) run through the env. Saves a CSV and figures to a run directory (and the figures to
``figures/``), appends rows to ``results/results.csv``, and overlays the analytical
``residual_vibration_ratio`` curves scaled by the env-measured unshaped residual.

The default config is the ZVD-matched horizon so that no shaped reference is time-compressed
. Pass ``--config configs/env/crane_nominal.yaml`` for the
ZV-matched horizon.

Usage:
    python scripts/sensitivity.py --config configs/env/crane_zvd_matched.yaml \
        --eval-config configs/eval/sensitivity.yaml
"""

from __future__ import annotations

import argparse
import math
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from crane_rl.baselines.policies import ShaperPolicy  # noqa: E402
from crane_rl.baselines.shapers import make_shaper, residual_vibration_ratio  # noqa: E402
from crane_rl.config import config_hash, load_env_config, save_config  # noqa: E402
from crane_rl.envs.crane_env import CraneEnv  # noqa: E402
from crane_rl.envs.randomization import evaluation_grid  # noqa: E402
from crane_rl.evaluation.results import append_results, result_row_from_trajectory  # noqa: E402
from crane_rl.evaluation.rollout import rollout  # noqa: E402
from crane_rl.utils.io import (  # noqa: E402
    make_run_dir,
    markdown_table,
    project_root,
    write_meta,
)
from crane_rl.viz.plots import plot_sensitivity  # noqa: E402
from crane_rl.viz.style import save_figure  # noqa: E402


def main() -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/env/crane_zvd_matched.yaml")
    ap.add_argument("--eval-config", default="configs/eval/sensitivity.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--figures-dir", default=str(project_root() / "figures"),
                    help="where to also save report figures ('' to skip)")
    ap.add_argument("--no-results", action="store_true", help="do not append to results.csv")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", message=".*reference table.*")

    cfg = load_env_config(args.config, args.set)
    with open(args.eval_config, encoding="utf-8") as fh:
        ecfg = yaml.safe_load(fh)
    orr = ecfg["omega_ratio"]
    controllers = ecfg.get("controllers", ["unshaped", "zv", "zvd"])
    seeds = ecfg.get("seeds", [0])
    grid = [g for g in evaluation_grid(cfg, orr["low"], orr["high"], int(orr["n"]))
            if "omega_ratio" in g]

    run_dir = make_run_dir("sensitivity")
    save_config(cfg, run_dir / "config.yaml")
    h = config_hash(cfg)
    write_meta(run_dir, h, {"eval_config": ecfg})
    variant = Path(args.config).stem.replace("crane_", "") + "_sensitivity"

    env = CraneEnv(cfg)
    rows, results = [], []
    for name in controllers:
        for g in grid:
            for seed in seeds:
                pol = ShaperPolicy(cfg, name)
                traj = rollout(env, pol, seed, {"params": {"l": g["l"]}}, label=name)
                m = traj.metrics
                rows.append({"controller": name, "seed": seed, "omega_ratio": g["omega_ratio"],
                             "l_m": g["l"], "residual_max_deg": m["residual_max_deg"],
                             "residual_amp_lin_deg": m["residual_amp_lin_deg"],
                             "E_noregen_J": m["E_noregen_J"], "success": m["success"],
                             "time_scale": pol.reference.time_scale})
                results.append(result_row_from_trajectory(
                    traj, run_id=run_dir.name, config_hash=h, controller=name,
                    variant=variant, seed=seed))
    df = pd.DataFrame(rows)
    df.to_csv(run_dir / "metrics.csv", index=False, lineterminator="\n")
    if not args.no_results:
        append_results(results)

    # analytical overlay: V_shaper(omega) x env-measured unshaped residual (interpolated)
    p = cfg.plant
    w_design = math.sqrt(p.g / p.l)
    fine = np.linspace(orr["low"], orr["high"], int(ecfg.get("analytical_points", 401)))
    analytical = {}
    if "unshaped" in controllers:
        un = df[df.controller == "unshaped"].groupby("omega_ratio")["residual_max_deg"].mean()
        base = np.interp(fine, un.index.to_numpy(), un.to_numpy())
        for name in controllers:
            if name == "unshaped":
                continue
            sh = make_shaper(name, w_design, p.zeta)
            V = np.array([residual_vibration_ratio(sh, r * w_design, p.zeta) for r in fine])
            analytical[name] = (fine, V * base)
    fig = plot_sensitivity(df, analytical, theta_tol_deg=cfg.task.tol_residual_deg)
    stems = [run_dir / "figures" / "sensitivity"]
    if args.figures_dir:
        stems.append(Path(args.figures_dir) / f"sensitivity_{variant.replace('_sensitivity', '')}")
    for stem in stems:
        save_figure(fig, stem)

    table = df.groupby(["omega_ratio", "controller"])["residual_max_deg"].mean().unstack()
    print(f"run dir: {run_dir}")
    print("\nresidual_max_deg (env) vs omega/omega_design:")
    print(markdown_table(table[[c for c in controllers if c in table]]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
