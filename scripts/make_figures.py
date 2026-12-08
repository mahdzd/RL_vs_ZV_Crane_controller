"""Regenerate every RL report figure from saved runs and eval dirs (never from live training).

Usage:
    python scripts/make_figures.py --eval-dirs "runs/*_eval_ppo" --out figures/ppo
    python scripts/make_figures.py --eval-dirs "runs/*_eval_*" --out figures/algos --compare-algos

Figures (PNG + PDF): learning curves (per group + overlay; with --compare-algos also vs
wall-clock and log-x), main comparison (median seed by residual), energy-residual scatter,
velocity profiles, excitation spectra, failure gallery, off-nominal sensitivity, summary bars,
Q diagnostics (off-policy runs).
"""

from __future__ import annotations

import argparse
import glob
import math
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from crane_rl.config import compute_derived, load_env_config  # noqa: E402
from crane_rl.evaluation.aggregate import (  # noqa: E402
    baseline_table,
    failure_flags,
    load_metrics,
    offnominal_table,
    seed_table,
)
from crane_rl.evaluation.trajectory import Trajectory  # noqa: E402
from crane_rl.utils.io import load_json  # noqa: E402
from crane_rl.viz import rl_plots  # noqa: E402
from crane_rl.viz.plots import (  # noqa: E402
    plot_comparison,
    plot_excitation_spectrum,
    plot_velocity_profiles,
)
from crane_rl.viz.style import save_figure  # noqa: E402


def _expand(patterns: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in patterns:
        out += [Path(h) for h in (sorted(glob.glob(p)) if any(c in p for c in "*?[") else [p])]
    return [d for d in out if (d / "metrics.csv").exists()]


def _save(fig, out: Path, name: str, made: list[str]) -> None:
    save_figure(fig, out / name)
    plt.close(fig)
    made.append(name)


def main() -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval-dirs", nargs="+", required=True)
    ap.add_argument("--out", default="figures/ppo")
    ap.add_argument("--compare-algos", action="store_true")
    ap.add_argument("--which", default="final", choices=["final", "best"])
    args = ap.parse_args()
    warnings.filterwarnings("ignore")

    eval_dirs = _expand(args.eval_dirs)
    if not eval_dirs:
        raise SystemExit("no eval dirs with metrics.csv")
    out = Path(args.out)
    df = load_metrics(eval_dirs)
    run_dirs: dict[str, Path] = {}
    traj_dirs: list[Path] = []
    for d in eval_dirs:
        traj_dirs.append(d / "trajectories")
        if (d / "eval_spec.json").exists():
            for r in load_json(d / "eval_spec.json")["runs"]:
                run_dirs[Path(r).name] = Path(r)

    def find_traj(stem: str) -> Trajectory | None:
        for td in traj_dirs:
            if (td / f"{stem}.npz").exists():
                return Trajectory.load(td / stem)
        return None

    seeds = seed_table(df, "nominal", args.which)
    best = seed_table(df, "nominal", "best")
    base = baseline_table(df)
    made: list[str] = []
    zv = base[base["controller"] == "zv"]
    refs = {"residual_max_deg": float(zv["residual_max_deg"].iloc[0]) if len(zv) else math.nan,
            "success": 1.0, "E_ratio_zv": float(zv["E_ratio_zv"].iloc[0]) if len(zv) else 1.0}

    # 1. learning curves
    logs: dict[str, list[pd.DataFrame]] = {}
    for _, r in seeds.iterrows():
        rd = run_dirs.get(r["run_id"])
        if rd is not None and (rd / "eval" / "eval_log.csv").exists():
            e = pd.read_csv(rd / "eval" / "eval_log.csv")
            e["wall_clock_h"] = e["wall_clock_s"] / 3600
            logs.setdefault(r["run_name"], []).append(e)
    for name, runs in logs.items():
        _save(rl_plots.plot_learning_curves({name: runs}, refs=refs), out,
              f"learning_curves_{name}", made)
    if len(logs) > 1:
        _save(rl_plots.plot_learning_curves(logs, refs=refs, logx=args.compare_algos), out,
              "learning_curves_overlay", made)
    if args.compare_algos and logs:
        _save(rl_plots.plot_learning_curves(logs, x="wall_clock_h", refs=refs), out,
              "learning_curves_wallclock", made)
        _save(rl_plots.plot_q_diagnostics(logs), out, "q_diagnostics", made)

    # 2, 4, 5: median seed per group vs baselines
    done = seeds[seeds["status"] == "done"]
    cfg_hash = df.loc[df["algo"].fillna("") == "", "config_hash"]
    trajs = []
    if len(cfg_hash):
        h = cfg_hash.iloc[0]
        for b in ("unshaped", "zv", "zvd"):
            t = find_traj(f"{h}_{b}_nominal")
            if t is not None:
                t.label = b
                trajs.append(t)
    for name, g in done.groupby("run_name", sort=False):
        g = g.sort_values("residual_max_deg")
        r = g.iloc[(len(g) - 1) // 2]
        t = find_traj(f"{r['run_id']}_{args.which}_{r['algo']}_nominal")
        if t is not None:
            t.label = f"{name} (median seed)"
            trajs.append(t)
    if trajs:
        _save(plot_comparison(trajs), out, "comparison_median_seed", made)
        d = compute_derived(load_env_config(run_dirs[done["run_id"].iloc[0]] / "env_config.yaml")
                            ) if len(done) and done["run_id"].iloc[0] in run_dirs else None
        if d is not None:
            _save(plot_velocity_profiles(trajs, d.T_d), out, "velocity_profiles", made)
        _save(plot_excitation_spectrum(trajs), out, "excitation_spectra", made)

    # 3. energy-residual scatter, 8. summary bars
    if len(done):
        _save(rl_plots.plot_energy_residual_seeds(seeds, base), out, "energy_residual", made)
        _save(rl_plots.plot_summary_bars(seeds, base), out, "summary_bars", made)

    # 6. failure gallery
    flags = failure_flags(seeds, best, run_dirs)
    gal, titles = [], []
    for flag, g in flags.groupby("flag", sort=False):
        r = g.iloc[0]
        row = seeds[seeds["run_id"] == r["run_id"]]
        algo = row["algo"].iloc[0] if len(row) else ""
        t = find_traj(f"{r['run_id']}_{args.which}_{algo}_nominal")
        if t is not None:
            gal.append(t)
            titles.append(f"{flag}: {r['run_name']} s{r['train_seed']}")
    if gal:
        _save(rl_plots.plot_failure_gallery(gal, titles), out, "failure_gallery", made)

    # 7. off-nominal
    off = offnominal_table(df, args.which)
    if len(off):
        _save(rl_plots.plot_offnominal(off), out, "offnominal", made)
    print(f"{len(made)} figures in {out}: " + ", ".join(made))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
