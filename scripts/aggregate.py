"""Across-seed tables, verdicts and failure flags from eval dirs.

Usage:
    python scripts/aggregate.py --eval-dirs "runs/*_eval_*" --out results/ppo_summary
        [--matrix "runs/matrix_*.json"] [--reference E1_ppo_full_b12]

Writes ``<out>.md`` / ``<out>.csv`` (main, per-seed, stochastic, off-nominal tables, verdicts,
pairwise CIs vs the reference group) and ``<out_dir>/<stem>_failures.md``. Never hand-edit
the outputs; rerun this command.
"""

from __future__ import annotations

import argparse
import glob
import math
import sys
from pathlib import Path

import pandas as pd

from crane_rl.evaluation.aggregate import (
    baseline_table,
    bootstrap_diff_ci,
    failure_flags,
    group_summary,
    load_metrics,
    offnominal_table,
    seed_table,
    steps_to_first_success,
)
from crane_rl.evaluation.rl_eval import load_eval_config
from crane_rl.evaluation.verdict import VerdictThresholds, compute_verdict, verdict_text
from crane_rl.utils.io import load_json, markdown_table

SHOW = ("success", "residual_max_deg", "residual_rms_deg", "E_noregen_J", "E_ratio_zv",
        "E_fullregen_J", "peak_current_A", "sat_frac_i", "settling_time_s", "zvness",
        "pulse_split_s")


def _expand(patterns: list[str]) -> list[Path]:
    out = []
    for p in patterns:
        out += [Path(h) for h in (sorted(glob.glob(p)) if any(c in p for c in "*?[") else [p])]
    return out


def _pm(m: float, s: float, fmt: str = ".3f") -> str:
    if not math.isfinite(m):
        return "nan"
    return f"{m:{fmt}} ± {s:{fmt}}" if math.isfinite(s) else f"{m:{fmt}}"


def main_table(summary: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """Rows: baselines, then RL groups as mean ± std (n_success_seeds / n_seeds)."""
    rows = []
    for _, b in base.iterrows():
        r = {"controller": b["controller"], "variant": b["variant"], "seeds": "-"}
        r.update({c: f"{b[c]:.3f}" for c in SHOW if c in b})
        rows.append(r)
    for _, g in summary.iterrows():
        r = {"controller": g["run_name"], "variant": g["variant"],
             "seeds": f"{g['n_success_seeds']}/{g['n_seeds']} succ"
                      + (f", {g['n_crashed']} crashed" if g["n_crashed"] else "")}
        for c in SHOW:
            if f"{c}_mean" in g:
                r[c] = _pm(g[f"{c}_mean"], g[f"{c}_std"])
        for c in ("residual_max_deg", "E_ratio_zv"):
            r[f"{c} 95% CI"] = f"[{g[f'{c}_ci_lo']:.3f}, {g[f'{c}_ci_hi']:.3f}]"
        r["env_steps"] = f"{g.get('env_steps', math.nan):,.0f}"
        r["wall_clock_h"] = f"{g.get('wall_clock_h', math.nan):.2f}"
        r["steps_to_first_success"] = (f"{g['steps_to_first_success']:,.0f}"
                                       if math.isfinite(g.get("steps_to_first_success",
                                                              math.nan)) else "never")
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval-dirs", nargs="+", required=True)
    ap.add_argument("--out", default="results/ppo_summary")
    ap.add_argument("--matrix", nargs="*", default=[], help="runs/matrix_*.json files")
    ap.add_argument("--eval-config", default="configs/eval/ppo_eval.yaml")
    ap.add_argument("--reference", default=None,
                    help="run_name of the reference group for pairwise CIs (e.g. E1_...)")
    ap.add_argument("--which", default="final", choices=["final", "best"])
    args = ap.parse_args()

    eval_dirs = [d for d in _expand(args.eval_dirs) if (d / "metrics.csv").exists()]
    if not eval_dirs:
        raise SystemExit("no eval dirs with metrics.csv")
    df = load_metrics(eval_dirs)
    run_dirs: dict[str, Path] = {}
    for d in eval_dirs:
        spec = d / "eval_spec.json"
        if spec.exists():
            for r in load_json(spec)["runs"]:
                run_dirs[Path(r).name] = Path(r)
    th = VerdictThresholds.from_dict(load_eval_config(args.eval_config).get("verdict"))

    seeds = seed_table(df, "nominal", args.which)
    best = seed_table(df, "nominal", "best")
    seeds["steps_to_first_success"] = [steps_to_first_success(run_dirs[r])
                                       if r in run_dirs else math.nan for r in seeds["run_id"]]
    summary = group_summary(seeds)
    s2f = seeds.groupby("run_name")["steps_to_first_success"].median()
    summary["steps_to_first_success"] = summary["run_name"].map(s2f)
    base = baseline_table(df)
    stoch = seed_table(df, "stochastic", args.which)
    off = offnominal_table(df, args.which)
    flags = failure_flags(seeds, best, run_dirs)

    launched_missing = []
    for mp in _expand(args.matrix):
        for j in load_json(mp)["jobs"]:
            rd = j.get("run_dir")
            if rd is None or Path(rd).name not in set(seeds["run_id"]):
                launched_missing.append(f"{j['id']} seed {j['seed']}: status {j['status']}, "
                                        f"run dir {rd or '-'} (not in these eval dirs)")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = "python " + " ".join(Path(a).as_posix() if i == 0 else a
                               for i, a in enumerate(sys.argv))
    lines = [f"# RL vs input shaping: summary ({args.which} models)", "",
             f"Generated by `{cmd}` from {len(eval_dirs)} eval dir(s): "
             + ", ".join(f"`{d.name}`" for d in eval_dirs) + ". Do not edit by hand.", "",
             "## Main table (nominal, deterministic)", "",
             "Mean ± std over training seeds (RL), 95% bootstrap CI over seeds "
             "(10,000 resamples); with 3-5 seeds the CIs are wide. Returns are not compared "
             "(they depend on the reward weights).", "",
             markdown_table(main_table(summary, base)), "", "## Verdicts", "",
             f"Thresholds (pre-registered, `{args.eval_config}`): {th}", ""]
    verdicts = {}
    for name, g in seeds.groupby("run_name", sort=False):
        v = compute_verdict(g, th)
        verdicts[name] = v
        lines += [verdict_text(name, v), ""]
    if args.reference and args.reference in set(seeds["run_name"]):
        ref = seeds[(seeds["run_name"] == args.reference) & (seeds["status"] == "done")]
        rows = []
        for name, g in seeds[seeds["status"] == "done"].groupby("run_name", sort=False):
            if name == args.reference:
                continue
            for c in ("residual_max_deg", "E_ratio_zv"):
                d, lo, hi = bootstrap_diff_ci(g[c].to_numpy(float), ref[c].to_numpy(float))
                rows.append({"group": name, "metric": c, "diff_vs_ref": d, "ci_lo": lo,
                             "ci_hi": hi, "ci_contains_0": bool(lo <= 0 <= hi)
                             if math.isfinite(lo) else True})
        lines += [f"## Pairwise differences vs `{args.reference}` (exploratory)", "",
                  "Difference of means over seeds with a 95% bootstrap CI. Differences whose "
                  "CI contains 0 are not claimed.", "",
                  markdown_table(pd.DataFrame(rows)), ""]
    cols = ["run_name", "train_seed", "status", *[c for c in (*SHOW, "pos_err_m",
            "v_brake_mps", "pulse_split_err_s", "steps_to_first_success") if c in seeds]]
    lines += ["## Per-seed table (every launched and evaluated seed)", "",
              markdown_table(seeds[cols]), ""]
    if launched_missing:
        lines += ["Launched runs missing from these eval dirs:", ""]
        lines += [f"- {m}" for m in launched_missing] + [""]
    if len(stoch):
        sc = ["run_name", "train_seed", "success", "residual_max_deg", "E_ratio_zv"]
        lines += ["## Stochastic policy (mean over 20 episodes per seed)", "",
                  "SAC/PPO sample from the policy; TD3/DDPG add N(0, 0.1^2) action noise.", "",
                  markdown_table(stoch[[c for c in sc if c in stoch]]), ""]
    if len(off):
        piv = off.pivot_table(index="group", columns="omega_ratio", values="mean")
        lines += ["## Off-nominal residual (deg) vs omega / omega_design (mean over seeds)", "",
                  markdown_table(piv.reset_index()), ""]
    out.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    seeds.to_csv(out.with_suffix(".csv"), index=False, lineterminator="\n")
    summary.to_csv(out.parent / f"{out.stem}_groups.csv", index=False, lineterminator="\n")
    off.to_csv(out.parent / f"{out.stem}_offnominal.csv", index=False, lineterminator="\n")

    fl = [f"# Failure and reward-hacking flags ({args.which} models)", "",
          f"Generated by `{cmd}`. Flags: crashed, arrives_swinging, creep_no_go (|pos_err| > "
          "10 tol), budget_cheat (success with E/E_ZV > budget), bang_bang (sat_frac_i > 0.2), "
          "seed_collapse (final residual > 2x best), training_failures (rolling failure rate "
          "> 0.5 at some point), q_overestimation, warmup_failures.", ""]
    if len(flags):
        flags["trajectory"] = [f"trajectories/{r}_{args.which}_*_nominal.npz"
                               for r in flags["run_id"]]
        fl += [markdown_table(flags), ""]
    else:
        fl += ["No flags raised.", ""]
    (out.parent / f"{out.stem}_failures.md").write_text("\n".join(fl), encoding="utf-8")
    print("\n".join(lines[:12 + len(base) + len(summary)]))
    for name, v in verdicts.items():
        print(verdict_text(name, v))
    print(f"wrote {out.with_suffix('.md')} and {out.parent / (out.stem + '_failures.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
