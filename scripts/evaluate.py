"""Evaluate trained runs (any algorithm) against the unshaped / ZV / ZVD baselines.

Usage:
    python scripts/evaluate.py --runs "runs/*_E1_ppo_full_b12_s*" [--which final|best|both]
        [--eval-config configs/eval/ppo_eval.yaml] [--baselines unshaped zv zvd]
        [--out runs/<ts>_eval_e1] [--results-path results/results.csv] [--no-results]

Quote glob patterns in PowerShell; they are expanded here. Writes ``metrics.csv`` and
``trajectories/`` into the eval dir and appends rows to ``results/results.csv``.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd  # noqa: E402

from crane_rl.evaluation.results import append_results, row_from_metrics  # noqa: E402
from crane_rl.evaluation.rl_eval import (  # noqa: E402
    add_ratios,
    evaluate_baselines,
    evaluate_run,
    expand_runs,
    load_eval_config,
)
from crane_rl.utils.io import make_run_dir, save_json, write_meta  # noqa: E402


def results_rows(df: pd.DataFrame, eval_id: str) -> list[dict]:
    """Rows for ``results/results.csv`` (schema unchanged; extras go into ``notes``)."""
    rows = []
    for _, r in df[df["seed"] >= 0].iterrows():
        rl = bool(r["algo"])
        notes = (f"{r['run_name']}|{r['which']}|reward_hash={r['reward_hash']}|"
                 f"setting={r['setting']}") if rl else (
                     f"baseline|reward_hash={r['reward_hash']}|setting={r['setting']}")
        m = {k: r[k] for k in r.index if pd.notna(r[k]) or k == "success"}
        rows.append(row_from_metrics(
            m, run_id=eval_id, config_hash=r["config_hash"], controller=r["controller"],
            variant=r["variant"], seed=int(r["seed"]),
            train_seed=int(r["train_seed"]) if rl else None,
            episode_return=r.get("episode_return"), notes=notes))
    return rows


def main() -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True, help="run dirs or glob patterns")
    ap.add_argument("--which", choices=["final", "best", "both"], default="both")
    ap.add_argument("--eval-config", default="configs/eval/ppo_eval.yaml")
    ap.add_argument("--baselines", nargs="*", default=["unshaped", "zv", "zvd"])
    ap.add_argument("--out", default=None, help="eval dir (default runs/<ts>_eval)")
    ap.add_argument("--name", default="eval", help="eval dir name suffix if --out is not given")
    ap.add_argument("--results-path", default=None)
    ap.add_argument("--no-results", action="store_true")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", message=".*reference table.*")

    runs = expand_runs(args.runs)
    if not runs:
        raise SystemExit(f"no run dirs match {args.runs}")
    ev = load_eval_config(args.eval_config)
    out = Path(args.out) if args.out else make_run_dir(args.name)
    out.mkdir(parents=True, exist_ok=True)
    tdir = out / "trajectories"
    which = ["final", "best"] if args.which == "both" else [args.which]

    rows, cfgs = [], {}
    for run in runs:
        for w in which:
            if w == "best" and not (run / "best_model.zip").exists():
                continue
            r, cfg = evaluate_run(run, ev, w, tdir)
            rows += r
            from crane_rl.config import config_hash

            cfgs.setdefault(config_hash(cfg), cfg)
        print(f"evaluated {run.name}")
    for cfg in cfgs.values():
        rows += evaluate_baselines(cfg, ev, args.baselines, tdir)
    df = add_ratios(pd.DataFrame(rows))
    df.to_csv(out / "metrics.csv", index=False, lineterminator="\n")
    save_json({"runs": [str(r) for r in runs], "which": which, "eval_config": ev},
              out / "eval_spec.json")
    write_meta(out, ",".join(sorted(cfgs)), {"runs": [r.name for r in runs]})
    if not args.no_results:
        append_results(results_rows(df, out.name), args.results_path)
    nom = df[(df["setting"] == "nominal") & (df["which"].isin(["final", ""]))]
    cols = ["success", "residual_max_deg", "E_ratio_zv", "E_noregen_J", "pos_err_m",
            "v_brake_mps", "zvness"]
    print(nom.groupby(["controller", "variant", "reward_hash"])[cols].mean().round(4)
          .to_string())
    print(f"eval dir: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
