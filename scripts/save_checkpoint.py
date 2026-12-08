"""Save a trained run as a committed checkpoint and log its results.

Copies the model(s), resolved configs, meta and evaluation logs of a run into
``checkpoints/<run-id>/``, adds a row to ``checkpoints/README.md`` (human-readable) and to
``results/checkpoint_log.csv`` (machine-readable). If a ``test_policies.py`` episode CSV is
given, its 20-episode statistics are logged too.

Usage:
    python scripts/save_checkpoint.py --run runs/<run-id> \
        [--test-episodes results/test20_<name>_episodes.csv] [--note "text"]

Load a checkpoint later with ``crane_rl.training.algos.load_model("checkpoints/<run-id>")`` or
use it directly in evaluate.py / test_policies.py / animate.py like a run dir.
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import math
import shutil
from pathlib import Path

import pandas as pd
import yaml

from crane_rl.utils.io import load_json, project_root

FILES = ("final_model.zip", "best_model.zip", "env_config.yaml", "train_config.yaml",
         "meta.json", "final_eval.json", "progress.csv", "eval/eval_log.csv")
LOG_COLS = ("saved", "run_id", "algo", "steps", "reward_config", "reward_hash", "weights",
            "det_success", "det_residual_deg", "det_E_ratio_zv", "det_pos_err_m",
            "test_episodes", "test_successes", "test_failures", "test_residual_mean_deg",
            "test_pos_err_mean_m", "test_E_ratio_mean", "note")
README_HEAD = """# Checkpoints

Final (and best-by-eval) models of reported runs, with the resolved env + reward config, train
config, meta.json and evaluation logs. Added by `scripts/save_checkpoint.py`; one row per
checkpoint below and in `results/checkpoint_log.csv`. Load with
`crane_rl.training.algos.load_model("checkpoints/<run-id>")` (the algorithm is read from
`meta.json`), or pass the folder to `evaluate.py`, `test_policies.py` or `animate.py` like a run
dir. `det_*` = deterministic final evaluation; `test` = stochastic test episodes.

""" + ("| saved | run | algo | steps | reward | det. success / residual / E/E_ZV / pos err "
       "| test successes / failures | note |\n|---|---|---|---|---|---|---|---|\n")


def _f(v: object, fmt: str = ".3f") -> str:
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return str(v)
    return "nan" if math.isnan(x) else format(x, fmt)


def main() -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--test-episodes", default=None, help="test_policies.py *_episodes.csv")
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    root = project_root()
    run = Path(args.run).resolve()
    meta = load_json(run / "meta.json")
    if meta.get("status") != "done":
        raise SystemExit(f"run status is {meta.get('status')!r}, not done")
    dest = root / "checkpoints" / run.name
    for f in FILES:
        src = run / f
        if src.exists():
            (dest / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest / f)

    env_cfg = yaml.safe_load((run / "env_config.yaml").read_text(encoding="utf-8"))
    w = {k: v for k, v in env_cfg["reward"]["weights"].items() if v}
    w["lambda"] = env_cfg["reward"]["energy_budget"]["lambda"]
    w["budget"] = env_cfg["reward"]["energy_budget"]["factor"]
    det = load_json(run / "final_eval.json")["episodes"][0]
    row = {"saved": _dt.date.today().isoformat(), "run_id": run.name, "algo": meta["algo"],
           "steps": meta.get("env_steps"), "reward_config": meta.get("reward_config"),
           "reward_hash": meta.get("reward_hash"),
           "weights": " ".join(f"{k}={v:g}" for k, v in w.items()),
           "det_success": bool(det["success"]), "det_residual_deg": det["residual_max_deg"],
           "det_E_ratio_zv": det["E_ratio_zv"], "det_pos_err_m": det["pos_err_abs_m"],
           "note": args.note}
    if args.test_episodes:
        t = pd.read_csv(args.test_episodes)
        t = t[(t["run_id"] == run.name) & (t["mode"] != "deterministic")]
        if len(t):
            shutil.copy2(args.test_episodes, dest / Path(args.test_episodes).name)
            row.update({"test_episodes": len(t), "test_successes": int(t["success"].sum()),
                        "test_failures": int((t["failure"].notna()
                                              & (t["failure"].astype(str) != "")).sum()),
                        "test_residual_mean_deg": t["residual_max_deg"].mean(),
                        "test_pos_err_mean_m": t["pos_err_abs_m"].mean(),
                        "test_E_ratio_mean": t["E_ratio_zv"].mean()})

    log = root / "results" / "checkpoint_log.csv"
    new = not log.exists()
    with open(log, "a", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=LOG_COLS, lineterminator="\n")
        if new:
            wr.writeheader()
        wr.writerow({k: row.get(k, "") for k in LOG_COLS})
    readme = root / "checkpoints" / "README.md"
    if not readme.exists():
        readme.write_text(README_HEAD, encoding="utf-8")
    test = (f"{row['test_successes']}/{row['test_episodes']} / {row['test_failures']}"
            if "test_episodes" in row else "-")
    line = (f"| {row['saved']} | `{run.name}` | {row['algo']} | {row['steps']:,} | "
            f"`{row['reward_config']}` ({row['weights']}) | {row['det_success']} / "
            f"{_f(row['det_residual_deg'])} deg / {_f(row['det_E_ratio_zv'], '.2f')} / "
            f"{_f(row['det_pos_err_m'])} m | {test} | {args.note} |\n")
    with open(readme, "a", encoding="utf-8") as fh:
        fh.write(line)
    print(f"saved {dest.relative_to(root)} and logged it in checkpoints/README.md and "
          f"results/checkpoint_log.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
