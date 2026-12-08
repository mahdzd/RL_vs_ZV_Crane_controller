"""Launch experiments from ``configs/train/experiments.yaml`` as separate training processes.

Usage:
    python scripts/run_matrix.py --ids E1 E2 --parallel 2 [--seeds 0 1] [--dry-run]

Writes ``runs/matrix_<ts>.json`` (every launched run, its run dir and final status; updated as
runs finish) and per-run logs in ``runs/logs/``. Prints the planned cost first.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml

from crane_rl.training.config import load_train_config
from crane_rl.utils.io import load_json, project_root, runs_root, save_json


def measured_rate(algo: str, runs: Path) -> float | None:
    """Most recent measured steps/s of a finished run of ``algo`` with >= 100k steps."""
    metas = sorted(runs.glob("*/meta.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for m in metas:
        d = load_json(m)
        if (d.get("algo") == algo and d.get("status") == "done" and d.get("steps_per_s")
                and d.get("total_timesteps", 0) >= 100_000):
            return float(d["steps_per_s"])
    return None


def build_jobs(exps: dict, ids: list[str], seeds: list[int] | None) -> list[dict]:
    """One job per (experiment, seed)."""
    jobs = []
    for eid in ids:
        e = exps[eid]
        for s in seeds if seeds is not None else e["seeds"]:
            cmd = [sys.executable, "scripts/train.py", "--config", e["config"], "--seed", str(s),
                   "--run-name", f"{eid}_{e['name']}", "--reward-config", e["reward_config"]]
            sets = list(e.get("set") or [])
            if sets:
                cmd += ["--set", *sets]
            jobs.append({"id": eid, "name": e["name"], "seed": s, "cmd": cmd,
                         "config": e["config"], "set": sets, "status": "pending",
                         "run_dir": None})
    return jobs


def main() -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--matrix", default="configs/train/experiments.yaml")
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--order", choices=["id", "seed"], default="id",
                    help="queue order: by experiment id (default) or seed-major (D-042)")
    args = ap.parse_args()
    root = project_root()
    os.chdir(root)
    exps = yaml.safe_load(Path(args.matrix).read_text(encoding="utf-8"))["experiments"]
    unknown = [i for i in args.ids if i not in exps]
    if unknown:
        raise SystemExit(f"unknown experiment ids {unknown}")
    jobs = build_jobs(exps, args.ids, args.seeds)
    if args.order == "seed":
        jobs.sort(key=lambda j: (j["seed"], args.ids.index(j["id"])))

    total_h, max_envs = 0.0, 1
    for j in jobs:
        train_keys = ("policy_kwargs", "env_config")
        cfg = load_train_config(j["config"],
                                [s for s in j["set"] if s.split(".")[0] in train_keys])
        rate = measured_rate(cfg.algo, runs_root())
        max_envs = max(max_envs, cfg.n_envs)
        h = cfg.total_timesteps / rate / 3600 if rate else math.nan
        total_h += 0.0 if math.isnan(h) else h
        j["planned_steps"] = cfg.total_timesteps
        rate_s = f"{rate:,.0f}" if rate else "?"
        print(f"{j['id']} seed {j['seed']}: {cfg.algo}, {cfg.total_timesteps:,} steps at "
              f"{rate_s} steps/s -> {h:.2f} h")
    print(f"{len(jobs)} runs, ~{total_h:.1f} h sequential, ~{total_h / args.parallel:.1f} h with "
          f"--parallel {args.parallel} (single-run rates; parallel runs are slower)")
    cores = os.cpu_count() or 1
    if args.parallel * max_envs > cores:
        print(f"WARNING: parallel x n_envs = {args.parallel * max_envs} > {cores} CPU threads")
    if args.dry_run:
        return 0

    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    mpath = runs_root() / f"matrix_{ts}.json"
    logs = runs_root() / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    state = {"ids": args.ids, "parallel": args.parallel, "start": ts, "jobs": jobs}
    save_json(state, mpath)
    running: list[tuple[subprocess.Popen, dict, object]] = []
    queue = list(jobs)
    while queue or running:
        while queue and len(running) < args.parallel:
            j = queue.pop(0)
            log_path = logs / f"{ts}_{j['id']}_s{j['seed']}.log"
            log = open(log_path, "w", encoding="utf-8")  # noqa: SIM115
            p = subprocess.Popen(j["cmd"], stdout=log, stderr=subprocess.STDOUT, cwd=root)
            j["status"] = "running"
            j["log"] = str(log_path)
            running.append((p, j, log))
            save_json(state, mpath)
        time.sleep(5)
        for item in list(running):
            p, j, log = item
            if p.poll() is None:
                continue
            log.close()
            text = Path(j["log"]).read_text(encoding="utf-8", errors="replace")
            m = re.search(r"run dir: (.+) \((done|crashed)\)", text)
            j["run_dir"] = m.group(1).strip() if m else None
            j["status"] = m.group(2) if m else f"failed(exit {p.returncode})"
            j["returncode"] = p.returncode
            print(f"{j['id']} seed {j['seed']}: {j['status']} {j['run_dir'] or ''}", flush=True)
            running.remove(item)
            save_json(state, mpath)
    state["end"] = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    save_json(state, mpath)
    print(f"matrix file: {mpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
