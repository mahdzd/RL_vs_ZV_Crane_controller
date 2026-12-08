"""Phase 2 watchdog (D-042): reads each P2 run's eval.csv / train.csv every 2 minutes, writes
runs/status.json, and stops runs that meet the pre-registered rules, logging each stop to
results/phase2/intervention_log.md.

Rules (Section 4 of the Phase 2 plan):
  K1 diverged : non-finite parameters (train.csv) or non-finite eval metrics of a non-failed episode
  K2 runaway  : mean_abs_mu > 3 in 3 consecutive evals (deterministic rows)
  K3 chatter  : after 300k, deterministic sign_flips > 40 and E/E_ZV > 3 in 3 consecutive evals
  K4 crashing : after 600k, failure rate (all eval episodes) > 50 % in 3 consecutive evals
  parked      : at >= T_park, det and sto mean progress < 0.6 in each of the last 4 evals and the
                training-return slope over the last 300k < 5 % of its own range
  arm failed  : >= 4 of 5 seeds of an arm stopped before T_park + 200k -> stop the arm's others

Usage:  python scripts/watchdog.py [--pattern "runs/*_P2-*"] [--t-park 1000000] [--once]
"""

from __future__ import annotations

import argparse
import datetime as _dt
import glob
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

LOG = Path("results/phase2/intervention_log.md")


def _true(col: pd.Series) -> pd.Series:
    """Boolean column from CSV text ('True' / 'False')."""
    return col.astype(str).str.lower().eq("true")


def evals_by_step(ev: pd.DataFrame) -> list[pd.DataFrame]:
    """Eval rows grouped per evaluation (sorted by step)."""
    return [g for _, g in ev.groupby("step", sort=True)]


def rule_k2(groups: list[pd.DataFrame]) -> bool:
    """Runaway: deterministic mean_abs_mu > 3 in the last 3 evals."""
    last = groups[-3:]
    return len(last) == 3 and all(float(g[g["mode"] == "det"]["mean_abs_mu"].mean()) > 3.0
                                  for g in last)


def rule_k3(groups: list[pd.DataFrame], after: int = 300_000) -> bool:
    """Chatter: after ``after`` steps, det sign_flips > 40 and E/E_ZV > 3 in the last 3 evals."""
    last = [g for g in groups if int(g["step"].iloc[0]) >= after][-3:]
    if len(last) < 3:
        return False
    return all((g[g["mode"] == "det"]["sign_flips"].mean() > 40)
               and (g[g["mode"] == "det"]["E_over_Ezv"].mean() > 3.0) for g in last)


def rule_k4(groups: list[pd.DataFrame], after: int = 600_000) -> bool:
    """Crashing: after ``after`` steps, failure rate > 50 % in the last 3 evals."""
    last = [g for g in groups if int(g["step"].iloc[0]) >= after][-3:]
    return len(last) == 3 and all(g["failed"].astype(str).str.lower().eq("true").mean() > 0.5
                                  for g in last)


# largest possible |return| per SAC arm for K5 (v6: 10; v10.1: |R_fail|; shaped: + ln 9)
Q_BOUND = {"P2-S4": 10.0, "P2-SN": 10.0, "P2-S3": 10.0 + 2.2, "P2-S1": 58.0,
           # D-044 arms (v6 family; T3 adds the swing potential, |Phi| <= ~5 for A <= 11 deg)
           "T1": 10.0, "T2": 10.0, "T2o": 10.0, "T3": 15.0, "T4": 10.0, "T5": 10.0, "T6": 15.0, "D1": 15.0, "A1": 15.0}


def rule_k5(groups: list[pd.DataFrame], bound: float) -> bool:
    """SAC Q divergence: mean |Q| on eval states > 3 x bound in the last 3 evals."""
    last = groups[-3:]
    return len(last) == 3 and all(abs(float(g["q_mean"].mean())) > 3.0 * bound for g in last)


def rule_k6(groups: list[pd.DataFrame], after: int = 300_000) -> bool:
    """SAC entropy collapse: after ``after``, ent_coef < 1e-4 and mean progress < 0.6 (3 evals)."""
    last = [g for g in groups if int(g["step"].iloc[0]) >= after][-3:]
    return len(last) == 3 and all(float(g["ent_coef"].mean()) < 1e-4
                                  and float(g["progress"].mean()) < 0.6 for g in last)


def rule_parked(groups: list[pd.DataFrame], train: pd.DataFrame, step: int, t_park: int) -> bool:
    """Parked at >= T_park: progress < 0.6 (det and sto means) in each of the last 4 evals and a
    flat training return over the last 300k (slope x 300k < 5 % of its range)."""
    if step < t_park or len(groups) < 4:
        return False
    for g in groups[-4:]:
        for mode in ("det", "sto"):
            if g[g["mode"] == mode]["progress"].mean() >= 0.6:
                return False
    w = train[train["step"] >= step - 300_000].dropna(subset=["return_last50"])
    if len(w) < 5:
        return False
    rng = float(w["return_last50"].max() - w["return_last50"].min())
    slope = float(np.polyfit(w["step"], w["return_last50"], 1)[0]) * 300_000
    return rng == 0.0 or abs(slope) < 0.05 * rng


def rule_k1(ev: pd.DataFrame, train: pd.DataFrame) -> bool:
    """Diverged: non-finite parameters or non-finite metrics of a non-failed eval episode."""
    if len(train) and train["nonfinite_params"].astype(str).str.lower().eq("true").any():
        return True
    ok = ev[~ev["failed"].astype(str).str.lower().eq("true")]
    cols = ["e_x_signed", "v_b", "theta_res_deg", "E_over_Ezv"]
    return bool(len(ok)) and not np.isfinite(ok[cols].to_numpy(dtype=float)).all()


def arm_of(run: Path) -> str:
    """'P2-Z4' from '<ts>_P2-Z4_ppo_s0'."""
    return run.name.split("_")[1]


def stop_run(run: Path, label: str, evidence: str) -> None:
    """Kill the run's process tree, mark meta.json stopped, append to the intervention log."""
    meta_p = run / "meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    pid = meta.get("pid")
    if pid:
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True,
                       check=False)
    meta["status"] = "stopped"
    meta["stop_reason"] = label
    meta["stopped_at"] = _dt.datetime.now().isoformat(timespec="seconds")
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG.exists()
    with open(LOG, "a", encoding="utf-8") as fh:
        if new:
            fh.write("# Phase 2 intervention log (written by scripts/watchdog.py)\n\n")
        fh.write(f"- {meta['stopped_at']} **{run.name}** stopped: `{label}`. {evidence}\n")


def check_once(pattern: str, t_park: int, algo: str = "ppo") -> dict:
    """One pass over all runs; returns the status dict written to runs/status.json."""
    status: dict[str, dict] = {}
    runs = [Path(p) for p in sorted(glob.glob(pattern)) if Path(p, "meta.json").exists()]
    for run in runs:
        meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
        ev_p, tr_p = run / "eval.csv", run / "train.csv"
        ev = pd.read_csv(ev_p) if ev_p.exists() else pd.DataFrame()
        tr = pd.read_csv(tr_p) if tr_p.exists() else pd.DataFrame(
            columns=["step", "return_last50", "nonfinite_params"])
        step = int(tr["step"].max()) if len(tr) else 0
        groups = evals_by_step(ev) if len(ev) else []
        flags = []
        if len(ev) or len(tr):
            if rule_k1(ev if len(ev) else pd.DataFrame(columns=["failed", "e_x_signed", "v_b",
                                                               "theta_res_deg", "E_over_Ezv"]),
                       tr):
                flags.append("diverged")
            sac = algo == "sac"
            if groups and not sac and rule_k2(groups):
                flags.append("runaway")
            if groups and rule_k3(groups, 200_000 if sac else 300_000):
                flags.append("chatter")
            if groups and rule_k4(groups, 400_000 if sac else 600_000):
                flags.append("crashing")
            if groups and sac and "q_mean" in ev and rule_k5(groups,
                                                            Q_BOUND.get(arm_of(run), 58.0)):
                flags.append("q_divergence")
            if groups and sac and "ent_coef" in ev and rule_k6(groups):
                flags.append("entropy_collapse")
            if groups and rule_parked(groups, tr, step, t_park):
                flags.append("parked")
        last = {}
        if groups:
            g = groups[-1]
            d = g[g["mode"] == "det"]
            sto = g[g["mode"] == "sto"]
            last = {"step": int(g["step"].iloc[0]), "det_e_x": float(d["e_x_signed"].mean()),
                    "det_theta": float(d["theta_res_deg"].mean()),
                    "det_E": float(d["E_over_Ezv"].mean()),
                    "det_primary": bool(_true(d["primary"]).any()),
                    "det_progress": float(d["progress"].mean()),
                    "sto_primary_rate": float(_true(sto["primary"]).mean())}
        status[run.name] = {"arm": arm_of(run), "status": meta.get("status"), "step": step,
                            "flags": flags, "last_eval": last}
        if meta.get("status") == "running" and flags:
            ev_rows = groups[-1].to_dict("records")[:2] if groups else []
            stop_run(run, flags[0], f"step {step}; last eval rows: {ev_rows}")
            status[run.name]["status"] = "stopped"
    # arm-level stop
    arms: dict[str, list] = {}
    for name, st in status.items():
        arms.setdefault(st["arm"], []).append((name, st))
    for items in arms.values():
        stopped = [n for n, st in items if st["status"] == "stopped"]
        early = [n for n, st in items
                 if st["status"] == "stopped"
                 and st["step"] < t_park + (100_000 if algo == "sac" else 200_000)]
        if len(early) >= 4:
            for n, st in items:
                if st["status"] == "running":
                    stop_run(Path(pattern).parent / n, "arm failed",
                             f"{len(stopped)} of the arm's seeds stopped before T_park + 200k")
                    st["status"] = "stopped"
    Path("runs/status.json").write_text(json.dumps(status, indent=2, default=float),
                                        encoding="utf-8")
    return status


def main() -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pattern", default="runs/*_P2-*")
    ap.add_argument("--t-park", type=int, default=1_000_000)
    ap.add_argument("--interval", type=int, default=120)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--algo", choices=["ppo", "sac"], default="ppo",
                    help="sac: no K2, K3/K4 after 200k/400k, K5/K6, arm window T_park + 100k")
    args = ap.parse_args()
    while True:
        try:
            check_once(args.pattern, args.t_park, args.algo)
        except Exception as exc:  # noqa: BLE001  (keep watching; report the error)
            print(f"{_dt.datetime.now():%H:%M:%S} watchdog error: {exc!r}", flush=True)
        if args.once:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())

