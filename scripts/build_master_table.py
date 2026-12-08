"""Master table of every training run in ``runs/`` (analysis only, no training).

Writes ``results/master/all_runs.csv`` (one row per run folder) and ``results/master/all_runs.md``
(grouped by phase / block, plus the non-training folders and a per-arm summary with Wilson 95 %
intervals). Also ``results/master/arm_summary.csv``.

Sources, in priority order (a number that already exists is never recomputed):

* per run: ``meta.json`` (status, stop reason, planned / reached steps, wall clock, fine-tune
  source), ``train_config.yaml`` / ``env_config.yaml`` (observation, shaping, randomization),
  ``eval.csv`` (last reached step; stochastic fallback = the 5 stochastic episodes of the last
  periodic eval), ``progress.csv``, ``final_eval.json`` (deterministic final model);
* per-seed summaries: ``results/phase2/z_matrix_{ppo_all10,sac_all10,d044,final}.csv``
  (final model and best checkpoint, 1 det + 20 sto episodes), ``results/d053/ppo_runs.csv`` and
  ``results/d055/{A1,A2,ROC}.csv`` (1 det + 100 sto), ``results/d053|d055/energy_runs.csv``
  (fine-tunes: pre-registered final = last checkpoint with primary success, plus the plain final
  model), ``results/test20_*_episodes.csv`` (1 det + 20 sto, Nov 28 - Dec 2 runs);
* L-sensitivity worst residual over 0.7-1.3 x L: ``results/phase1/sensitivity_v6.csv``,
  ``results/phase2/sensitivity_p2_*.csv`` (closed loop rows) and ``results/d055/ROC.csv``.

Primary success is recomputed from the stored metrics with the D-034 definition
(|e_x| <= 0.02 m, |v_b| <= 0.05 m/s, residual <= 0.5 deg, E <= 1.2 E_ZV, no failure) so that the
Nov 28 - Dec 1 runs, scored with older success definitions, use the same yardstick.
Stopped / crashed runs count as failures (D-042), whatever their last model would score.

Usage:
    python scripts/build_master_table.py [--out results/master]
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

TOL_X, TOL_V, TOL_RES, TOL_E = 0.02, 0.05, 0.5, 1.2  # D-034 primary success
NON_TRAINING = ("_sensitivity", "_baselines", "_smoke_train", "_eval_v6_algos")
BLOCK_ORDER = ["Nov28-29 PPO reward iterations", "Dec1 all-algos v6/v7", "v8 X-arms",
               "v9 Y-arms", "Phase2 P2-*", "Phase3 D-044 (T*/P1/PV11)",
               "Phase4 D-046..051 (T3 s3-9/T6/P6/P6c/P7/D1)",
               "Dec6 D-053 (E1/E2 ft, R1/R2/P7L/Z2L)", "Dec7 D-055 (E3 ft, A1/A2/ROC)"]


# --------------------------------------------------------------------------- helpers

def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score 95 % interval for k successes out of n."""
    if n == 0:
        return math.nan, math.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def primary(e_x: float, v_b: float, res: float, E: float, failed: bool = False) -> bool | None:
    """D-034 primary success from stored metrics; None when a metric is missing."""
    if failed:
        return False
    vals = [e_x, v_b, res, E]
    if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in vals):
        return None
    return bool((not failed) and abs(e_x) <= TOL_X and abs(v_b) <= TOL_V and res <= TOL_RES
                and E <= TOL_E)


def as_bool(v: object) -> bool:
    """Parse True/False strings from csv files."""
    return str(v).strip().lower() in ("true", "1", "1.0")


def fnum(v: object) -> float:
    """Float or nan."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def parse_dt(s: str | None) -> datetime | None:
    """ISO timestamp or None."""
    try:
        return datetime.fromisoformat(s) if s else None
    except ValueError:
        return None


def block_of(name: str) -> str:
    """Phase / block label from the run folder name."""
    date, rest = name.split("_", 1)[0][:8], name.split("_", 1)[1]
    if rest.startswith("P2-"):
        return "Phase2 P2-*"
    if date in ("20261128", "20261129"):
        return "Nov28-29 PPO reward iterations"
    if date == "20261201" and (rest[:2] in ("V1", "V2", "V3", "V4", "W1", "W2")
                               or rest.startswith("pilot")):
        return "Dec1 all-algos v6/v7"
    if (date == "20261201" or date == "20261202") and (rest.startswith("X") or "smoke" in rest):
        return "v8 X-arms"
    if rest.startswith("Y"):
        return "v9 Y-arms"
    if date == "20261204" or (date == "20261205" and rest.startswith(("T4", "T5"))) or \
            (date == "20261204" and rest.startswith("T3")):
        return "Phase3 D-044 (T*/P1/PV11)"
    if date == "20261205":
        return "Phase4 D-046..051 (T3 s3-9/T6/P6/P6c/P7/D1)"
    if date == "20261206":
        return "Dec6 D-053 (E1/E2 ft, R1/R2/P7L/Z2L)"
    if date == "20261207":
        return "Dec7 D-055 (E3 ft, A1/A2/ROC)"
    return "other"


def arm_of(name: str, block: str) -> str:
    """Arm id: first token of the run name (with a block prefix where ids repeat)."""
    rest = name.split("_", 1)[1]
    rest = re.sub(r"_s\d+$", "", rest)
    if "_ft_" in rest:
        return rest.split("_", 1)[0] + "-ft"
    tok = rest.split("_", 1)[0]
    if block.startswith("Nov28"):
        if tok in ("E1", "E2", "O1", "O2", "R6"):
            return f"{tok}(Nov28)" if tok in ("E1", "E2") else tok
        return rest  # single runs: ppo_v2_100k, my_ppo, pilot_full_loose ...
    if tok in ("pilot", "smoke"):
        return rest
    return tok


def seed_of(name: str) -> int | None:
    m = re.search(r"_s(\d+)$", name)
    return int(m.group(1)) if m else None


def config_label(meta: dict, tc: dict) -> str:
    """Reward config + dense shaping / exploration / base-command features of a run."""
    rc = Path(str(meta.get("reward_config") or tc.get("reward_config") or "")).stem
    feats = []
    if tc.get("shaping_x") or meta.get("shaping_x"):
        feats.append("+posPBRS")
    if tc.get("shaping_swing") or meta.get("shaping_swing"):
        feats.append("+swingPBRS")
    if tc.get("target_entropy_anneal"):
        feats.append("+entAnneal")
    if tc.get("log_std_anneal"):
        feats.append("+logstdAnneal")
    if tc.get("base_command"):
        feats.append("+resid(" + Path(tc["base_command"]["path"]).stem + ")")
    an = tc.get("action_noise")
    if isinstance(an, dict) and an.get("type") == "pink":
        feats.append("+pink")
    lam = (tc.get("ppo") or {}).get("gae_lambda") if isinstance(tc.get("ppo"), dict) else None
    if lam is not None and float(lam) != 0.95:
        feats.append(f"+lam{lam}")
    if (tc.get("ppo") or {}).get("use_sde") if isinstance(tc.get("ppo"), dict) else False:
        feats.append("+gSDE")
    for o in tc.get("env_overrides") or []:
        if "energy_budget.factor" in o:
            feats.append("+budget" + o.split("=")[1])
    if meta.get("stages"):
        feats.append("+Eref" + "/".join(str(s) for s in meta["stages"]))
    if meta.get("auto_entropy"):
        feats.append("+autoEnt")
    return rc + "".join(feats)


def obs_label(meta: dict, tc: dict, ec: dict) -> str:
    """Observation mode (+ oracle, L randomization, asymmetric actor)."""
    mode = meta.get("obs_mode") or (ec.get("obs") or {}).get("mode") or ""
    if not mode and meta.get("src_run"):
        mode = "full (src)"
    lab = {"open_loop": "time-only", "trolley_only": "trolley-only"}.get(mode, mode)
    if tc.get("policy") == "AsymTimeOnlyPolicy":
        lab = "asym (actor time-only, critic full)"
    if meta.get("oracle") or (ec.get("obs") or {}).get("oracle"):
        lab += "+oracle"
    rnd = ec.get("randomization") or {}
    if rnd.get("enabled"):
        lab += " +L-random"
    return lab


def steps_reached(run: Path, meta: dict) -> float:
    """Env steps reached: meta env_steps, else the last eval / progress / checkpoint step."""
    if meta.get("env_steps"):
        return float(meta["env_steps"])
    cands = []
    ev = run / "eval.csv"
    if ev.exists():
        try:
            cands.append(float(pd.read_csv(ev)["step"].max()))
        except Exception:  # noqa: BLE001
            pass
    pr = run / "progress.csv"
    if pr.exists():
        try:
            p = pd.read_csv(pr, usecols=["time/total_timesteps"])
            cands.append(float(p["time/total_timesteps"].max()))
        except Exception:  # noqa: BLE001
            pass
    for z in (run / "checkpoints").glob("*.zip") if (run / "checkpoints").exists() else []:
        m = re.search(r"(\d+)", z.stem.split("model")[-1])
        if m:
            cands.append(float(m.group(1)))
    cands = [c for c in cands if not math.isnan(c)]
    return max(cands) if cands else math.nan


# --------------------------------------------------------------------------- summary sources

def load_zmatrix() -> dict[tuple[str, int, str], dict]:
    out: dict[tuple[str, int, str], dict] = {}
    for f in ["results/phase2/z_matrix_ppo_all10.csv", "results/phase2/z_matrix_sac_all10.csv",
              "results/phase2/z_matrix_d044.csv", "results/phase2/z_matrix_final.csv"]:
        if not Path(f).exists():
            continue
        for r in pd.read_csv(f).to_dict("records"):
            out[(str(r["arm"]), int(r["seed"]), str(r["model"]))] = {**r, "_src": Path(f).name}
    return out


def load_d05x() -> dict[tuple[str, int], dict]:
    out: dict[tuple[str, int], dict] = {}
    for f in ["results/d053/ppo_runs.csv", "results/d055/A1.csv", "results/d055/A2.csv",
              "results/d055/ROC.csv"]:
        if Path(f).exists():
            for r in pd.read_csv(f).to_dict("records"):
                out[(str(r["arm"]), int(r["seed"]))] = {**r, "_src": f.split("results/")[1]}
    return out


def load_energy() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for f in ["results/d053/energy_runs.csv", "results/d055/energy_runs.csv"]:
        if Path(f).exists():
            for r in pd.read_csv(f).to_dict("records"):
                out[str(r["run"])] = {**r, "_src": f.split("results/")[1]}
    return out


def load_test20() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for f in glob.glob("results/test20_*_episodes.csv"):
        df = pd.read_csv(f)
        for rid, g in df.groupby("run_id"):
            det = g[g["mode"] == "deterministic"]
            sto = g[g["mode"] == "stochastic"]

            def prim(r: pd.Series) -> bool:
                p = primary(fnum(r["pos_err_abs_m"]), fnum(r["v_brake_abs_mps"]),
                            fnum(r["residual_max_deg"]), fnum(r["E_ratio_zv"]),
                            isinstance(r["failure"], str) and r["failure"] != "")
                return bool(p)

            out[str(rid)] = {"sto_rate": float(np.mean([prim(r) for _, r in sto.iterrows()]))
                             if len(sto) else math.nan, "sto_n": len(sto),
                             "_src": Path(f).name}
            if len(det):
                r = det.iloc[0]
                out[str(rid)].update({"e_x": fnum(r["pos_err_abs_m"]),
                                      "v_b": fnum(r["v_brake_abs_mps"]),
                                      "res": fnum(r["residual_max_deg"]),
                                      "E": fnum(r["E_ratio_zv"]), "det": prim(r)})
    return out


def load_sensitivity() -> dict[str, tuple[float, str]]:
    """Worst closed-loop residual over L 0.7-1.3 x per '<run_name> s<seed>' controller."""
    out: dict[str, tuple[float, str]] = {}
    for f in ["results/phase1/sensitivity_v6.csv", "results/phase2/sensitivity_p2_ppo.csv",
              "results/phase2/sensitivity_p2_sac.csv",
              "results/phase2/sensitivity_p2_sac_rung1.csv"]:
        if not Path(f).exists():
            continue
        df = pd.read_csv(f)
        df = df[(df["param"] == "L") & (df["ratio"] >= 0.699) & (df["ratio"] <= 1.301)]
        for c, g in df.groupby("controller"):
            if "replay" in str(c) or c in ("ZV", "ZVD"):
                continue
            res = [math.inf if isinstance(fl, str) and fl else fnum(r)
                   for r, fl in zip(g["residual_deg"], g["failure"], strict=False)]
            out[str(c)] = (float(np.nanmax(res)), Path(f).name)
    return out


# --------------------------------------------------------------------------- main table

def build_rows() -> tuple[pd.DataFrame, pd.DataFrame]:
    zm, d5, en, t20, sens = load_zmatrix(), load_d05x(), load_energy(), load_test20(), \
        load_sensitivity()
    rows, nontrain = [], []
    for run in sorted(Path("runs").glob("2026*")):
        if not run.is_dir():
            continue
        name = run.name
        meta = json.loads((run / "meta.json").read_text(encoding="utf-8")) \
            if (run / "meta.json").exists() else {}
        if any(k in name for k in NON_TRAINING):
            nontrain.append({"run_id": name, "date": name[:8], "kind": name.split("_", 1)[1],
                             "command": meta.get("command", "")})
            continue
        tc = yaml.safe_load((run / "train_config.yaml").read_text(encoding="utf-8")) \
            if (run / "train_config.yaml").exists() else {}
        ec = yaml.safe_load((run / "env_config.yaml").read_text(encoding="utf-8")) \
            if (run / "env_config.yaml").exists() else {}
        tc = tc or {}
        ec = ec or {}
        block = block_of(name)
        arm = arm_of(name, block)
        seed = seed_of(name)
        algo = meta.get("algo") or tc.get("algo") or ("sac" if meta.get("src_run") else "")
        status = meta.get("status", "")
        stop = meta.get("stop_reason", "")
        t0 = parse_dt(meta.get("start_time") or meta.get("timestamp"))
        t1 = parse_dt(meta.get("end_time") or meta.get("stopped_at"))
        wall = meta.get("wall_clock_s")
        if wall is None and t0 and t1:
            wall = (t1 - t0).total_seconds()
        planned = meta.get("total_timesteps") or meta.get("steps") or tc.get("total_timesteps")
        reached = steps_reached(run, meta)
        row = {"run_id": name, "date": f"{name[:4]}-{name[4:6]}-{name[6:8]}", "block": block,
               "arm": arm, "algo": algo, "reward_config": config_label(meta, tc),
               "obs_mode": obs_label(meta, tc, ec), "seed": seed,
               "planned_steps": planned, "steps_reached": reached,
               "status": {"done": "completed", "stopped": "stopped"}.get(status, status or "?"),
               "stop_reason": stop, "finetune_src": meta.get("src_run", ""),
               "wall_clock_h": round(wall / 3600, 2) if wall else math.nan,
               "model_reported": "final", "det_primary": None, "residual_deg": math.nan,
               "E_ratio_zv": math.nan, "pos_err_m": math.nan, "v_brake_mps": math.nan,
               "sto_rate": math.nan, "sto_n": math.nan, "best_ckpt_det_primary": None,
               "L_worst_res_deg": math.nan, "metrics_src": "", "notes": ""}
        notes = []
        if status == "stopped" and isinstance(planned, (int, float)) and reached < planned:
            row["status"] = "stopped early"
        if status == "done" and isinstance(planned, (int, float)) and reached == reached \
                and reached < 0.98 * planned:
            row["status"] = "truncated"

        # deterministic metrics, by priority
        zkey_arm = arm
        z = zm.get((zkey_arm, seed, "final")) if seed is not None else None
        d = d5.get((arm, seed)) if seed is not None else None
        e = en.get(name)
        t = t20.get(name)
        if z is not None:
            row.update({"pos_err_m": fnum(z["det_e_x"]), "v_brake_mps": fnum(z["det_v_b"]),
                        "residual_deg": fnum(z["det_theta"]), "E_ratio_zv": fnum(z["det_E"]),
                        "sto_rate": fnum(z["sto_primary_rate"]), "sto_n": 20,
                        "metrics_src": z["_src"]})
            row["det_primary"] = as_bool(z["det_primary"]) and status != "stopped"
            b = zm.get((zkey_arm, seed, "best"))
            if b is not None:
                row["best_ckpt_det_primary"] = as_bool(b["det_primary"]) and status != "stopped"
            if str(z.get("stop_label", "")) not in ("", "nan") and not stop:
                row["stop_reason"] = z["stop_label"]
        elif d is not None:
            row.update({"pos_err_m": fnum(d.get("e_x")), "v_brake_mps": fnum(d.get("v_b")),
                        "residual_deg": fnum(d.get("residual_deg")),
                        "E_ratio_zv": fnum(d.get("E_ratio_zv")),
                        "sto_rate": fnum(d.get("sto_rate")), "sto_n": 100,
                        "metrics_src": d["_src"]})
            row["det_primary"] = as_bool(d.get("primary")) and status != "stopped"
            if "worst_residual" in d and not math.isnan(fnum(d["worst_residual"])):
                row["L_worst_res_deg"] = fnum(d["worst_residual"])
                notes.append("L sweep: d055/ROC.csv")
        elif e is not None:
            row.update({"model_reported": f"last success ckpt ({int(e['final_step'])} steps)",
                        "pos_err_m": fnum(e["final_e_x"]),
                        "residual_deg": fnum(e["final_residual_deg"]),
                        "E_ratio_zv": fnum(e["final_E_ratio_zv"]),
                        "sto_rate": fnum(e["final_sto_rate"]), "sto_n": 100,
                        "metrics_src": e["_src"]})
            row["det_primary"] = as_bool(e["final_primary"])
            notes.append(f"start {fnum(e['start_E_ratio_zv']):.3f}xE_ZV/"
                         f"{fnum(e['start_residual_deg']):.3f}deg; plain final: "
                         f"prim={as_bool(e['plain_primary'])}, "
                         f"{fnum(e['plain_residual_deg']):.3f}deg, "
                         f"{fnum(e['plain_E_ratio_zv']):.3f}x")
            if status == "stopped":
                notes.append("stopped at 75k (rail crashes); pre-registered final = start "
                             "checkpoint, counted as no improvement (D-054)")
        else:
            fe = run / "final_eval.json"
            if fe.exists():
                j = json.loads(fe.read_text(encoding="utf-8"))
                ep = j["episodes"][0]
                row.update({"pos_err_m": fnum(ep.get("pos_err_abs_m")),
                            "v_brake_mps": fnum(ep.get("v_brake_abs_mps")),
                            "residual_deg": fnum(ep.get("residual_max_deg")),
                            "E_ratio_zv": fnum(ep.get("E_ratio_zv")),
                            "metrics_src": "final_eval.json"})
                row["det_primary"] = primary(row["pos_err_m"], row["v_brake_mps"],
                                             row["residual_deg"], row["E_ratio_zv"],
                                             bool(ep.get("failed", 0)))
                if j.get("which") and j["which"] != "final":
                    row["model_reported"] = str(j["which"])
                if ep.get("failed"):
                    notes.append("deterministic episode failed (crash)")
                if status == "stopped":
                    row["det_primary"] = False
                    notes.append("final_eval of last model; stopped = failure")
            elif status == "stopped":
                row["det_primary"] = False
                notes.append("stopped: no final model evaluated (counts as failure)")
            if t is not None:
                row.update({"sto_rate": t["sto_rate"], "sto_n": t["sto_n"]})
                row["metrics_src"] += ("; " if row["metrics_src"] else "") + t["_src"]
                if math.isnan(row["residual_deg"]) and "res" in t:
                    row.update({"pos_err_m": t["e_x"], "v_brake_mps": t["v_b"],
                                "residual_deg": t["res"], "E_ratio_zv": t["E"]})
                    row["det_primary"] = t["det"] and status != "stopped"
            if math.isnan(fnum(row["sto_rate"])) and (run / "eval.csv").exists():
                ev = pd.read_csv(run / "eval.csv")
                if "mode" in ev.columns:
                    last = ev[(ev["step"] == ev["step"].max()) & (ev["mode"] == "sto")]
                    if len(last):
                        row["sto_rate"] = float(last["primary"].map(as_bool).mean())
                        row["sto_n"] = len(last)
                        notes.append(f"sto from last periodic eval (step {int(ev['step'].max())})")
        # L-sensitivity (closed loop, 0.7-1.3 x)
        if math.isnan(fnum(row["L_worst_res_deg"])):
            rn = meta.get("run_name") or re.sub(r"_s\d+$", "", name.split("_", 1)[1])
            s = sens.get(f"{rn} s{seed}")
            if s is not None:
                row["L_worst_res_deg"] = s[0]
                notes.append(f"L sweep: {s[1]}")
        if row["det_primary"] is None and status == "done":
            notes.append("deterministic metrics missing")
        row["notes"] = "; ".join(notes)
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(nontrain)


def arm_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per arm: seeds, k/n final det success, Wilson CI, medians over non-stopped seeds."""
    out = []
    for (arm, algo), g in df.groupby(["arm", "algo"], sort=False):
        block = " + ".join(dict.fromkeys(g["block"]))
        n = len(g)
        k = int(sum(bool(v) for v in g["det_primary"] if v is not None and v == v))
        lo, hi = wilson(k, n)
        ok = g[~g["status"].str.startswith("stopped")]
        sto = pd.to_numeric(ok["sto_rate"], errors="coerce")
        out.append({"block": block, "arm": arm, "algo": algo, "n_seeds": n,
                    "successes": f"{k}/{n}", "wilson95": f"{lo:.2f}-{hi:.2f}",
                    "n_stopped": int(g["status"].str.startswith("stopped").sum()),
                    "median_residual_deg": float(np.nanmedian(ok["residual_deg"]))
                    if ok["residual_deg"].notna().any() else math.nan,
                    "median_E_ratio_zv": float(np.nanmedian(ok["E_ratio_zv"]))
                    if ok["E_ratio_zv"].notna().any() else math.nan,
                    "median_sto_rate": float(np.nanmedian(sto)) if sto.notna().any()
                    else math.nan,
                    "sto_n": "/".join(sorted({str(int(v)) for v in ok["sto_n"].dropna()}))})
    return pd.DataFrame(out)


def fmt(v: object, nd: int = 3) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    if isinstance(v, bool):
        return "Y" if v else "n"
    if isinstance(v, float):
        if math.isinf(v):
            return "fail"
        if v.is_integer() and abs(v) >= 10:
            return str(int(v))
        return f"{v:.{nd}f}"
    return str(v)


def md(df: pd.DataFrame, cols: list[str]) -> str:
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c]).replace("|", "/") for c in cols) + " |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="results/master")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df, nt = build_rows()
    df["block"] = pd.Categorical(df["block"], BLOCK_ORDER + ["other"], ordered=True)
    df = df.sort_values(["block", "arm", "seed", "run_id"]).reset_index(drop=True)
    df["block"] = df["block"].astype(str)
    df.to_csv(out / "all_runs.csv", index=False)
    summ = arm_summary(df)
    summ.to_csv(out / "arm_summary.csv", index=False)

    cols = ["run_id", "arm", "algo", "reward_config", "obs_mode", "seed", "planned_steps",
            "steps_reached", "status", "stop_reason", "finetune_src", "wall_clock_h",
            "model_reported", "det_primary", "best_ckpt_det_primary", "residual_deg",
            "E_ratio_zv", "pos_err_m", "sto_rate", "sto_n", "L_worst_res_deg", "notes"]
    lines = ["# Master table of all training runs",
             "",
             f"Generated by `scripts/build_master_table.py` from {len(df)} training run folders "
             "in `runs/` (no retraining, no re-evaluation: every number comes from the run's own "
             "files or an existing summary; the `metrics_src` column of `all_runs.csv` names the "
             "source). `det_primary` = D-034 primary success of the deterministic final model on "
             "the nominal plant (|e_x| <= 2 cm, |v_b| <= 0.05 m/s, residual <= 0.5 deg, "
             "E <= 1.2 E_ZV), recomputed from the stored metrics; stopped runs count as "
             "failures (D-042). Fine-tunes (E1/E2/E3-ft) report the pre-registered final = last "
             "checkpoint with primary success; the plain final model is in the notes. "
             "`sto_rate` = stochastic primary success rate over `sto_n` episodes. "
             "`L_worst_res_deg` = worst closed-loop residual over L 0.7-1.3 x (only where a sweep "
             "exists; 'fail' = an episode failed).",
             "",
             "## Per-arm summary",
             "",
             md(summ, ["block", "arm", "algo", "n_seeds", "successes", "wilson95", "n_stopped",
                       "median_residual_deg", "median_E_ratio_zv", "median_sto_rate", "sto_n"]),
             ""]
    for b in BLOCK_ORDER + ["other"]:
        g = df[df["block"] == b]
        if len(g):
            lines += [f"## {b} ({len(g)} runs)", "", md(g, cols), ""]
    lines += ["## Non-training folders", "", md(nt, ["run_id", "date", "kind", "command"]) if
              len(nt) else "(none)", ""]
    miss = df[df["det_primary"].isna()]
    lines += ["## Missing metrics", "",
              "Runs with no deterministic final-model metric in any source: "
              + (", ".join(miss["run_id"]) if len(miss) else "none") + ".", ""]
    (out / "all_runs.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(df)} runs, {len(nt)} non-training; missing det metrics: {len(miss)}")
    print(md(summ, ["block", "arm", "algo", "n_seeds", "successes", "wilson95",
                    "median_residual_deg", "median_E_ratio_zv", "median_sto_rate"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
