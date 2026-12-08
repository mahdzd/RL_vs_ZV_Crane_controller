"""Across-seed aggregation, bootstrap CIs and failure flags (PPO spec 5.2, off-policy spec 3.2).

Input: the ``metrics.csv`` rows written by ``scripts/evaluate.py`` (one row per controller x run
x setting x eval seed). A *group* is one experiment (``run_name``, e.g. ``E1_ppo_full_b12``):
same algorithm, variant and reward hash, several training seeds.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crane_rl.utils.io import load_json

MAIN_COLS = ("success", "residual_max_deg", "residual_rms_deg", "E_noregen_J", "E_ratio_zv",
             "E_fullregen_J", "peak_current_A", "sat_frac_i", "settling_time_s", "zvness",
             "pulse_split_s", "pos_err_m", "v_brake_mps")
CI_COLS = ("residual_max_deg", "E_ratio_zv")
BOOT_N = 10_000
BOOT_SEED = 12345


def bootstrap_ci(x: np.ndarray, n: int = BOOT_N, seed: int = BOOT_SEED,
                 level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean over seeds (fixed RNG). NaN for < 2 values."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(n, x.size))].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def bootstrap_diff_ci(a: np.ndarray, b: np.ndarray, n: int = BOOT_N, seed: int = BOOT_SEED,
                      level: float = 0.95) -> tuple[float, float, float]:
    """(mean(a) - mean(b), CI low, CI high), resampling seeds of each group independently."""
    a = np.asarray(a, float)[np.isfinite(a)]
    b = np.asarray(b, float)[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return float(a.mean() - b.mean()) if a.size and b.size else math.nan, math.nan, math.nan
    rng = np.random.default_rng(seed)
    da = a[rng.integers(0, a.size, size=(n, a.size))].mean(axis=1)
    db = b[rng.integers(0, b.size, size=(n, b.size))].mean(axis=1)
    lo, hi = np.quantile(da - db, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(a.mean() - b.mean()), float(lo), float(hi)


def load_metrics(eval_dirs: list[Path]) -> pd.DataFrame:
    """Concatenate ``metrics.csv`` of eval dirs (column ``eval_dir`` added)."""
    frames = []
    for d in eval_dirs:
        f = pd.read_csv(Path(d) / "metrics.csv")
        f["eval_dir"] = str(d)
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    df["success"] = df["success"].astype(str).str.lower().isin(["true", "1", "1.0"])
    return df


def seed_table(df: pd.DataFrame, setting: str = "nominal", which: str = "final") -> pd.DataFrame:
    """One row per RL training run: means over eval episodes of ``setting``. Crashed runs
    (status != done) appear with NaN metrics."""
    rl = df[(df["algo"].fillna("") != "") & (df["which"].fillna("") == which)]
    crashed = rl[rl["status"] != "done"].drop_duplicates("run_id")
    ok = rl[(rl["status"] == "done") & (rl["setting"].astype(str).str.startswith(setting))]
    keys = ["run_name", "algo", "variant", "reward_hash", "run_id", "train_seed"]
    num = [c for c in (*MAIN_COLS, "pulse_split_err_s", "residual_ratio_zv", "env_steps",
                       "wall_clock_h") if c in ok.columns]
    agg = ok.groupby(keys, dropna=False)[num].mean(numeric_only=False).reset_index()
    agg["success"] = ok.groupby(keys, dropna=False)["success"].mean().to_numpy()
    agg["status"] = "done"
    if len(crashed):
        c = crashed[keys].copy()
        c["status"] = crashed["status"].to_numpy()
        agg = pd.concat([agg, c], ignore_index=True)
    agg["train_seed"] = pd.to_numeric(agg["train_seed"]).astype("Int64")
    return agg.sort_values(["run_name", "train_seed"]).reset_index(drop=True)


def baseline_table(df: pd.DataFrame, setting: str = "nominal") -> pd.DataFrame:
    """Baseline rows (one per controller and variant; identical across reward configs)."""
    b = df[(df["algo"].fillna("") == "") & (df["setting"] == setting)]
    cols = [c for c in MAIN_COLS if c in b.columns]
    out = b.groupby(["controller", "variant"], sort=False)[cols].mean(numeric_only=False)
    out["success"] = b.groupby(["controller", "variant"], sort=False)["success"].mean()
    return out.reset_index()


def group_summary(seeds: pd.DataFrame) -> pd.DataFrame:
    """Mean, std, min, median, max per group + n_success_seeds and 95% bootstrap CIs."""
    rows = []
    for name, g in seeds.groupby("run_name", sort=False):
        done = g[g["status"] == "done"]
        r: dict[str, Any] = {"run_name": name, "algo": g["algo"].iloc[0],
                             "variant": g["variant"].iloc[0],
                             "reward_hash": g["reward_hash"].iloc[0],
                             "n_seeds": len(g), "n_crashed": int((g["status"] != "done").sum()),
                             "n_success_seeds": int((done["success"] >= 1.0).sum())}
        for c in MAIN_COLS:
            if c not in done:
                continue
            v = done[c].astype(float)
            r[f"{c}_mean"], r[f"{c}_std"] = v.mean(), v.std(ddof=1) if len(v) > 1 else math.nan
            r[f"{c}_min"], r[f"{c}_median"], r[f"{c}_max"] = v.min(), v.median(), v.max()
        for c in CI_COLS:
            lo, hi = bootstrap_ci(done[c].to_numpy(float)) if c in done else (math.nan,) * 2
            r[f"{c}_ci_lo"], r[f"{c}_ci_hi"] = lo, hi
        for c in ("env_steps", "wall_clock_h"):
            if c in done:
                r[c] = done[c].astype(float).mean()
        rows.append(r)
    return pd.DataFrame(rows)


def offnominal_table(df: pd.DataFrame, which: str = "final") -> pd.DataFrame:
    """Residual vs omega ratio: RL groups (mean, std over seeds) and baselines."""
    off = df[df["setting"] == "off_nominal"].copy()
    off["group"] = np.where(off["algo"].fillna("") != "", off["run_name"], off["controller"])
    off = off[(off["algo"].fillna("") == "") | (off["which"] == which)]
    per = off.groupby(["group", "run_id", "omega_ratio"], dropna=False)["residual_max_deg"].mean()
    per = per.reset_index()
    return (per.groupby(["group", "omega_ratio"])["residual_max_deg"]
            .agg(["mean", "std", "count"]).reset_index())


def steps_to_first_success(run_dir: Path, threshold: float = 0.8) -> float:
    """First eval timestep with success rate >= threshold (NaN if never)."""
    p = Path(run_dir) / "eval" / "eval_log.csv"
    if not p.exists():
        return math.nan
    e = pd.read_csv(p)
    hit = e[e["success"] >= threshold]
    return float(hit["timesteps"].iloc[0]) if len(hit) else math.nan


def failure_flags(seeds: pd.DataFrame, best: pd.DataFrame, run_dirs: dict[str, Path],
                  tol_pos: float = 0.02, tol_vel: float = 0.05, tol_res_deg: float = 0.5
                  ) -> pd.DataFrame:
    """Automatic failure / reward-hacking flags per training run (one row per flag)."""
    flags = []

    def add(r: pd.Series, flag: str, detail: str) -> None:
        flags.append({"run_name": r["run_name"], "train_seed": r["train_seed"],
                      "run_id": r["run_id"], "flag": flag, "detail": detail})

    best_res = best.set_index("run_id")["residual_max_deg"] if len(best) else pd.Series()
    for _, r in seeds.iterrows():
        if r["status"] != "done":
            add(r, "crashed", f"status={r['status']}")
            continue
        pe, vb, res = abs(r["pos_err_m"]), abs(r["v_brake_mps"]), r["residual_max_deg"]
        if pe <= tol_pos and vb <= tol_vel and res > tol_res_deg:
            add(r, "arrives_swinging", f"residual {res:.3f} deg")
        if pe > 10 * tol_pos:
            add(r, "creep_no_go", f"|pos_err| {pe:.3f} m")
        if r["sat_frac_i"] > 0.2:
            add(r, "bang_bang", f"sat_frac_i {r['sat_frac_i']:.2f}")
        rd = run_dirs.get(r["run_id"])
        factor = math.nan
        if rd is not None and (rd / "env_config.yaml").exists():
            import yaml

            ec = yaml.safe_load((rd / "env_config.yaml").read_text(encoding="utf-8"))
            factor = float(ec["reward"]["energy_budget"]["factor"])
        if r["success"] >= 1.0 and math.isfinite(factor) and r["E_ratio_zv"] > factor + 1e-6:
            add(r, "budget_cheat", f"E/E_ZV {r['E_ratio_zv']:.3f} > {factor}")
        if r["run_id"] in best_res.index:
            b = float(best_res.loc[r["run_id"]])
            if math.isfinite(b) and b > 0 and res > 2 * b:
                add(r, "seed_collapse", f"final {res:.3f} vs best {b:.3f} deg")
        if rd is not None:
            meta = load_json(rd / "meta.json") if (rd / "meta.json").exists() else {}
            w = meta.get("warmup_failure_rate")
            if w is not None and w == w and w > 0.9:
                add(r, "warmup_failures", f"warm-up failure rate {w:.2f}")
            ev = rd / "eval" / "eval_log.csv"
            if ev.exists():
                e = pd.read_csv(ev)
                if len(e) and np.isfinite(e["q_init"].iloc[-1]):
                    q, ret = float(e["q_init"].iloc[-1]), float(e["return_init"].iloc[-1])
                    if q - ret > 0.5 * abs(ret):
                        add(r, "q_overestimation", f"Q {q:.2f} vs return {ret:.2f}")
            prog = rd / "progress.csv"
            if prog.exists():
                pr = pd.read_csv(prog, usecols=lambda c: c == "train/failure_rate")
                if "train/failure_rate" in pr and pr["train/failure_rate"].max() > 0.5:
                    add(r, "training_failures",
                        f"max rolling failure rate {pr['train/failure_rate'].max():.2f}")
    return pd.DataFrame(flags, columns=["run_name", "train_seed", "run_id", "flag", "detail"])
