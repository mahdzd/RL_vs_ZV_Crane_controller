"""Per-arm statistics and pre-registered comparisons (final-review plan 4.2.7, D-045..D-048).

Reads the per-seed tables written by `scripts/p2_analysis.py` (z_matrix_*.csv), merges arms that
appear in several files (later file wins for a repeated seed), and writes results/final/stats.md:
Wilson 95 % CI of the final and best-checkpoint deterministic primary success (stopped seeds =
failures), the stochastic success rate, median / IQR of log10 residual and of E/E_ZV over
non-stopped seeds, watchdog stops, and for each comparison a two-sided Fisher exact test on the
final success counts and a two-sided Mann-Whitney U test on log10 residual (stopped seeds ranked
worst).

Usage:
    python scripts/stats_summary.py [--csv results/phase2/z_matrix_*.csv ...] [--out results/final]
"""

from __future__ import annotations

import argparse
import glob
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu

from crane_rl.analysis.tables import md_table

DEFAULT_CSV = ["results/phase2/z_matrix_ppo_all10.csv", "results/phase2/z_matrix_sac_all10.csv",
               "results/phase2/z_matrix_d044.csv", "results/phase2/z_matrix_final.csv",
               "results/phase2/z_matrix_d053.csv"]
COMPARISONS = [("P2-Z2", "P2-Z4"), ("P2-Z1", "P2-Z4"), ("P2-Z3", "P2-Z4"), ("P2-N", "P2-Z4"),
               ("P2-SN", "P2-S4"), ("P2-S3", "P2-S4"), ("P2-S1", "P2-S4"),
               ("T3", "P2-SN"), ("T1", "P2-SN"), ("T4", "P2-SN"), ("T2", "T1"), ("T2o", "T2"),
               ("T5", "T1"), ("T3", "T1"), ("P1", "P2-Z2"),
               ("T6", "T3"), ("P6", "P6c"), ("P7", "P2-Z2"),
               ("R1", "P6c"), ("P7L", "P7"), ("Z2L", "P2-Z2"), ("R2", "R1")]


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for k successes out of n."""
    if n == 0:
        return math.nan, math.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def _bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().eq("true")


def load(paths: list[str]) -> pd.DataFrame:
    """Concatenate per-seed tables; for a repeated (arm, seed, model) the later file wins."""
    frames = []
    for i, p in enumerate(paths):
        for m in sorted(glob.glob(p)):
            f = pd.read_csv(m)
            f["_order"] = i
            frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("_order").drop_duplicates(["arm", "seed", "model"], keep="last")
    df["stopped"] = df["status"].astype(str).eq("stopped")
    df["primary"] = _bool(df["det_primary"]) & ~df["stopped"]
    th = pd.to_numeric(df.get("det_theta"), errors="coerce")
    df["log_res"] = np.where(df["stopped"] | th.isna(), np.inf, np.log10(th.clip(lower=1e-4)))
    df["E"] = pd.to_numeric(df.get("det_E"), errors="coerce").where(~df["stopped"])
    return df


def arm_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per arm (final model) with success CIs and continuous summaries."""
    rows = []
    for arm, g in df[df["model"] == "final"].groupby("arm", sort=False):
        n, k = len(g), int(g["primary"].sum())
        b = df[(df["arm"] == arm) & (df["model"] == "best")]
        kb = int(b["primary"].sum()) if len(b) else math.nan
        lo, hi = wilson(k, n)
        fin = g["log_res"][np.isfinite(g["log_res"])]
        res = 10 ** fin
        rows.append({"arm": arm, "seeds": n, "final_success": f"{k}/{n}",
                     "wilson95": f"{lo:.2f}-{hi:.2f}",
                     "best_ckpt_success": f"{kb}/{len(b)}" if len(b) else "-",
                     "stochastic_rate": float(pd.to_numeric(g["sto_primary_rate"],
                                                            errors="coerce").mean()),
                     "residual_median_deg": float(res.median()) if len(res) else math.nan,
                     "residual_IQR_deg": (f"{res.quantile(0.25):.3f}-{res.quantile(0.75):.3f}"
                                          if len(res) else "-"),
                     "E_median": float(g["E"].median()),
                     "stops": int(g["stopped"].sum())})
    return pd.DataFrame(rows)


def compare(df: pd.DataFrame, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """Fisher exact (final success) and Mann-Whitney U (log10 residual) for each pair."""
    fin = df[df["model"] == "final"]
    rows = []
    for a, b in pairs:
        ga, gb = fin[fin["arm"] == a], fin[fin["arm"] == b]
        if not len(ga) or not len(gb):
            continue
        ka, kb = int(ga["primary"].sum()), int(gb["primary"].sum())
        _, pf = fisher_exact([[ka, len(ga) - ka], [kb, len(gb) - kb]])
        xa = ga["log_res"].replace(np.inf, 99.0).to_numpy()
        xb = gb["log_res"].replace(np.inf, 99.0).to_numpy()
        try:
            pm = float(mannwhitneyu(xa, xb, alternative="two-sided").pvalue)
        except ValueError:
            pm = math.nan
        rows.append({"comparison": f"{a} vs {b}", "success": f"{ka}/{len(ga)} vs {kb}/{len(gb)}",
                     "fisher_p": float(pf), "median_log10_res": f"{np.median(xa):.2f} vs "
                     f"{np.median(xb):.2f}", "mannwhitney_p": pm})
    return pd.DataFrame(rows)


def main() -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", nargs="+", default=DEFAULT_CSV)
    ap.add_argument("--out", default="results/final")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load(args.csv)
    at, ct = arm_table(df), compare(df, COMPARISONS)
    at.to_csv(out / "stats_arms.csv", index=False)
    ct.to_csv(out / "stats_comparisons.csv", index=False)
    text = ["# Statistics per arm and pre-registered comparisons", "",
            "Generated by `scripts/stats_summary.py` from " + ", ".join(f"`{p}`" for p in args.csv)
            + ". Deterministic primary success (D-034) of the final models on the nominal plant; "
            "stopped seeds count as failures and are ranked worst in the Mann-Whitney test "
            "(log10 median shown as 99.00 when more than half of the seeds stopped). Residual "
            "medians / IQR and E medians over non-stopped seeds. Two-sided tests, no multiplicity "
            "correction (counts of 3-10 seeds: read p-values as descriptive). Caution: parked seeds "
            "(no motion) have small residuals, so the residual test alone can favour parking; read "
            "it together with the success counts and E.", "",
            "## Arms", "", md_table(at, "{:.3f}"), "", "## Comparisons", "",
            md_table(ct, "{:.3f}")]
    (out / "stats.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
