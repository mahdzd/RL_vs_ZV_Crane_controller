"""Phase 2 plan, Section 5 analysis (D-042). Writes results/phase2/z_matrix_<block>.md/.csv and
learning-curve plots.

Usage:
    python scripts/p2_analysis.py --block ppo     # arms P2-Z4, Z3, Z1, Z2, N
    python scripts/p2_analysis.py --block sac     # arms P2-S4, S3, S1, SN (+ the 500k checkpoint)

Per run: the final model, the best checkpoint (by primary success) and, for SAC, the 500k
checkpoint are each run once deterministically and 20 times stochastically (seeds 3000-3019) on
the nominal env. Stopped seeds count as failures for every model (D-042). Primary success =
D-034 (E <= 1.2 E_ZV); 1.1 E_ZV is only the v10.1 training reference.
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import math
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from crane_rl.analysis.metrics import episode_metrics  # noqa: E402
from crane_rl.analysis.tables import md_table  # noqa: E402
from crane_rl.analysis.tools import rollout_obs  # noqa: E402
from crane_rl.config import load_env_config  # noqa: E402
from crane_rl.envs.crane_env import CraneEnv  # noqa: E402

OUT = Path("results/phase2")
ARMS = {"ppo": ["P2-Z4", "P2-Z3", "P2-Z1", "P2-Z2", "P2-N"],
        "sac": ["P2-S4", "P2-S3", "P2-S1", "P2-SN"],
        "d044": ["PV11", "P1", "T1", "T2", "T2o", "T3", "T4", "T5"],
        "final": ["T3", "T6", "P6", "P6c", "P7", "D1"]}
ARM_LABEL = {"P2-Z4": "Z4 v6 (control)", "P2-Z3": "Z3 v6 + shaping", "P2-Z1": "Z1 v10.1",
             "P2-Z2": "Z2 v10.1 + shaping", "P2-N": "N v6 + log_std anneal",
             "P2-S4": "S4 v6 (control)", "P2-S3": "S3 v6 + shaping", "P2-S1": "S1 v10.1",
             "P2-SN": "SN v6 + target-entropy anneal",
             "PV11": "PPO v11 + shaping_x", "P1": "PPO Z2 trolley-only",
             "T1": "SAC SN trolley-only", "T2": "T1 + L random", "T2o": "T2 + oracle omega_n",
             "T3": "SAC SN + swing shaping", "T4": "SAC SN v6 x transit",
             "T5": "T1 + smoothness", "T6": "T3 time-only (SAC)",
             "P6": "PPO Z2 + swing, time-only, lambda 1", "P6c": "PPO Z2 time-only, lambda 1",
             "P7": "PPO Z2 + swing", "D1": "DDPG v6 + swing"}
ZV_ROWS = [{"arm": "ZV (reference)", "e_x": -0.002, "v_b": 0.009, "theta": 0.071, "E": 1.002},
           {"arm": "ZVD (reference)", "e_x": -0.003, "v_b": 0.002, "theta": 0.026, "E": 0.920}]


def runs_of(arm: str, seeds: list[int] | None = None) -> list[Path]:
    """Run dirs of an arm (one per seed, the latest if repeated)."""
    out = {}
    for p in sorted(glob.glob(f"runs/*_{arm}_*_s*")):
        s = int(p.rsplit("_s", 1)[1])
        if seeds is None or s in seeds:
            out[s] = Path(p)
    return [out[s] for s in sorted(out)]


def evaluate_model(run: Path, which: str, n_sto: int = 20) -> dict | None:
    """Deterministic + stochastic episodes of one model; None if the model file is missing."""
    from crane_rl.training.algos import load_model

    zp = (run / "checkpoints" / "model_500000_steps.zip" if which == "500k"
          else run / f"{which}_model.zip")
    if not zp.exists():
        return None
    model = load_model(zp)
    cfg = load_env_config(run / "env_config.yaml")
    # evaluate on the nominal plant even for runs trained with randomization (D-044 T2/T2o)
    cfg = dataclasses.replace(cfg, randomization=dataclasses.replace(cfg.randomization,
                                                                     enabled=False))

    def ep(seed: int, det: bool) -> dict:
        env = CraneEnv(cfg, record=True)
        tr, _ = rollout_obs(env, model, seed, None, det)
        m = episode_metrics(tr, cfg.sim.dt_ctrl)
        t = cfg.task
        return {"e_x": m["pos_err_m"], "v_b": abs(m["v_brake_mps"]), "theta": m["residual_deg"],
                "E": m["E_ratio_zv"], "primary": m["success"],
                "pass_x": abs(m["pos_err_m"]) <= t.tol_pos,
                "pass_v": abs(m["v_brake_mps"]) <= t.tol_vel,
                "pass_theta": m["failure"] is None and m["residual_deg"] <= t.tol_residual_deg,
                "pass_E": m["E_ratio_budget"] <= 1.0, "failed": m["failure"] is not None}

    det = ep(2999, True)
    sto = [ep(3000 + k, False) for k in range(n_sto)]
    return {"det": det, "sto_primary_rate": float(np.mean([s["primary"] for s in sto]))}


def score_v6_final(run: Path) -> float:
    """score_v6 of the last deterministic eval rows in eval.csv (mean)."""
    p = run / "eval.csv"
    if not p.exists():
        return math.nan
    ev = pd.read_csv(p)
    last = ev[(ev["step"] == ev["step"].max()) & (ev["mode"] == "det")]
    return float(last["score_v6"].mean())


def learning_curves(block: str) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for arm in ARMS[block]:
        frames = []
        for run in runs_of(arm):
            p = run / "eval.csv"
            if p.exists():
                ev = pd.read_csv(p)
                d = ev[ev["mode"] == "det"].groupby("step").agg(
                    progress=("progress", "mean"),
                    primary=("primary", lambda s: s.astype(str).str.lower().eq("true").mean()))
                frames.append(d)
        if not frames:
            continue
        allf = pd.concat(frames, axis=1, keys=range(len(frames)))
        for ax, key in zip(axs, ("progress", "primary"), strict=False):
            cols = [c for c in allf.columns if c[1] == key]
            ax.plot(allf.index / 1e6, allf[cols].mean(axis=1), label=ARM_LABEL[arm])
    axs[0].set_ylabel("deterministic progress (mean over seeds; stopped runs end early)")
    axs[1].set_ylabel("deterministic primary success (mean over seeds)")
    for ax in axs:
        ax.set_xlabel("env steps [M]")
        ax.grid(alpha=0.3)
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / f"learning_curves_{block}.png", dpi=140)
    fig.savefig(OUT / f"learning_curves_{block}.pdf")
    plt.close(fig)


def main() -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--block", choices=["ppo", "sac", "d044", "final"], required=True)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    import torch

    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    whichs = ["final", "best"] + (["500k"] if args.block in ("sac", "d044", "final") else [])
    rows = []
    for arm in ARMS[args.block]:
        for run in runs_of(arm, args.seeds):
            meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
            stopped = meta.get("status") == "stopped"
            for which in whichs:
                r = None if stopped else evaluate_model(run, which)
                row = {"arm": arm, "seed": int(run.name.rsplit("_s", 1)[1]), "model": which,
                       "status": meta.get("status"), "stop_label": meta.get("stop_reason", ""),
                       "score_v6": score_v6_final(run)}
                if r is None:
                    row.update({"det_primary": False, "sto_primary_rate": 0.0})
                else:
                    row.update({f"det_{k}": v for k, v in r["det"].items()})
                    row["sto_primary_rate"] = r["sto_primary_rate"]
                rows.append(row)
            print("evaluated", run.name, flush=True)
    df = pd.DataFrame(rows)
    tag = f"_{args.tag}" if args.tag else ""
    df.to_csv(OUT / f"z_matrix_{args.block}{tag}.csv", index=False)

    summ = []
    for arm in ARMS[args.block]:
        for which in whichs:
            g = df[(df["arm"] == arm) & (df["model"] == which)]
            if not len(g):
                continue
            ok = g[g["status"] != "stopped"]
            labels = g["stop_label"].replace("", np.nan).dropna().value_counts().to_dict()
            rec = {"arm": ARM_LABEL[arm], "model": which, "seeds": len(g),
                   "det_primary": f"{int(g['det_primary'].sum())}/{len(g)}",
                   "sto_primary_rate": float(g["sto_primary_rate"].mean()),
                   "stopped": ", ".join(f"{k} {v}" for k, v in labels.items()) or "-"}
            for c in ("pass_x", "pass_v", "pass_theta", "pass_E"):
                col = f"det_{c}"
                rec[c] = f"{int(ok[col].sum()) if col in ok else 0}/{len(g)}"
            for c, lab in (("det_e_x", "e_x"), ("det_v_b", "v_b"), ("det_theta", "theta"),
                           ("det_E", "E/E_ZV")):
                v = ok[c].astype(float) if c in ok else pd.Series(dtype=float)
                rec[f"{lab} median [range]"] = (f"{v.median():.3f} [{v.min():.3f}, {v.max():.3f}]"
                                                if len(v) else "-")
            rec["score_v6 median"] = float(g["score_v6"].median())
            summ.append(rec)
    sdf = pd.DataFrame(summ)
    learning_curves(args.block)
    text = [f"# Phase 2 / Section 5: {args.block.upper()} block results",
            "", "Generated by `scripts/p2_analysis.py`. Deterministic = 1 episode on the nominal "
            "env; stochastic = 20 episodes (seeds 3000-3019). Stopped seeds count as failures for "
            "every model (D-042). **Primary success = D-034 (E <= 1.2 E_ZV); 1.1 E_ZV is only the "
            "v10.1 training reference.** Pass columns count non-stopped seeds whose deterministic "
            "episode meets that criterion; medians/ranges are over non-stopped seeds.", "",
            md_table(sdf), "", "References (deterministic, nominal):", "",
            md_table(pd.DataFrame(ZV_ROWS)), "", "## Per seed", "",
            md_table(df), "", f"Learning curves: `learning_curves_{args.block}.png`."]
    (OUT / f"z_matrix_{args.block}{tag}.md").write_text("\n".join(text), encoding="utf-8")
    print(md_table(sdf[["arm", "model", "det_primary", "sto_primary_rate", "stopped"]]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
