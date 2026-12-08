"""D-055 analysis (overnight follow-ups). Writes results/d055/summary.md.

A1 (SAC, time-only actor + full-state critic + swing potential) and A2 (PPO, same policy):
success with Wilson CI, Fisher vs T6 0/5 and P6c 0/10. E3 (energy fine-tunes with automatic
entropy): start vs last successful checkpoint (as D-053). ROC (residual on the OC command,
trained with random L): nominal success with 100 stochastic episodes, E/E_ZV, and the cable-length
sweep 0.7-1.3 x (worst residual) vs OC open loop and OC+LQR.

Usage:
    python scripts/d055_analysis.py
"""

from __future__ import annotations

import dataclasses
import glob
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import fisher_exact

sys.path.insert(0, str(Path(__file__).parent))
import d053_analysis as D  # noqa: E402

from crane_rl.analysis.metrics import episode_metrics  # noqa: E402
from crane_rl.analysis.tables import md_table  # noqa: E402
from crane_rl.analysis.tools import rollout_obs  # noqa: E402
from crane_rl.config import load_env_config  # noqa: E402
from crane_rl.training.factory import make_env  # noqa: E402

OUT = Path("results/d055")
L_RATIOS = (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3)


def runs(arm: str) -> list[Path]:
    """Latest run dir per seed of a D-055 arm."""
    out = {}
    for p in sorted(glob.glob(f"runs/20261207-*_{arm}_*_s*")):
        out[int(p.rsplit("_s", 1)[1])] = Path(p)
    return [out[s] for s in sorted(out)]


def arm_eval(arm: str, sweep: bool = False) -> pd.DataFrame:
    """Final-model evaluation per seed (nominal plant, training action chain)."""
    from crane_rl.training.algos import load_model

    rows = []
    for run in runs(arm):
        meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
        tc = yaml.safe_load((run / "train_config.yaml").read_text(encoding="utf-8"))
        cfg = load_env_config(run / "env_config.yaml")
        cfg = dataclasses.replace(cfg, randomization=dataclasses.replace(cfg.randomization,
                                                                         enabled=False))
        row = {"arm": arm, "seed": int(run.name.rsplit("_s", 1)[1]), "status": meta.get("status"),
               "stop": meta.get("stop_reason", "")}
        if meta.get("status") != "done":
            row["primary"] = False
            rows.append(row)
            continue
        model = load_model(run)
        bc = tc.get("base_command")
        e = D.evaluate(model, cfg, bc)
        e.pop("_tr")
        row.update(e)
        if sweep:
            res = []
            for r in L_RATIOS:
                env = make_env(cfg, record=True, **({"base_command": bc} if bc else {}))()
                tr, _ = rollout_obs(env, model, 2999, {"params": {"l": cfg.plant.l * r}}, True)
                m = episode_metrics(tr, cfg.sim.dt_ctrl)
                res.append(m["residual_deg"] if m["failure"] is None else np.inf)
                row[f"res_L{r}"] = res[-1]
            row["worst_residual"] = float(max(res))
        rows.append(row)
        print(arm, run.name, flush=True)
    return pd.DataFrame(rows)


def main() -> int:
    """Entry point."""
    warnings.filterwarnings("ignore")
    import torch

    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    D.OUT = OUT
    D.BLOCK_A = "runs/20261207-*_E3_ft_*"
    text = ["# D-055 overnight follow-ups: results", ""]
    summ = []
    for arm, ctrl, kc, nc in (("A1", "T6 (time-only actor and critic)", 0, 5),
                              ("A2", "P6c (time-only actor and critic)", 0, 10),
                              ("ROC", "OC open loop (succeeds at nominal)", None, None)):
        df = arm_eval(arm, sweep=(arm == "ROC"))
        df.to_csv(OUT / f"{arm}.csv", index=False)
        n, k = len(df), int(df["primary"].fillna(False).sum())
        lo, hi = D.wilson(k, n)
        pf = float(fisher_exact([[k, n - k], [kc, nc - kc]])[1]) if kc is not None else np.nan
        summ.append({"arm": arm, "success": f"{k}/{n}", "wilson95": f"{lo:.2f}-{hi:.2f}",
                     "control": ctrl, "fisher_p": pf,
                     "median_E": float(pd.to_numeric(df.get("E_ratio_zv"), errors="coerce").median()),
                     "median_residual": float(pd.to_numeric(df.get("residual_deg"),
                                                            errors="coerce").median()),
                     "stochastic_rate": float(pd.to_numeric(df.get("sto_rate"),
                                                            errors="coerce").mean())})
        cols = [c for c in ("seed", "status", "stop", "e_x", "residual_deg", "E_ratio_zv",
                            "primary", "sto_rate", "worst_residual", "res_L0.7", "res_L1.3")
                if c in df]
        text += [f"## {arm}", "", md_table(df[cols], "{:.3f}"), ""]
    text = text[:2] + ["## Decision rules", "", md_table(pd.DataFrame(summ), "{:.3f}"), "",
                       "References over L 0.7-1.3 x (worst residual): OC open loop 1.82 deg, "
                       "OC+LQR 1.68 deg, ZV 1.60 deg, best SAC agents 0.30-0.43 deg.", ""] + text[2:]
    la = D.block_a()
    text += ["## E3 (energy fine-tunes with automatic entropy)", ""] + la[2:]
    (OUT / "summary.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
