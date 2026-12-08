"""D-053 analysis (final-training-plan Section 5). Writes results/d053/.

Block A (SAC energy fine-tunes E1 / E2): per run the start model, the pre-registered final model
(last checkpoint with primary success) and the plain final model, each 1 deterministic + 100
stochastic nominal episodes; paired Wilcoxon on E/E_ZV per arm; energy-Pareto figure.
Block B (PPO R1 / P7L): per seed 1 deterministic + 100 stochastic episodes in the training
wrapper chain (R1 needs its base-command wrapper); Wilson CI, Fisher vs control (P6c 0/10,
P7 0/10), Mann-Whitney on log10 residual; R1 shaping analysis (zero location / order / band,
normalized L2 distance and correlation of the achieved acceleration to the unshaped and the
ZV-shaped base, L sweep 0.8-1.2); P7L stall location vs P7.

Usage:
    python scripts/d053_analysis.py
"""

from __future__ import annotations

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
import yaml  # noqa: E402
from scipy.stats import fisher_exact, mannwhitneyu, wilcoxon  # noqa: E402

from crane_rl.analysis import mechanism as M  # noqa: E402
from crane_rl.analysis.metrics import episode_metrics  # noqa: E402
from crane_rl.analysis.tables import md_table  # noqa: E402
from crane_rl.analysis.tools import rollout_obs  # noqa: E402
from crane_rl.config import compute_derived, load_env_config  # noqa: E402
from crane_rl.training.factory import make_env  # noqa: E402

OUT = Path("results/d053")
N_STO = 100
BLOCK_A = "runs/20261206-0120*_E[12]_ft_*"


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval."""
    if n == 0:
        return math.nan, math.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def primary(m: dict, task) -> bool:  # noqa: ANN001
    """D-034 primary success (energy at 1.2 x E_ZV)."""
    return (m["failure"] is None and abs(m["pos_err_m"]) <= task.tol_pos
            and abs(m["v_brake_mps"]) <= task.tol_vel
            and m["residual_deg"] <= task.tol_residual_deg and m["E_ratio_zv"] <= 1.2)


def evaluate(model, cfg, base_command=None, n_sto: int = N_STO) -> dict:  # noqa: ANN001
    """1 deterministic + n_sto stochastic nominal episodes (in the training action chain)."""
    def env():
        return make_env(cfg, record=True, **({"base_command": base_command}
                                             if base_command else {}))()

    tr, _ = rollout_obs(env(), model, 2999, None, True)
    m = episode_metrics(tr, cfg.sim.dt_ctrl)
    sto = []
    for k in range(n_sto):
        trs, _ = rollout_obs(env(), model, 3000 + k, None, False)
        sto.append(primary(episode_metrics(trs, cfg.sim.dt_ctrl), cfg.task))
    return {"e_x": m["pos_err_m"], "v_b": m["v_brake_mps"], "residual_deg": m["residual_deg"],
            "E_ratio_zv": m["E_ratio_zv"], "primary": primary(m, cfg.task),
            "zv_comparable": primary(m, cfg.task) and m["residual_deg"] <= 0.1424,
            "failed": m["failure"] is not None, "sto_rate": float(np.mean(sto)), "_tr": tr}


def block_a() -> list[str]:  # noqa: PLR0915
    """Energy fine-tunes."""
    from stable_baselines3 import SAC

    rows, evs = [], {}
    for d in sorted(glob.glob(BLOCK_A)):
        d = Path(d)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        ev = pd.read_csv(d / "eval.csv")
        evs[d.name] = (meta, ev)
        src = sorted(glob.glob(f"runs/*_{meta['src_run'].split('_', 1)[1]}"))
        src = [s for s in src if "_ft_" not in s][-1]
        cfg = load_env_config(Path(src) / "env_config.yaml")
        ok = ev[ev["primary"].astype(str).str.lower() == "true"]
        last_ok = int(ok["step"].max()) if len(ok) else None
        ckpts = sorted((d / "checkpoints").glob("model_*.zip"),
                       key=lambda p: int(p.stem.split("_")[1]))
        final_path = d / "final_model.zip"
        truncated = meta.get("status") != "done"
        if not final_path.exists():
            final_path = ckpts[-1]
        res = {"run": d.name, "arm": meta["arm"], "start": meta["src_run"].split("_", 1)[1],
               "truncated": truncated, "last_step": int(ev["step"].max())}
        src_zip = Path(src) / "final_model.zip"

        def load_ft(path: Path, src_zip: Path = src_zip):  # noqa: ANN202
            # fine-tune saves lack the entropy optimizer (ent_coef was frozen): load the source
            # model's structure, then the fine-tuned weights
            m = SAC.load(src_zip, device="cpu")
            m.set_parameters(str(path), exact_match=False, device="cpu")
            return m

        start = evaluate(SAC.load(src_zip, device="cpu"), cfg)
        sel = (evaluate(load_ft(d / "checkpoints" / f"model_{last_ok}.zip"), cfg)
               if last_ok is not None else None)
        plain = evaluate(load_ft(final_path), cfg)
        for tag, e in (("start", start), ("final", sel), ("plain", plain)):
            for k in ("e_x", "residual_deg", "E_ratio_zv", "primary", "sto_rate"):
                res[f"{tag}_{k}"] = (e[k] if e is not None else math.nan)
        res["final_step"] = last_ok
        rows.append(res)
        print("A", d.name, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "energy_runs.csv", index=False)
    lines = ["# D-053 Block A: energy fine-tunes", "",
             "Start = source model; final = pre-registered (last checkpoint with primary success; "
             "NaN if none); plain = last model (truncated runs: last checkpoint). 1 deterministic "
             "+ 100 stochastic nominal episodes each; E/E_ZV and residual from the deterministic "
             "episode.", "",
             md_table(df[["arm", "start", "final_step", "truncated", "start_E_ratio_zv",
                          "final_E_ratio_zv", "plain_E_ratio_zv", "start_residual_deg",
                          "final_residual_deg", "plain_residual_deg", "final_primary",
                          "final_sto_rate", "plain_primary"]], "{:.3f}"), ""]
    verdict = []
    for arm in ("E1", "E2"):
        g = df[df["arm"] == arm]
        fin = g["final_E_ratio_zv"].fillna(g["start_E_ratio_zv"])  # no success: no improvement
        try:
            p = float(wilcoxon(g["start_E_ratio_zv"], fin, alternative="two-sided").pvalue)
        except ValueError:
            p = math.nan
        kept = g[g["final_primary"] == True]  # noqa: E712
        best = float(kept["final_E_ratio_zv"].min()) if len(kept) else math.nan
        moves = (np.median(fin) < np.median(g["start_E_ratio_zv"])) and p < 0.05
        verdict.append({"arm": arm, "n": len(g), "median_start": float(np.median(g["start_E_ratio_zv"])),
                        "median_final": float(np.median(fin)), "wilcoxon_p": p,
                        "moves_toward_front": bool(moves),
                        "best_E_with_success": best,
                        "approaches (<=0.85)": bool(best <= 0.85) if np.isfinite(best) else False,
                        "reaches (<=0.76)": bool(best <= 0.76) if np.isfinite(best) else False})
    vd = pd.DataFrame(verdict)
    lines += ["## Pre-registered decision rules (Q-E)", "", md_table(vd, "{:.3f}"), ""]
    if (df["arm"] == "E1").any() and (df["arm"] == "E2").any():
        m = df.pivot_table(index="start", columns="arm", values="final_E_ratio_zv")
        lines += ["E1 vs E2 (final E/E_ZV per starting checkpoint, descriptive):", "",
                  md_table(m.reset_index(), "{:.3f}"), ""]
    (OUT / "energy_table.md").write_text("\n".join(lines), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7, 4.4))
    front = pd.read_csv("results/oc/front.csv")
    fr = front[front["env_success"] == True].sort_values("env_E_ratio_zv")  # noqa: E712
    ax.plot(fr["env_E_ratio_zv"], fr["env_residual_deg"].clip(lower=1e-3), "k-", lw=1.2,
            label="OC front")
    ax.plot([1.0], [0.071], "s", color="#1F5FBF", ms=7, label="ZV")
    ax.plot([0.92], [0.026], "s", color="#2E7D32", ms=7, label="ZVD (8.5 s)")
    cmap = plt.get_cmap("tab10")
    starts = sorted({m["src_run"].split("_", 1)[1] for m, _ in evs.values()})
    for name, (meta, ev) in evs.items():
        c = cmap(starts.index(meta["src_run"].split("_", 1)[1]))
        ls = "-" if meta["arm"] == "E1" else ":"
        ax.plot(ev["E_ratio_zv"], ev["residual_deg"].clip(lower=1e-3), ls, color=c, alpha=0.35,
                lw=0.8)
        ok = ev[ev["primary"].astype(str).str.lower() == "true"]
        ax.plot(ev["E_ratio_zv"].iloc[0], max(ev["residual_deg"].iloc[0], 1e-3), "o", mfc="none",
                color=c, ms=6)
        if len(ok):
            mk = "o" if meta["arm"] == "E1" else "D"
            ax.plot(ok["E_ratio_zv"].iloc[-1], max(ok["residual_deg"].iloc[-1], 1e-3), mk,
                    color=c, ms=6)
    for s in starts:
        ax.plot([], [], "o", color=cmap(starts.index(s)), label=s.replace("T3_sac_sn_swingshaping", "T3").replace(
            "P2-", "").replace("_sac", ""))
    ax.axhline(0.5, color="k", lw=0.6, ls="--")
    ax.axvline(1.2, color="k", lw=0.6, ls="--")
    ax.set_yscale("log")
    ax.set_xlabel(r"$E/E_\mathrm{ZV}$")
    ax.set_ylabel("residual swing [deg]")
    ax.set_title("Energy fine-tuning: hollow = start, filled = last success (E1 circle, E2 "
                 "diamond)", fontsize=8)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"energy_pareto.{ext}", dpi=160)
    plt.close(fig)
    return lines


def col(g: pd.DataFrame, name: str) -> pd.Series:
    """Numeric column, NaN if absent."""
    return pd.to_numeric(g[name], errors="coerce") if name in g else pd.Series(np.nan,
                                                                                index=g.index)


def ppo_runs(arm: str) -> list[Path]:
    """Run dirs of a D-053 PPO arm (latest per seed)."""
    out = {}
    for p in sorted(glob.glob(f"runs/20261206-*_{arm}_ppo_*_s*")):
        out[int(p.rsplit("_s", 1)[1])] = Path(p)
    return [out[s] for s in sorted(out)]


def block_b() -> list[str]:  # noqa: PLR0915
    """R1 and P7L."""
    from crane_rl.training.algos import load_model

    rows, trs = [], {}
    for arm in ("R1", "P7L", "Z2L", "R2"):
        for run in ppo_runs(arm):
            meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
            tc = yaml.safe_load((run / "train_config.yaml").read_text(encoding="utf-8"))
            cfg = load_env_config(run / "env_config.yaml")
            status = meta.get("status")
            row = {"arm": arm, "seed": int(run.name.rsplit("_s", 1)[1]), "status": status,
                   "stop": meta.get("stop_reason", "")}
            mp = run / "final_model.zip"
            if status in ("stopped", "crashed", "running") or not mp.exists():
                row.update({"primary": False, "truncated": status == "running"})
            else:
                e = evaluate(load_model(run), cfg, tc.get("base_command"))
                trs[(arm, row["seed"])] = (e.pop("_tr"), cfg, run, tc)
                row.update(e)
            rows.append(row)
            print("B", run.name, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ppo_runs.csv", index=False)
    lines = ["# D-053 Block B: R1 and P7L", "", md_table(df, "{:.4f}"), ""]
    r1 = df[df["arm"] == "R1"]
    ctrl = {"R1": ("P6c", 0, 10), "P7L": ("P7", 0, 10), "Z2L": ("P2-Z2", 6, 10),
            "R2": ("R1", int(r1["primary"].fillna(False).sum()), len(r1))}
    old = pd.read_csv("results/phase2/z_matrix_final.csv")
    old = old[old["model"] == "final"]
    summ = []
    for arm, (cname, kc, nc) in ctrl.items():
        g = df[df["arm"] == arm]
        if not len(g):
            continue
        n, k = len(g), int(g["primary"].fillna(False).sum())
        lo, hi = wilson(k, n)
        pf = float(fisher_exact([[k, n - k], [kc, nc - kc]])[1]) if n else math.nan
        oc = old[old["arm"] == cname] if cname != "R1" else r1.rename(
            columns={"residual_deg": "det_theta", "e_x": "det_e_x"})
        if cname == "P2-Z2":
            z = pd.read_csv("results/phase2/z_matrix_ppo_all10.csv")
            oc = z[(z["arm"] == "P2-Z2") & (z["model"] == "final")]
        xa = np.log10(col(g, "residual_deg").fillna(1e4))
        xb = np.log10(pd.to_numeric(oc["det_theta"], errors="coerce").fillna(1e4))
        try:
            pm = float(mannwhitneyu(xa, xb, alternative="two-sided").pvalue)
        except ValueError:
            pm = math.nan
        summ.append({"arm": arm, "success": f"{k}/{n}", "wilson95": f"{lo:.2f}-{hi:.2f}",
                     "control": f"{cname} {kc}/{nc}", "fisher_p": pf, "mannwhitney_p": pm,
                     "mean_final_e_x": float(col(g, "e_x").mean()),
                     "control_mean_e_x": float(oc["det_e_x"].mean()),
                     "stochastic_rate": float(col(g, "sto_rate").mean())})
    sdf = pd.DataFrame(summ)
    r1k = int(df[df["arm"] == "R1"]["primary"].fillna(False).sum())
    p7k = int(df[df["arm"] == "P7L"]["primary"].fillna(False).sum())
    lines += ["## Pre-registered decision rules", "", md_table(sdf, "{:.3f}"), "",
              f"- R1 'residual RL overcomes parking' (>= 5/10): **{'met' if r1k >= 5 else ('suggestive (4)' if r1k == 4 else 'not met')}**.",
              f"- P7L 'trap is a credit-horizon effect' (>= 5/10): **{'met' if p7k >= 5 else 'not met'}**.", ""]

    # R1 shaping analysis
    base = np.load("configs/base_commands/base_accelerations.npz")
    a_u, a_z, dt = base["unshaped"], base["zv"], float(base["dt"])
    wn = compute_derived(load_env_config("configs/env/crane_nominal.yaml")).omega_n_nominal
    sh_rows = []
    ratios = np.linspace(0.6, 1.4, 321)
    fig1, ax1 = plt.subplots(figsize=(7, 3.4))
    fig2, ax2 = plt.subplots(figsize=(7, 3.4))
    t = np.arange(len(a_u)) * dt
    ax1.plot(t, a_u, color="#777777", lw=1, label="unshaped base")
    ax1.plot(t[:len(a_z)], a_z, color="#1F5FBF", lw=1, label="ZV-shaped base")
    ax2.plot(ratios, np.degrees(M.predicted_residual(a_u, dt, ratios * wn)), color="#777777",
             label="unshaped base")
    ax2.plot(ratios, np.degrees(M.predicted_residual(a_z, dt, ratios * wn)), color="#1F5FBF",
             label="ZV-shaped base")
    for (arm, seed), (tr, cfg, run, tc) in sorted(trs.items()):
        if arm != "R1":
            continue
        a, _ = M.full_acceleration(tr)
        nm = M.notch_metrics(a, dt, wn)
        n = min(len(a), len(a_u), len(a_z))
        du = float(np.linalg.norm(a[:n] - a_u[:n]) / np.linalg.norm(a_u[:n]))
        dz = float(np.linalg.norm(a[:n] - a_z[:n]) / np.linalg.norm(a_z[:n]))
        row = df[(df["arm"] == "R1") & (df["seed"] == seed)].iloc[0]
        sweep = {}
        from crane_rl.training.algos import load_model

        model = load_model(run)
        for r in (0.8, 0.9, 1.1, 1.2):
            env = make_env(cfg, record=True, base_command=tc["base_command"])()
            trl, _ = rollout_obs(env, model, 2999, {"params": {"l": cfg.plant.l * r}}, True)
            sweep[f"res_L{r}"] = episode_metrics(trl, cfg.sim.dt_ctrl)["residual_deg"]
        sh_rows.append({"seed": seed, "primary": bool(row["primary"]),
                        "residual_deg": row["residual_deg"], "zero": nm["centre"],
                        "zero_within_5pct": abs(nm["centre"] - 1.0) <= 0.05,
                        "zero_order": nm["zero_order"], "band": nm["band_width"],
                        "L2_to_unshaped": du, "L2_to_ZV": dz,
                        "corr_unshaped": float(np.corrcoef(a[:n], a_u[:n])[0, 1]),
                        "corr_ZV": float(np.corrcoef(a[:n], a_z[:n])[0, 1]),
                        "closer_to_ZV": dz < du, **sweep})
        if row["primary"]:
            ax1.plot(t[:len(a)], a, lw=0.8, alpha=0.8, label=f"R1 s{seed}")
            ax2.plot(ratios, np.degrees(M.predicted_residual(a, dt, ratios * wn)), "--", lw=1,
                     label=f"R1 s{seed}")
    for ax, fig, name, xl, yl in ((ax1, fig1, "r1_accel", "t [s]", r"$\ddot x$ [m/s$^2$]"),
                                  (ax2, fig2, "r1_spectrum", r"$\omega/\omega_n$",
                                   "predicted residual R [deg]")):
        if name == "r1_spectrum":
            ax.set_yscale("log")
            ax.axhline(0.5, color="k", lw=0.6, ls="--")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=6, ncol=2)
        fig.tight_layout()
        fig.savefig(OUT / f"{name}.png", dpi=160)
        plt.close(fig)
    shdf = pd.DataFrame(sh_rows)
    shaped = shdf[shdf["primary"] & shdf["zero_within_5pct"] & shdf["closer_to_ZV"]] if len(
        shdf) else shdf
    r1_lines = ["# D-053 R1: does a time-only agent shape an unshaped command?", "",
                "Base: unshaped trapezoid stretched to 8.5 s (2.38 deg, zero at 0.87 omega_n); "
                "target: ZV-shaped base (0.068 deg, zero at 1.006 omega_n). Achieved acceleration "
                "includes the brake impulse. Normalized L2 distance to each base.", "",
                md_table(shdf, "{:.3f}") if len(shdf) else "no completed R1 runs", "",
                f"Rule 'RL learned to shape the unshaped command' (successful seeds with a zero "
                f"within +-5 % of omega_n and closer to the ZV-shaped base): "
                f"**{len(shaped)} of {int(shdf['primary'].sum()) if len(shdf) else 0} successful "
                f"seeds**.", "", "Figures: `r1_accel.png`, `r1_spectrum.png`."]
    (OUT / "r1_shaping.md").write_text("\n".join(r1_lines), encoding="utf-8")
    p7 = df[df["arm"] == "P7L"]
    p7_lines = ["# D-053 P7L: is the PPO swing-shaping trap a credit-horizon effect?", "",
                "Step 0.1 (`results/final/p7_check.md`): no bug (telescoping exact; the stall "
                "scores below a success). Figure `results/final/p7_trap.png`.", "",
                md_table(p7, "{:.4f}") if len(p7) else "no P7L runs", "",
                md_table(sdf[sdf["arm"] == "P7L"], "{:.3f}")]
    (OUT / "p7_trap.md").write_text("\n".join(p7_lines), encoding="utf-8")
    return lines


def main() -> int:
    """Entry point."""
    warnings.filterwarnings("ignore")
    import torch

    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    la = block_a()
    lb = block_b()
    text = ["# D-053 summary (final training block)", "",
            "See `energy_table.md`, `energy_pareto.png`, `r1_shaping.md`, `p7_trap.md`.", ""]
    text += la[2:] + lb[2:]
    (OUT / "summary.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
