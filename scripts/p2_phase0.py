"""Phase 2 plan, Phase 0 diagnostics (no training). Outputs go to results/phase2/.

Usage:
    python scripts/p2_phase0.py stochastic   # 2.1 stochastic vs deterministic on 5 checkpoints
    python scripts/p2_phase0.py rfail        # 2.3 stress policies -> E_max, worst arrival, R_fail
    python scripts/p2_phase0.py tpark        # 2.8 T_park from the v6 R6 eval logs
"""

from __future__ import annotations

import argparse
import glob
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from crane_rl.analysis.metrics import episode_metrics
from crane_rl.analysis.tables import md_table
from crane_rl.config import load_env_config
from crane_rl.envs.crane_env import CraneEnv

OUT = Path("results/phase2")
CKPTS = [("v9 Y3 PPO s0", "runs/*_Y3_ppo_v9_v6exp_s0"),
         ("v9 Y3 PPO s1", "runs/*_Y3_ppo_v9_v6exp_s1"),
         ("v6 PPO s1", "runs/*_R6_ppo_full_v6_s1"), ("v6 PPO s2", "runs/*_R6_ppo_full_v6_s2"),
         ("v6 SAC s3", "runs/*_V1_sac_full_v6_s3")]


def _episode(env, model, algo: str, seed: int, stochastic: bool) -> dict:
    """One episode; for PPO samples the raw Gaussian itself to measure clipping."""
    import torch

    base = env.unwrapped
    base.record = True
    obs, _ = env.reset(seed=seed)
    pol = getattr(model, "model", model)
    norm = model.normalize if hasattr(model, "normalize") else (lambda o: o)
    rng = torch.Generator().manual_seed(seed)
    n_out, mus, clipped, done = 0, [], [], False
    while not done:
        o = norm(obs)
        if algo == "ppo":
            ot = torch.as_tensor(np.asarray(o, dtype=np.float32)[None])
            with torch.no_grad():
                d = pol.policy.get_distribution(ot).distribution
                mu, sd = float(d.mean[0, 0]), float(d.stddev[0, 0])
            raw = mu + sd * float(torch.randn(1, generator=rng)) if stochastic else mu
            n_out += int(abs(raw) > 1.0)
            mus.append(mu)
            a = float(np.clip(raw, -1.0, 1.0))
        else:
            a = float(np.asarray(pol.predict(o, deterministic=not stochastic)[0]).reshape(-1)[0])
        clipped.append(a)
        obs, _, done, _, _ = env.step(np.array([a], dtype=np.float32))
    tr = base.get_trajectory()
    m = episode_metrics(tr, env.unwrapped.cfg.sim.dt_ctrl)
    return {"e_x_signed": m["pos_err_m"], "v_b": abs(m["v_brake_mps"]),
            "theta_res": m["residual_deg"], "E_ratio": m["E_ratio_zv"], "primary": m["success"],
            "frac_raw_outside": n_out / len(clipped) if algo == "ppo" else math.nan,
            "mean_clipped_a": float(np.mean(clipped)),
            "mean_mu": float(np.mean(mus)) if mus else math.nan}


def cmd_stochastic() -> None:
    from crane_rl.training.algos import load_model
    from crane_rl.utils.io import load_json

    rows, verdict = [], []
    for label, pat in CKPTS:
        run = sorted(glob.glob(pat))[0]
        algo = load_json(Path(run) / "meta.json")["algo"]
        cfg = load_env_config(Path(run) / "env_config.yaml")
        env = CraneEnv(cfg)
        model = load_model(run)
        det = _episode(env, model, algo, 999, False)
        st = pd.DataFrame([_episode(env, model, algo, s, True) for s in range(1000, 1020)])
        row = {"checkpoint": label, "det_e_x": det["e_x_signed"], "det_v_b": det["v_b"],
               "det_theta_res": det["theta_res"], "det_E_ratio": det["E_ratio"],
               "det_primary": det["primary"]}
        for k in ("e_x_signed", "v_b", "theta_res", "E_ratio"):
            row[f"sto_{k}"] = f"{st[k].mean():.3f} +- {st[k].std():.3f}"
        row["sto_primary_rate"] = float(st["primary"].mean())
        if algo == "ppo":
            row["sto_frac_raw_outside"] = float(st["frac_raw_outside"].mean())
            row["sto_mean_clipped_a"] = float(st["mean_clipped_a"].mean())
            row["sto_mean_mu"] = float(st["mean_mu"].mean())
        rows.append(row)
        if label == "v9 Y3 PPO s1":
            h = abs(st["e_x_signed"].mean()) <= 0.05 and abs(det["e_x_signed"]) > 0.2
            verdict.append(f"**{'H-noise confirmed' if h else 'H-noise not confirmed'}** for "
                           f"Y3 s1: stochastic mean e_x {st['e_x_signed'].mean():+.3f} m, "
                           f"deterministic {det['e_x_signed']:+.3f} m (rule: |stoch| <= 0.05 m "
                           "and |det| > 0.2 m).")
        print("done", label)
    df = pd.DataFrame(rows)
    text = ["# Phase 2 / 2.1: stochastic vs deterministic evaluation", "",
            "1 deterministic + 20 stochastic episodes (seeds 1000-1019), nominal env, final "
            "models. "
            "PPO stochastic actions are sampled here from the policy's Gaussian and clipped to "
            "[-1, 1] (as SB3 does); `frac_raw_outside` = share of steps whose raw sample was "
            "outside [-1, 1]. Primary success = D-034 (E <= 1.2 E_ZV).", "",
            md_table(df), "", *verdict]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "phase0_stochastic_eval.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(verdict))


def _stress_episode(cfg, actions_fn, seed: int = 0) -> dict:
    env = CraneEnv(cfg, record=True)
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    done, k = False, 0
    while not done:
        _, _, done, _, info = env.step(np.array([actions_fn(k, rng)], dtype=np.float32))
        k += 1
    m = info["episode_metrics"]
    return {"failure": m.get("failure"), "E_ratio": m["E_ratio_zv"],
            "v_b": abs(m["v_brake_mps"]) if m.get("failure") is None else math.nan,
            "e_x": abs(m["pos_err_m"]) if m.get("failure") is None else math.nan,
            "res": m["residual_max_deg"]}


def cmd_rfail() -> None:
    cfg = load_env_config("configs/env/crane_nominal.yaml",
                          reward_config="configs/reward/shared_v6.yaml")
    rows = []
    rows.append({"policy": "a: +-1 every step", **_stress_episode(cfg, lambda k, r: (-1) ** k)})
    for kk in (2, 3, 5, 8):
        rows.append({"policy": f"b: +-1 every {kk} steps",
                     **_stress_episode(cfg, lambda k, r, kk=kk: (-1) ** (k // kk))})
    for s in range(20):
        rows.append({"policy": f"c: uniform random seed {s}",
                     **_stress_episode(cfg, lambda k, r: r.uniform(-1, 1), seed=s)})
    df = pd.DataFrame(rows)
    ok = df[df["failure"].isna()]
    E_max = float(ok["E_ratio"].max()) * 1.25
    # analytic bounds: |e_x| without leaving the rails [-1, 5] around the 4 m target: <= 5 m;
    # theta_res < 30 deg (else failure); |v_b| bounded by the measured maximum (x 1.25 margin)
    vb_max = max(float(ok["v_b"].max()) * 1.25, 1.0)
    Jp = math.log1p(5.0 / 0.02) + math.log1p(vb_max / 0.05) + math.log1p(30.0 / 0.5)
    worst = -Jp - 3.0 * (E_max / 1.1 - 1.0)
    r_fail = math.floor(worst) - 5
    cap = None
    if r_fail < -60:
        cap = (55.0 - Jp) / 3.0  # z_E cap so that worst_arrival = -55
        worst_capped = -Jp - 3.0 * cap
        r_fail = -60
    else:
        worst_capped = worst
    text = ["# Phase 2 / 2.3: worst-arrival bound and R_fail", "",
            "Stress policies run for the full 8.5 s on the nominal env (failures discarded for "
            "E_max).", "", md_table(df), "",
            f"- E_max = max E/E_ZV of non-failed episodes x 1.25 = {E_max:.3f}",
            f"- v_b max (x 1.25, at least 1 m/s) = {vb_max:.3f} m/s; |e_x| <= 5 m (rails); "
            "theta_res < 30 deg",
            f"- J_p,max = ln(1+5/0.02) + ln(1+v_b,max/0.05) + ln(1+30/0.5) = {Jp:.3f}",
            f"- worst arrival = -J_p,max - 3 (E_max/1.1 - 1) = {worst:.3f}",
            f"- energy cap: {'none' if cap is None else f'z_E <= {cap:.3f} (worst arrival -55)'}",
            f"- worst arrival used: {worst_capped:.3f}",
            f"- **R_fail = {r_fail}**"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "phase0_rfail.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text[-7:]))


def cmd_tpark() -> None:
    out = []
    for s in (0, 1, 2):
        run = sorted(glob.glob(f"runs/*_R6_ppo_full_v6_s{s}"))[0]
        ev = pd.read_csv(Path(run) / "eval" / "eval_log.csv")
        ev["progress"] = 1.0 - ev["pos_err_abs_m"] / 4.0
        first90 = ev[ev["progress"] >= 0.9]["timesteps"].min()
        above60 = ev[ev["progress"] > 0.6]["timesteps"]
        out.append({"seed": s, "first_progress_0.9": first90,
                    "last_step_progress_above_0.6": above60.max() if len(above60) else math.nan})
    df = pd.DataFrame(out)
    T_s1 = float(df[df["seed"] == 1]["first_progress_0.9"].iloc[0])
    T_park = max(1_000_000, 1.5 * T_s1)
    T_park = int(math.ceil(T_park / 100_000) * 100_000)
    text = ["# Phase 2 / 2.8: parking threshold from the v6 R6 eval logs", "",
            "progress = 1 - |e_x| / 4 m, deterministic periodic evals (every 50k).", "",
            md_table(df, "{:.0f}"), "", f"T_s1 = {T_s1:.0f}; T_park = max(1.0M, 1.5 T_s1) "
            f"rounded up to 100k = **{T_park:,}**"]
    (OUT / "phase0_tpark.md").write_text("\n".join(text), encoding="utf-8")
    print(text[-1])


def main() -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["stochastic", "rfail", "tpark"])
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    {"stochastic": cmd_stochastic, "rfail": cmd_rfail, "tpark": cmd_tpark}[args.command]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
