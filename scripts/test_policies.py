"""Test trained policies on N episodes each and report results + action distribution over time.

Usage:
    python scripts/test_policies.py --runs "runs/*_E1_*" "runs/*_E2_*" --episodes 20 \
        --out results/test20_ppo --fig-dir figures/ppo/test20

Per policy (= per trained run): 1 deterministic episode plus ``--episodes`` stochastic episodes
(seeds ``--seed-base + k``; PPO/SAC sample from the policy, TD3/DDPG add N(0, sigma^2) action
noise, sigma from configs/eval/ppo_eval.yaml). With randomization off, deterministic episodes are
identical, so the stochastic episodes are what make N > 1 informative. The ZV baseline command is
overlaid as reference. Writes ``<out>.md``, ``<out>_episodes.csv``, ``<out>_actions.npz`` and
figures ``action_distribution_<group>.png/.pdf`` and ``action_density_<group>.png/.pdf``.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from crane_rl.baselines.policies import ShaperPolicy  # noqa: E402
from crane_rl.config import compute_derived, load_env_config  # noqa: E402
from crane_rl.envs.crane_env import CraneEnv  # noqa: E402
from crane_rl.evaluation.rl_eval import NoisyPolicy, expand_runs, load_eval_config  # noqa: E402
from crane_rl.evaluation.rollout import rollout  # noqa: E402
from crane_rl.training.algos import load_model  # noqa: E402
from crane_rl.utils.io import load_json, markdown_table  # noqa: E402
from crane_rl.viz.rl_plots import (  # noqa: E402
    plot_action_density,
    plot_action_distribution,
    plot_policy_vs_zv,
)
from crane_rl.viz.style import save_figure  # noqa: E402

PHASES = ((0.0, 1.0), (1.0, 2.5), (2.5, 5.0), (5.0, 8.5))


def _pad(u: np.ndarray, n: int) -> np.ndarray:
    out = np.full(n, np.nan)
    out[: min(len(u), n)] = u[:n]
    return out


def run_policy(run_dir: Path, n_eps: int, seed_base: int, sigma: float
               ) -> tuple[list[dict], np.ndarray, np.ndarray, dict]:
    """(episode rows, u matrix [n_eps x n_steps] of stochastic episodes, deterministic u, meta)."""
    meta = load_json(run_dir / "meta.json")
    cfg = load_env_config(run_dir / "env_config.yaml")
    env = CraneEnv(cfg, record=True)
    n = env.n_move
    model = load_model(run_dir, "final")
    algo = meta["algo"]
    rows, us = [], []
    base = {"run_name": meta.get("run_name"), "algo": algo, "train_seed": meta.get("seed"),
            "run_id": run_dir.name}
    tr = rollout(env, model, seed_base - 1, label=algo, deterministic=True)
    det_traj = tr
    u_det = _pad(tr.u, n)
    rows.append(dict(base, mode="deterministic", seed=seed_base - 1, **_metrics(tr)))
    for k in range(n_eps):
        seed = seed_base + k
        if algo in ("td3", "ddpg"):
            pol, det, mode = NoisyPolicy(model, sigma, seed), True, f"noise{sigma}"
        else:
            pol, det, mode = model, False, "stochastic"
        model.set_random_seed(seed)
        tr = rollout(env, pol, seed, label=algo, deterministic=det)
        us.append(_pad(tr.u, n))
        rows.append(dict(base, mode=mode, seed=seed, **_metrics(tr)))
    info = {"dt": cfg.sim.dt_ctrl, "cfg": cfg, "traj": det_traj}
    return rows, np.array(us), u_det, info


def _metrics(tr) -> dict:
    m = tr.metrics
    u = np.asarray(tr.u)
    return {"success": bool(m.get("success")), "failure": m.get("failure") or "",
            "residual_max_deg": m.get("residual_max_deg"), "E_ratio_zv": m.get("E_ratio_zv"),
            "E_noregen_J": m.get("E_noregen_J"), "pos_err_abs_m": abs(m.get("pos_err_m", np.nan)),
            "v_brake_abs_mps": abs(m.get("v_brake_mps", np.nan)),
            "sat_frac_i": m.get("sat_frac_i"), "zvness": m.get("zvness"),
            "mean_abs_u": float(np.mean(np.abs(u))) if u.size else np.nan,
            "frac_u_saturated": float(np.mean(np.abs(u) >= 0.99)) if u.size else np.nan,
            "episode_return": m.get("episode_return"), "n_steps": int(u.size)}


def action_phase_table(U: dict[str, np.ndarray], dt: float) -> pd.DataFrame:
    """Mean and across-episode std of u in time windows, per policy."""
    rows = []
    for name, u in U.items():
        t = (np.arange(u.shape[1]) + 0.5) * dt
        r = {"policy": name}
        for lo, hi in PHASES:
            m = (t >= lo) & (t < hi)
            seg = u[:, m]
            r[f"u mean {lo:g}-{hi:g}s"] = float(np.nanmean(seg))
            r[f"u std {lo:g}-{hi:g}s"] = float(np.nanmean(np.nanstd(seg, axis=0)))
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed-base", type=int, default=30000, help="disjoint from train/eval seeds")
    ap.add_argument("--eval-config", default="configs/eval/ppo_eval.yaml")
    ap.add_argument("--out", default="results/test20")
    ap.add_argument("--fig-dir", default="figures/test20")
    ap.add_argument("--noise-sweep", nargs="*", type=float, default=[0.0, 0.05, 0.1],
                    help="Gaussian action-noise levels added to the deterministic policy "
                         "(10 episodes each; '' to skip): does it rely on its own noise?")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")

    runs = [r for r in expand_runs(args.runs)
            if load_json(r / "meta.json").get("status") == "done"]
    if not runs:
        raise SystemExit("no finished runs match")
    sigma = float(load_eval_config(args.eval_config)["stochastic"].get("action_noise_sigma", 0.1))
    rows, U, U_det, groups, T_det = [], {}, {}, {}, {}
    dt, cfg0 = 0.05, None
    for r in runs:
        rr, u, ud, info = run_policy(r, args.episodes, args.seed_base, sigma)
        rows += rr
        name = f"{rr[0]['run_name']}_s{rr[0]['train_seed']}"
        U[name], U_det[name], T_det[name] = u, ud, info["traj"]
        groups.setdefault(rr[0]["run_name"], []).append(name)
        dt, cfg0 = info["dt"], cfg0 or info["cfg"]
        print(f"{name}: {sum(x['success'] for x in rr[1:])}/{args.episodes} stochastic successes")
    env = CraneEnv(cfg0, record=True)
    zv_pol = ShaperPolicy(cfg0, "zv")
    zv = rollout(env, zv_pol, 0, label="zv")
    ref = zv_pol.reference
    T_d = compute_derived(cfg0).T_d
    u_zv = _pad(zv.u, env.n_move)

    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out.with_name(out.name + "_episodes.csv"), index=False, lineterminator="\n")
    np.savez(out.with_name(out.name + "_actions.npz"), dt=dt, u_zv=u_zv,
             **{f"stoch__{k}": v for k, v in U.items()},
             **{f"det__{k}": v for k, v in U_det.items()})

    st = df[df["mode"] != "deterministic"]
    det = df[df["mode"] == "deterministic"].set_index("run_id")
    per = st.groupby(["run_name", "train_seed", "run_id"], sort=False).agg(
        n=("success", "size"), successes=("success", "sum"),
        failures=("failure", lambda s: int((s != "").sum())),
        residual_mean=("residual_max_deg", "mean"), residual_std=("residual_max_deg", "std"),
        E_ratio_mean=("E_ratio_zv", "mean"), E_ratio_std=("E_ratio_zv", "std"),
        pos_err_mean=("pos_err_abs_m", "mean"), mean_abs_u=("mean_abs_u", "mean"),
        frac_u_sat=("frac_u_saturated", "mean")).reset_index()
    for c, k in (("det_success", "success"), ("det_residual", "residual_max_deg"),
                 ("det_E_ratio", "E_ratio_zv"), ("det_pos_err", "pos_err_abs_m"),
                 ("det_failure", "failure")):
        per[c] = per["run_id"].map(det[k])
    grp = per.groupby("run_name", sort=False).agg(
        seeds=("train_seed", "size"), stoch_success_rate=("successes", "sum"),
        episodes=("n", "sum"), det_success_seeds=("det_success", "sum")).reset_index()
    grp["stoch_success_rate"] = grp["stoch_success_rate"] / grp["episodes"]
    zr = {"policy": "ZV (reference)"}
    zt = np.arange(len(u_zv)) * dt
    for lo, hi in PHASES:
        m = (zt >= lo) & (zt < hi)
        zr[f"u mean {lo:g}-{hi:g}s"] = float(np.nanmean(u_zv[m]))
        zr[f"u std {lo:g}-{hi:g}s"] = 0.0
    phases = pd.concat([pd.DataFrame([zr]), action_phase_table(U, dt)], ignore_index=True)

    fig_dir = Path(args.fig_dir)
    made = []
    for g, names in groups.items():
        fig = plot_action_distribution({n: U[n] for n in names}, {n: U_det[n] for n in names},
                                       u_zv, dt)
        save_figure(fig, fig_dir / f"action_distribution_{g}")
        plt.close(fig)
        fig = plot_action_density(np.concatenate([U[n] for n in names]), u_zv, dt, title=g)
        save_figure(fig, fig_dir / f"action_density_{g}")
        plt.close(fig)
        made += [f"action_distribution_{g}", f"action_density_{g}"]
    for name in U:
        fig = plot_policy_vs_zv(U[name], U_det[name], dt, T_det[name], zv, ref.a_ref, ref.t,
                                (ref.shaper.amplitudes, ref.shaper.times), T_d,
                                name=name.split("_s")[0].split("_")[0].upper())
        save_figure(fig, fig_dir / f"policy_vs_zv_{name}")
        plt.close(fig)
        made.append(f"policy_vs_zv_{name}")

    sweep_rows = []
    for r in runs if args.noise_sweep else []:
        meta = load_json(r / "meta.json")
        cfg = load_env_config(r / "env_config.yaml")
        env_s = CraneEnv(cfg, record=True)
        model = load_model(r, "final")
        for sig in args.noise_sweep:
            eps = [rollout(env_s, NoisyPolicy(model, sig, 40000 + k) if sig else model,
                           40000 + k).metrics for k in range(10 if sig else 1)]
            sweep_rows.append({
                "policy": f"{meta.get('run_name')}_s{meta.get('seed')}", "noise_sigma": sig,
                "episodes": len(eps), "successes": sum(bool(m["success"]) for m in eps),
                "pos_err_m": np.mean([m["pos_err_m"] for m in eps]),
                "v_brake_mps": np.mean([m["v_brake_mps"] for m in eps]),
                "residual_max_deg": np.mean([m["residual_max_deg"] for m in eps]),
                "E_ratio_zv": np.mean([m["E_ratio_zv"] for m in eps])})
    sweep = pd.DataFrame(sweep_rows)

    cmd = "python " + " ".join(Path(a).as_posix() if i == 0 else a
                               for i, a in enumerate(sys.argv))
    show = per.drop(columns=["run_id"])
    lines = [f"# Policy test: 1 deterministic + {args.episodes} stochastic episodes per policy", "",
             f"Generated by `{cmd}`. Stochastic episodes: seeds {args.seed_base}-"
             f"{args.seed_base + args.episodes - 1}; PPO/SAC sample from the policy, TD3/DDPG add "
             f"N(0, {sigma}^2) action noise. Deterministic episodes are identical across seeds "
             "(no randomization), so one is shown. Final models. Do not edit by hand.", "",
             "## Per group", "", markdown_table(grp), "",
             "## Per policy (training seed)", "",
             "`successes` / `failures` count stochastic episodes (failure = rail / swing / NaN "
             "early termination); `det_*` = the deterministic episode.", "",
             markdown_table(show), "",
             "## Action u (normalized voltage) over time", "",
             "Mean of u over all stochastic episodes in each time window, and the mean "
             "across-episode std (spread caused by the policy noise). ZV row = the ZV tracking "
             "controller's command.", "", markdown_table(phases), "",
             "## Noise sweep (Gaussian action noise added to the deterministic policy)", "",
             "Signed means over 10 episodes per level (1 for sigma = 0). If the position error "
             "shrinks with noise, the policy relies on its own exploration noise.", "",
             markdown_table(sweep) if len(sweep) else "(skipped)", "",
             "Figures: " + ", ".join(f"`{fig_dir.as_posix()}/{m}.png`" for m in made), ""]
    out.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print(markdown_table(grp))
    print(f"wrote {out.with_suffix('.md')} and {len(made)} figures in {fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
