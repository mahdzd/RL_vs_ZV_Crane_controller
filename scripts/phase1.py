"""Phase 1 analyses of trained policies (no training). Outputs go to results/phase1/.

Usage (quote globs in PowerShell):
    python scripts/phase1.py rescore     --runs "runs/*_R6_ppo_full_v6_s*" "runs/*_V1_sac_full_v6_s*" ...
    python scripts/phase1.py dither      --runs "runs/*_V1_sac_full_v6_s[0123]" "runs/*_R6_ppo_full_v6_s*"
    python scripts/phase1.py shaping     --runs "runs/*_R6_ppo_full_v6_s1" "runs/*_V1_sac_full_v6_s3" ...
    python scripts/phase1.py sensitivity --runs (same as shaping)
    [--out results/phase1] [--tag v6] [--episodes 20]

rescore: 1 deterministic (the nominal env is deterministic) + N stochastic episodes per model
(PPO/SAC sample; TD3/DDPG add N(0, 0.1^2)). dither: deterministic action + noise of k x the
policy's own action std, and the deterministic policy with Coulomb friction off. shaping:
profiles, open-loop replay, normalized excitation spectrum, feedback gains, disturbances.
sensitivity: cable length 0.7-1.3 x, payload mass and Coulomb friction +-20 %, for each agent,
its open-loop replay, ZV and ZVD (designed at nominal).
"""  # noqa: E501

from __future__ import annotations

import argparse
import dataclasses
import glob
import math
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from crane_rl.analysis.metrics import episode_metrics  # noqa: E402
from crane_rl.analysis.tables import md_table  # noqa: E402
from crane_rl.analysis.tools import (  # noqa: E402
    NoisyPolicy,
    ReplayPolicy,
    excitation_spectrum_normalized,
    feedback_gains,
    policy_action_std,
    rollout_obs,
)
from crane_rl.baselines.policies import make_baseline  # noqa: E402
from crane_rl.config import EnvConfig, load_env_config  # noqa: E402
from crane_rl.envs.crane_env import CraneEnv  # noqa: E402
from crane_rl.utils.io import load_json  # noqa: E402

ALGO_COLOR = {"ppo": "#E07B00", "sac": "#7B3FA0", "td3": "#C62828", "ddpg": "#8D5524",
              "zv": "#1F5FBF", "zvd": "#2E7D32", "unshaped": "#777777"}
TD3_DDPG_SIGMA = 0.1
SEED_DET = 29999
SEED_BASE = 30000


# ------------------------------------------------------------------------------- helpers
def expand(patterns: list[str]) -> list[Path]:
    """Run dirs matching the glob patterns (sorted, unique, with a final model)."""
    out: list[Path] = []
    for p in patterns:
        for m in sorted(glob.glob(p)):
            d = Path(m)
            if (d / "final_model.zip").exists() and d not in out:
                out.append(d)
    return out


class Agent:
    """A trained run: model, algo, env config and a short label."""

    def __init__(self, run: Path) -> None:
        from crane_rl.training.algos import load_model

        self.run = run
        meta = load_json(run / "meta.json")
        self.algo: str = meta["algo"]
        self.seed = int(meta.get("seed", 0))
        self.group: str = meta.get("run_name", run.name)
        self.label = f"{self.group} s{self.seed}"
        cfg = load_env_config(run / "env_config.yaml")
        # analyses run on the nominal plant (randomized-L runs included, D-044)
        self.cfg: EnvConfig = dataclasses.replace(
            cfg, randomization=dataclasses.replace(cfg.randomization, enabled=False))
        self.model = load_model(run)


def run_episode(cfg: EnvConfig, policy: Any, seed: int, options: dict | None = None,
                deterministic: bool = True, kick: tuple[int, float] | None = None
                ) -> tuple[Any, np.ndarray, dict[str, Any]]:
    """Episode -> (trajectory, observations, Phase 1 metrics)."""
    env = CraneEnv(cfg, record=True)
    traj, obs = rollout_obs(env, policy, seed, options, deterministic, kick)
    return traj, obs, episode_metrics(traj, cfg.sim.dt_ctrl)


def baseline(cfg: EnvConfig, name: str) -> Any:
    return make_baseline(name, cfg)


def savefig(fig: plt.Figure, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.png", dpi=140)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


# ------------------------------------------------------------------------------- 1.2 rescore
def cmd_rescore(agents: list[Agent], out: Path, tag: str, n_eps: int) -> None:
    rows = []
    for ag in agents:
        _, _, m = run_episode(ag.cfg, ag.model, SEED_DET, deterministic=True)
        rows.append(dict(group=ag.group, algo=ag.algo, seed=ag.seed, mode="deterministic",
                         episode=0, **m))
        for k in range(n_eps):
            if ag.algo in ("td3", "ddpg"):
                pol, det = NoisyPolicy(ag.model, TD3_DDPG_SIGMA, seed=SEED_BASE + k), True
            else:
                pol, det = ag.model, False
            _, _, m = run_episode(ag.cfg, pol, SEED_BASE + k, deterministic=det)
            rows.append(dict(group=ag.group, algo=ag.algo, seed=ag.seed, mode="stochastic",
                             episode=k, **m))
        print(f"rescored {ag.label}")
    cfg0 = agents[0].cfg
    for name in ("unshaped", "zv", "zvd"):
        _, _, m = run_episode(cfg0, baseline(cfg0, name), SEED_DET)
        rows.append(dict(group=name, algo=name, seed=-1, mode="deterministic", episode=0, **m))
    df = pd.DataFrame(rows)
    df.to_csv(out / f"rescore_{tag}_episodes.csv", index=False)

    det = df[df["mode"] == "deterministic"].set_index(["group", "seed"])
    st = df[df["mode"] == "stochastic"].groupby(["group", "seed"])
    side = []
    for (g, s), r in det.iterrows():
        row = {"group": g, "seed": s, "det_success": r["success"],
               "det_success_loose": r["success_loose"], "det_zv_comparable": r["zv_comparable"],
               "det_pos_err_m": r["pos_err_m"], "det_v_brake_mps": r["v_brake_mps"],
               "det_residual_deg": r["residual_deg"], "det_E_ratio_zv": r["E_ratio_zv"],
               "det_J_u_s": r["J_u_s"], "det_J_du": r["J_du_per_s"]}
        if (g, s) in st.groups:
            e = st.get_group((g, s))
            ok = e[e["success"]]
            row.update({
                "sto_success": f"{int(e['success'].sum())}/{len(e)}",
                "sto_success_loose": f"{int(e['success_loose'].sum())}/{len(e)}",
                "sto_zv_comparable": f"{int(e['zv_comparable'].sum())}/{len(e)}",
                "sto_pos_err_m": e["pos_err_m"].abs().mean(),
                "sto_residual_deg": e["residual_deg"].mean(),
                "sto_E_ratio_all": e["E_ratio_zv"].mean(),
                "sto_E_ratio_succ": ok["E_ratio_zv"].mean() if len(ok) else math.nan,
                "sto_failures": int(e["failure"].notna().sum()),
            })
        side.append(row)
    side_df = pd.DataFrame(side)
    side_df.to_csv(out / f"rescore_{tag}.csv", index=False)

    agg = []
    for g, e in det.reset_index().groupby("group"):
        s_e = df[(df["group"] == g) & (df["mode"] == "stochastic")]
        okd = e[e["success"]]
        agg.append({
            "group": g, "seeds": len(e),
            "det_success": f"{int(e['success'].sum())}/{len(e)}",
            "det_success_loose": f"{int(e['success_loose'].sum())}/{len(e)}",
            "det_zv_comparable": f"{int(e['zv_comparable'].sum())}/{len(e)}",
            "det_E_ratio_all_mean": e["E_ratio_zv"].mean(),
            "det_E_ratio_succ_mean": okd["E_ratio_zv"].mean() if len(okd) else math.nan,
            "sto_success": (f"{int(s_e['success'].sum())}/{len(s_e)}" if len(s_e) else "-"),
            "sto_E_ratio_all_mean": s_e["E_ratio_zv"].mean() if len(s_e) else math.nan,
            "sto_E_ratio_succ_mean": (s_e[s_e["success"]]["E_ratio_zv"].mean()
                                      if s_e["success"].any() else math.nan),
        })
    agg_df = pd.DataFrame(agg)
    text = [f"# Phase 1.2 re-scoring ({tag})", "",
            "Generated by `scripts/phase1.py rescore`. Final models. Deterministic = 1 episode "
            "(the nominal env is deterministic); stochastic = "
            f"{n_eps} episodes (seeds {SEED_BASE}-{SEED_BASE + n_eps - 1}; PPO/SAC sample, "
            "TD3/DDPG add N(0, 0.1^2)).", "",
            "Definitions: `success_loose` = pos <= 0.02 m, brake speed <= 0.05 m/s, residual <= "
            "0.5 deg (old); **`success` = success_loose and E <= 1.2 E_ZV (primary)**; "
            "`zv_comparable` = success and residual <= 2 x 0.0712 deg.", "",
            "## Per group (deterministic is the primary column)", "", md_table(agg_df), "",
            "## Per seed: deterministic vs stochastic", "", md_table(side_df), ""]
    (out / f"rescore_{tag}.md").write_text("\n".join(text), encoding="utf-8")
    print(f"wrote {out / f'rescore_{tag}.md'}")


# ------------------------------------------------------------------------------- 1.3 dither
def _fric_word(helped: bool, closer: bool) -> str:
    return "fixes it" if helped else ("moves it closer" if closer else "does not help")


def cmd_dither(agents: list[Agent], out: Path, tag: str, n_eps: int) -> None:
    ks = [0.0, 0.1, 0.25, 0.5, 1.0]
    rows, fric = [], []
    for ag in agents:
        traj, obs, m0 = run_episode(ag.cfg, ag.model, SEED_DET)
        std = float(np.mean(policy_action_std(ag.model, obs)))
        for k in ks:
            n = 1 if k == 0 else n_eps
            for e in range(n):
                pol = NoisyPolicy(ag.model, k * std, seed=SEED_BASE + e)
                _, _, m = run_episode(ag.cfg, pol, SEED_BASE + e)
                rows.append(dict(agent=ag.label, own_std=std, k=k, sigma=k * std, **m))
        _, _, mf = run_episode(ag.cfg, ag.model, SEED_DET, {"params": {"f_coulomb": 0.0}})
        fric.append({"agent": ag.label, "own_std": std,
                     "det_success": m0["success"], "det_pos_err_m": m0["pos_err_m"],
                     "det_v_brake_mps": m0["v_brake_mps"], "det_residual_deg": m0["residual_deg"],
                     "nofric_success": mf["success"], "nofric_pos_err_m": mf["pos_err_m"],
                     "nofric_v_brake_mps": mf["v_brake_mps"],
                     "nofric_residual_deg": mf["residual_deg"]})
        print(f"dither {ag.label}: own std {std:.4f}")
    df = pd.DataFrame(rows)
    df.to_csv(out / f"dither_{tag}_episodes.csv", index=False)
    g = df.groupby(["agent", "k"]).agg(sigma=("sigma", "first"), n=("success", "size"),
                                       success=("success", "mean"),
                                       success_loose=("success_loose", "mean"),
                                       pos_err_signed_m=("pos_err_m", "mean"),
                                       abs_pos_err_m=("pos_err_m", lambda s: s.abs().mean()),
                                       residual_deg=("residual_deg", "mean"),
                                       E_ratio_zv=("E_ratio_zv", "mean")).reset_index()
    fr = pd.DataFrame(fric)

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for a, e in g.groupby("agent"):
        axs[0].plot(e["k"], e["success"], marker="o", label=a)
        axs[1].plot(e["k"], e["pos_err_signed_m"], marker="o", label=a)
    axs[0].set_ylabel("success rate (primary)")
    axs[1].set_ylabel("mean signed position error [m]")
    axs[1].axhspan(-0.02, 0.02, color="green", alpha=0.12, label="tolerance")
    for ax in axs:
        ax.set_xlabel("noise sigma / policy's own action std")
        ax.grid(alpha=0.3)
    axs[1].legend(fontsize=7)
    fig.suptitle("Noise sweep: deterministic action + Gaussian noise", fontsize=10)
    fig.tight_layout()
    savefig(fig, out, f"dither_noise_sweep_{tag}")

    verdict = []
    for _, r in fr.iterrows():
        helped = bool(r["nofric_success"]) and not bool(r["det_success"])
        closer = abs(r["nofric_pos_err_m"]) < abs(r["det_pos_err_m"])
        ng = g[(g["agent"] == r["agent"]) & (g["k"] > 0)]
        noise_helps = bool((ng["success"] > float(r["det_success"])).any())
        verdict.append(f"- **{r['agent']}**: deterministic pos err {r['det_pos_err_m']:+.3f} m "
                       f"(success {'yes' if r['det_success'] else 'no'}); Coulomb friction off: "
                       f"{r['nofric_pos_err_m']:+.3f} m (success "
                       f"{'yes' if r['nofric_success'] else 'no'}); noise raises success: "
                       f"{'yes' if noise_helps else 'no'}. Friction-off "
                       f"{_fric_word(helped, closer)}.")
    text = [f"# Phase 1.3 dither / noise-reliance diagnosis ({tag})", "",
            "Generated by `scripts/phase1.py dither`. Noise = k x the policy's own action std "
            "(empirical std of its clipped stochastic action along its deterministic trajectory); "
            f"{n_eps} episodes per level (1 at k = 0). Friction-off = Coulomb friction 0, viscous "
            "kept, deterministic policy.", "",
            "Note (audit A7): the plant has no stiction; Coulomb friction is F_c tanh(xdot/0.01), "
            "i.e. a stiff viscous term near zero speed, so a literal 'sub-breakaway' dead zone "
            "does not exist.", "",
            "## Noise sweep", "", md_table(g), "", "## Friction-off test", "", md_table(fr), "",
            "## Verdict per model", "", *verdict, "",
            f"Figure: `dither_noise_sweep_{tag}.png`."]
    (out / f"dither_{tag}.md").write_text("\n".join(text), encoding="utf-8")
    print(f"wrote {out / f'dither_{tag}.md'}")


# ------------------------------------------------------------------------------- 1.4 shaping
def cmd_shaping(agents: list[Agent], out: Path, tag: str) -> None:
    cfg0 = agents[0].cfg
    zv_tr, _, _ = run_episode(cfg0, baseline(cfg0, "zv"), SEED_DET)
    zvd_tr, _, _ = run_episode(cfg0, baseline(cfg0, "zvd"), SEED_DET)
    omega_n = zv_tr.params["omega_n"]
    zeta = cfg0.plant.zeta
    th0 = math.radians(2.0)
    kick_k = int(round(4.0 / cfg0.sim.dt_ctrl))
    kick = (kick_k, th0 * omega_n)  # a 2 deg amplitude impulse at t = 4 s
    rep_rows, dist_rows, gains = [], [], {}
    ratios = np.linspace(0.5, 1.5, 201)
    spec = {"ZV": excitation_spectrum_normalized(zv_tr.xddot[zv_tr.move_mask], 0.005,
                                                 ratios * omega_n, zeta),
            "ZVD": excitation_spectrum_normalized(zvd_tr.xddot[zvd_tr.move_mask], 0.005,
                                                  ratios * omega_n, zeta)}
    for ag in agents:
        tr, obs, m = run_episode(ag.cfg, ag.model, SEED_DET)
        rp = ReplayPolicy(tr.u)
        tr_r, _, m_r = run_episode(ag.cfg, rp, SEED_DET)
        rep_rows.append({"agent": ag.label, "closed_loop_pos_err_m": m["pos_err_m"],
                         "replay_pos_err_m": m_r["pos_err_m"],
                         "closed_loop_residual_deg": m["residual_deg"],
                         "replay_residual_deg": m_r["residual_deg"],
                         "closed_loop_E_ratio": m["E_ratio_zv"],
                         "replay_E_ratio": m_r["E_ratio_zv"],
                         "max_abs_dx_m": float(np.max(np.abs(tr.x - tr_r.x)))})
        spec[ag.label] = excitation_spectrum_normalized(tr.xddot[tr.move_mask], 0.005,
                                                        ratios * omega_n, zeta)
        gains[ag.label] = (np.arange(len(obs)) * ag.cfg.sim.dt_ctrl,
                           feedback_gains(ag.model, ag.algo, obs, ag.cfg))
        _plot_profiles(ag, tr, zv_tr, zvd_tr, out, tag)
        for dname, opts, kk in (("theta0_2deg", {"initial_state": [0.0, 0.0, th0, 0.0]}, None),
                                ("thetadot_kick_t4s", None, kick)):
            for cname, pol in ((ag.label, ag.model), (f"{ag.label} replay", ReplayPolicy(tr.u))):
                _, _, md = run_episode(ag.cfg, pol, SEED_DET, opts, kick=kk)
                dist_rows.append({"disturbance": dname, "controller": cname,
                                  "residual_deg": md["residual_deg"],
                                  "pos_err_m": md["pos_err_m"], "success": md["success"]})
        print(f"shaping {ag.label}")
    for dname, opts, kk in (("theta0_2deg", {"initial_state": [0.0, 0.0, th0, 0.0]}, None),
                            ("thetadot_kick_t4s", None, kick)):
        for bn in ("zv", "zvd"):
            _, _, md = run_episode(cfg0, baseline(cfg0, bn), SEED_DET, opts, kick=kk)
            dist_rows.append({"disturbance": dname, "controller": bn.upper(),
                              "residual_deg": md["residual_deg"], "pos_err_m": md["pos_err_m"],
                              "success": md["success"]})

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, v in spec.items():
        ls = "-" if name in ("ZV", "ZVD") else "--"
        ax.plot(ratios, v, ls, label=name, lw=1.5)
    ax.axvline(1.0, color="k", lw=0.7, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\omega/\omega_n$")
    ax.set_ylabel(r"normalized excitation $V(\omega)$")
    ax.set_title("Excitation of the trolley acceleration (notch at 1 = shaping)", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    fig.tight_layout()
    savefig(fig, out, f"spectrum_{tag}")

    fig, axs = plt.subplots(4, 1, figsize=(8, 8), sharex=True)
    for name, (t, gd) in gains.items():
        for ax, key, unit in zip(axs, ("theta", "thetadot", "x", "xdot"),
                                 ("V/rad", "V s/rad", "V/m", "V s/m"), strict=False):
            ax.plot(t, gd[key], label=name)
            ax.set_ylabel(f"du/d{key}\n[{unit}]", fontsize=8)
    for ax in axs:
        ax.axhline(0, color="k", lw=0.5)
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7)
    axs[-1].set_xlabel("t [s]")
    fig.suptitle("Feedback gains of the deterministic actor along its own trajectory "
                 "(voltage units)", fontsize=10)
    fig.tight_layout()
    savefig(fig, out, f"feedback_gains_{tag}")

    gain_rows = []
    for name, (_t, gd) in gains.items():
        gain_rows.append({"agent": name, **{f"mean_abs_du_d{k}": float(np.mean(np.abs(v)))
                                            for k, v in gd.items()}})
    rep_df, dist_df = pd.DataFrame(rep_rows), pd.DataFrame(dist_rows)
    gain_df = pd.DataFrame(gain_rows)
    notch = {n: float(np.interp(1.0, ratios, v)) for n, v in spec.items()}
    notch_df = pd.DataFrame([{"controller": n, "V_at_omega_n": v,
                              "min_V_ratio": float(ratios[np.argmin(spec[n])])}
                             for n, v in notch.items()])
    rep_df.to_csv(out / f"replay_{tag}.csv", index=False)
    dist_df.to_csv(out / f"disturbance_{tag}.csv", index=False)
    text = [f"# Phase 1.4 shaping vs feedback ({tag})", "",
            "Generated by `scripts/phase1.py shaping`. Deterministic policies, nominal env.", "",
            "## Open-loop replay of the agent's own applied voltage", "",
            "Unchanged numbers = the behaviour at nominal conditions is reproducible open loop "
            "(nominal env is deterministic, so this is expected; the disturbance and sensitivity "
            "tests below are the discriminating ones).", "", md_table(rep_df), "",
            "## Spectral notch", "",
            "V(omega_n) of the trolley acceleration on [0, T], normalized by int |a| dt "
            "(0 = perfect notch).", "", md_table(notch_df, "{:.4f}"), "",
            "## Feedback gains (mean |du/dstate| along the trajectory, V per SI unit)", "",
            md_table(gain_df), "",
            "## Disturbances (initial swing 2 deg; payload-rate impulse of 2 deg amplitude at "
            "t = 4 s)", "", md_table(dist_df), "",
            f"Figures: `profiles_*_{tag}.png`, `spectrum_{tag}.png`, `feedback_gains_{tag}.png`."]
    (out / f"shaping_{tag}.md").write_text("\n".join(text), encoding="utf-8")
    print(f"wrote {out / f'shaping_{tag}.md'}")


def _plot_profiles(ag: Agent, tr: Any, zv: Any, zvd: Any, out: Path, tag: str) -> None:
    rows = (("V", "V [V]", 1.0), ("i", "I [A]", 1.0), ("x", "x [m]", 1.0),
            ("xdot", r"$\dot x$ [m/s]", 1.0), ("xddot", r"$\ddot x$ [m/s$^2$]", 1.0),
            ("theta", r"$\theta$ [deg]", 180 / math.pi),
            ("thetadot", r"$\dot\theta$ [deg/s]", 180 / math.pi))
    fig, axs = plt.subplots(len(rows), 1, figsize=(8, 11), sharex=True)
    for t, name, col, ls in ((zv, "ZV", ALGO_COLOR["zv"], "-"),
                             (zvd, "ZVD", ALGO_COLOR["zvd"], "--"),
                             (tr, ag.label, ALGO_COLOR.get(ag.algo, "k"), "-")):
        for ax, (key, lab, sc) in zip(axs, rows, strict=False):
            ax.plot(t.t, getattr(t, key) * sc, ls, color=col, lw=1.1, label=name)
            ax.set_ylabel(lab, fontsize=8)
    for ax in axs:
        ax.axvline(tr.params["T_move"], color="k", lw=0.6, ls=":")
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7, ncol=3)
    axs[-1].set_xlabel("t [s] (dotted: end of move, then braked hold)")
    fig.tight_layout()
    safe = ag.label.replace(" ", "_")
    savefig(fig, out, f"profiles_{safe}_{tag}")


# ------------------------------------------------------------------------------- 1.5 sensitivity
def cmd_sensitivity(agents: list[Agent], out: Path, tag: str) -> None:
    cfg0 = agents[0].cfg
    l0, mp0, fc0 = cfg0.plant.l, cfg0.plant.mp, cfg0.plant.f_coulomb
    sweeps = [("L", r, {"l": l0 * r}) for r in np.round(np.arange(0.7, 1.31, 0.1), 2)]
    sweeps += [("mp", r, {"mp": mp0 * r}) for r in (0.8, 0.9, 1.0, 1.1, 1.2)]
    sweeps += [("f_coulomb", r, {"f_coulomb": fc0 * r}) for r in (0.8, 0.9, 1.0, 1.1, 1.2)]
    ctrls: list[tuple[str, str, EnvConfig, Any]] = [
        ("ZV", "zv", cfg0, lambda: baseline(cfg0, "zv")),
        ("ZVD", "zvd", cfg0, lambda: baseline(cfg0, "zvd"))]
    for ag in agents:
        tr, _, _ = run_episode(ag.cfg, ag.model, SEED_DET)
        u = tr.u.copy()
        ctrls.append((ag.label, ag.algo, ag.cfg, (lambda a=ag: a.model)))
        ctrls.append((f"{ag.label} replay", ag.algo, ag.cfg, (lambda uu=u: ReplayPolicy(uu))))
    rows = []
    for name, kind, cfg, factory in ctrls:
        for param, r, ov in sweeps:
            _, _, m = run_episode(cfg, factory(), SEED_DET, {"params": ov})
            rows.append({"controller": name, "kind": kind, "param": param, "ratio": float(r),
                         **{k: m[k] for k in ("residual_deg", "success", "success_loose",
                                              "pos_err_m", "E_ratio_zv", "failure")}})
        print(f"sensitivity {name}")
    df = pd.DataFrame(rows)
    df.to_csv(out / f"sensitivity_{tag}.csv", index=False)

    for param, xl in (("L", "L / L_nom"), ("mp", "m_p / m_p,nom"),
                      ("f_coulomb", "F_c / F_c,nom")):
        e = df[df["param"] == param]
        fig, axs = plt.subplots(1, 3, figsize=(14, 4))
        agent_names = [n for n in dict.fromkeys(e["controller"]) if n not in ("ZV", "ZVD")
                       and not n.endswith(" replay")]
        palette = {n: plt.get_cmap("tab10")(i + 3) for i, n in enumerate(agent_names)}
        for name, g in e.groupby("controller", sort=False):
            kind = g["kind"].iloc[0]
            ls = ":" if name.endswith("replay") else ("-" if name in ("ZV", "ZVD") else "--")
            col = (ALGO_COLOR[kind] if name in ("ZV", "ZVD")
                   else palette.get(name.removesuffix(" replay"), "k"))
            mk = "s" if name in ("ZV", "ZVD") else ("x" if name.endswith("replay") else "o")
            for ax, key in zip(axs, ("residual_deg", "success", "E_ratio_zv"), strict=False):
                ax.plot(g["ratio"], g[key].astype(float), ls, marker=mk, color=col, ms=4,
                        label=name, alpha=0.6 if name.endswith("replay") else 1.0)
        axs[0].set_yscale("log")
        axs[0].axhline(0.5, color="k", lw=0.7, ls="--")
        axs[0].set_ylabel("residual [deg]")
        axs[1].set_ylabel("success (primary)")
        axs[2].set_ylabel("E / E_ZV(L)")
        for ax in axs:
            ax.set_xlabel(xl)
            ax.grid(alpha=0.3, which="both")
        axs[2].legend(fontsize=6)
        fig.suptitle(f"Sensitivity to {param} (ZV/ZVD designed at nominal; dotted = agent's "
                     "open-loop replay)", fontsize=10)
        fig.tight_layout()
        savefig(fig, out, f"sensitivity_{param}_{tag}")

    eL = df[df["param"] == "L"]
    rank = eL.groupby("controller").agg(
        worst_residual_deg=("residual_deg", "max"), mean_residual_deg=("residual_deg", "mean"),
        success_count=("success", "sum"), n=("success", "size")).reset_index()
    rank = rank.sort_values("worst_residual_deg")
    text = [f"# Phase 1.5 sensitivity ({tag})", "",
            "Generated by `scripts/phase1.py sensitivity`. Deterministic policies; ZV/ZVD designed "
            "for the nominal cable length; T_move stays nominal (D-012); 'replay' = the agent's "
            "nominal applied-voltage sequence played open loop.", "",
            "## Robustness ranking over L / L_nom in 0.7-1.3 (by worst-case residual)", "",
            md_table(rank), "", f"Full data: `sensitivity_{tag}.csv`; figures "
            f"`sensitivity_L_{tag}.png`, `sensitivity_mp_{tag}.png`, "
            f"`sensitivity_f_coulomb_{tag}.png`."]
    (out / f"sensitivity_{tag}.md").write_text("\n".join(text), encoding="utf-8")
    print(f"wrote {out / f'sensitivity_{tag}.md'}")


def main() -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["rescore", "dither", "shaping", "sensitivity"])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="results/phase1")
    ap.add_argument("--tag", default="v6")
    ap.add_argument("--episodes", type=int, default=20)
    args = ap.parse_args()
    warnings.filterwarnings("ignore", message=".*reference table.*")
    import torch

    torch.set_num_threads(1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    agents = [Agent(r) for r in expand(args.runs)]
    if not agents:
        raise SystemExit("no runs with final_model.zip matched")
    if args.command == "rescore":
        cmd_rescore(agents, out, args.tag, args.episodes)
    elif args.command == "dither":
        cmd_dither(agents, out, args.tag, args.episodes)
    elif args.command == "shaping":
        cmd_shaping(agents, out, args.tag)
    else:
        cmd_sensitivity(agents, out, args.tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
