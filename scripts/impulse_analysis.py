"""Impulse / input-shaping analysis of a trained crane policy (docs/IMPULSE_ANALYSIS_TASK.md).

Analysis only: nothing is trained and no env / training code / model is modified. The maths is in
``crane_rl.analysis.impulse`` (numpy/scipy only); this script only extracts rollouts from the env
and writes the outputs. Per policy (``--out <dir>``): ``rollout.csv`` (+ ``rollout.json``),
``impulse.png`` (2x2 figure), ``summary.md`` and ``summary.json``.

Usage:
    python scripts/impulse_analysis.py --policy runs/<run_dir> --out results/impulse/<name>
    python scripts/impulse_analysis.py --baseline zv --out results/impulse/ZV_baseline
    python scripts/impulse_analysis.py --csv results/impulse/<name>/rollout.csv --out <dir>
    python scripts/impulse_analysis.py --preset --out results/impulse     # the D-057 set
    python scripts/impulse_analysis.py --combine results/impulse          # summary.md only

Signals: the trolley acceleration is the simulated one, never the action (the action is a
motor voltage, Step 0). ``--signal vel`` (default) = exact per-5-ms velocity increments of the
simulated trolley; ``acc`` = the RK4 stage-1 acceleration the env records at each substep start;
``pos`` = twice-differentiated, lightly smoothed position. The trolley brake at T_move is added as
a point impulse ``-v_brake`` (it is part of the move: it sets the residual).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

from crane_rl.analysis import impulse as ia  # noqa: E402

CL_RATIOS = tuple(round(0.5 + 0.1 * k, 1) for k in range(11))  # closed-loop L'/L
OL_RATIOS = np.linspace(0.5, 1.5, 201)

PRESET = [  # (out name, run glob or baseline, model, label)
    ("ZV_baseline", "baseline:zv", None, "ZV (PD-tracked, env baseline)"),
    ("ZVD_baseline", "baseline:zvd", None, "ZVD compressed to 8.5 s (env baseline)"),
    ("P2-SN_sac_s1", "runs/*_P2-SN_sac_s1", "final", "SAC SN s1"),
    ("P2-SN_sac_s9", "runs/*_P2-SN_sac_s9", "final", "SAC SN s9"),
    ("T3_s1", "runs/*_T3_sac_sn_swingshaping_s1", "final", "T3 (SN + swing PBRS) s1"),
    ("T3_s2", "runs/*_T3_sac_sn_swingshaping_s2", "final", "T3 s2"),
    ("T3_s5", "runs/*_T3_sac_sn_swingshaping_s5", "final", "T3 s5"),
    ("T3_s8", "runs/*_T3_sac_sn_swingshaping_s8", "final", "T3 s8"),
    ("P2-Z2_ppo_s8", "runs/*_P2-Z2_ppo_s8", "final", "PPO Z2 s8 (best Z2 seed)"),
    ("ROC_s3", "runs/*_ROC_ppo_residual_oc_randl_s3", "final",
     "PPO residual on OC command s3 (best ROC seed)"),
    ("T1_s2", "runs/*_T1_sac_sn_trolley_s2", "final", "T1 trolley-only s2 (failing control)"),
]


# --------------------------------------------------------------------------- rollout extraction

def _env_and_policy(policy: str | None, baseline: str | None, which: str):  # noqa: ANN202
    """(env factory, policy object, env config, label, base_command) for a run or a baseline."""
    import yaml

    from crane_rl.config import load_env_config
    from crane_rl.training.factory import make_env

    if baseline:
        from crane_rl.baselines.policies import ShaperPolicy

        cfg = load_env_config("configs/env/crane_nominal.yaml")
        return (lambda: make_env(cfg, record=True)()), ShaperPolicy(cfg, baseline), cfg, \
            f"{baseline.upper()} baseline", None
    from crane_rl.training.algos import load_model

    run = Path(policy)
    cfg = load_env_config(run / "env_config.yaml")
    # nominal plant even for runs trained with L randomization (T2/T2o, ROC)
    cfg = dataclasses.replace(cfg, randomization=dataclasses.replace(cfg.randomization,
                                                                     enabled=False))
    tc = yaml.safe_load((run / "train_config.yaml").read_text(encoding="utf-8")) or {}
    bc = tc.get("base_command")
    model = load_model(run, which)
    return (lambda: make_env(cfg, record=True, **({"base_command": bc} if bc else {}))()), \
        model, cfg, run.name, bc


def rollout(env_fn, pol, cfg, l_ratio: float = 1.0):  # noqa: ANN001, ANN201
    """Deterministic episode (seed 2999 as the repo's analyses) at cable length ratio x L."""
    from crane_rl.analysis.tools import rollout_obs

    opts = None if l_ratio == 1.0 else {"params": {"l": cfg.plant.l * l_ratio}}
    tr, _ = rollout_obs(env_fn(), pol, 2999, opts, True)
    return tr


def trajectory_frame(tr, cfg) -> tuple[pd.DataFrame, dict]:  # noqa: ANN001
    """Rollout table (physics rate, move + hold) and its sidecar metadata."""
    from crane_rl.analysis.metrics import episode_metrics

    dt = float(cfg.sim.dt_phys)
    mv = np.asarray(tr.move_mask, bool)
    n_mv = int(mv.sum())
    v_b = float(tr.params["v_brake"])
    v_edges = np.concatenate((tr.xdot[mv], [v_b]))
    a_vel = np.diff(v_edges) / dt
    n_sub = int(round(cfg.sim.dt_ctrl / dt))
    u = np.repeat(np.asarray(tr.u, float), n_sub)[:n_mv]
    n = tr.t.size
    df = pd.DataFrame({
        "t": tr.t, "phase": tr.phase.astype(int),
        "action": np.concatenate((u, np.zeros(n - n_mv))),
        "V": tr.V, "x": tr.x, "v": tr.xdot,
        "a": np.concatenate((a_vel, np.zeros(n - n_mv))),
        "a_sim": tr.xddot, "theta": tr.theta})
    m = episode_metrics(tr, cfg.sim.dt_ctrl)
    meta = {"L": float(tr.params.get("l", cfg.plant.l)), "zeta": float(cfg.plant.zeta),
            "g": float(cfg.plant.g), "dt": dt, "T_move": n_mv * dt, "v_brake": v_b,
            "x0": float(tr.x[0]), "x_target": float(cfg.task.x_target),
            "metrics": {k: (v if not isinstance(v, (np.floating, np.bool_)) else v.item())
                        for k, v in m.items() if isinstance(v, (int, float, bool, str,
                                                                np.floating, np.bool_))
                        or v is None}}
    return df, meta


def load_signal(df: pd.DataFrame, meta: dict, signal: str) -> tuple[np.ndarray, float, float]:
    """Move-phase acceleration bins, dt and the brake impulse ``-v_brake`` from a rollout."""
    dt = float(meta["dt"])
    mv = df["phase"].to_numpy() == 0
    if signal == "vel":
        a = df["a"].to_numpy()[mv]
        if np.allclose(a, 0) and "v" in df:
            a = np.diff(np.concatenate((df["v"].to_numpy()[mv], [meta["v_brake"]]))) / dt
    elif signal == "acc":
        a = df["a_sim"].to_numpy()[mv]
    else:  # pos
        x = np.concatenate((df["x"].to_numpy()[mv], [df["x"].to_numpy()[~mv][0]
                                                     if (~mv).any() else df["x"].iloc[-1]]))
        a = ia.accel_from_position(x, dt)
    return a, dt, -float(meta["v_brake"])


# --------------------------------------------------------------------------- analysis

def analyse(df: pd.DataFrame, meta: dict, label: str, signal: str, amax: float | None,
            thr_deg: float, closed: dict[float, float] | None) -> dict:
    """All metrics of one rollout (pure: works offline from the CSV)."""
    p = ia.Pendulum(meta["L"], meta["zeta"], meta["g"])
    a, dt, J_brake = load_signal(df, meta, signal)
    T_move = a.size * dt
    imp = [(T_move, J_brake)]
    hold = df["phase"].to_numpy() == 1
    T_end = float(df["t"].iloc[-1]) if hold.any() else T_move
    a_ext = np.pad(a, (0, int(round((T_end - T_move) / dt))))
    te, P = ia.phasor(a_ext, dt, p, imp)
    th_lin = ia.theta_lin(te, P, p)
    env = ia.envelope(te, P, p)
    # sim theta on the same grid (move samples at the bin edges, hold samples from T_move)
    th_sim = np.interp(te, df["t"].to_numpy(), df["theta"].to_numpy())
    err = float(np.max(np.abs(th_lin - th_sim)))
    peak = float(np.max(np.abs(th_sim)))
    res_lin = ia.residual_deg(a, dt, p, imp)
    res_sim = float(np.max(np.abs(df["theta"].to_numpy()[hold]))) * 180 / math.pi \
        if hold.any() else math.nan

    ls = ia.lumps(a, dt, p)
    sp = ia.lump_spacings(ls, p)
    z_lumps = ia.lump_phasor_sum(ls, p, imp)
    P_end = ia.phasor_end(a, dt, p, imp)

    x = df["x"].to_numpy()
    D = float(x[hold][0] - x[0]) if hold.any() else float(x[-1] - x[0])
    v_pk = float(np.max(df["v"].to_numpy()))
    eq = ia.equivalent_shaper(a, dt, p, D=D, v_peak=v_pk, a_max=amax)
    ref = eq["ref"]
    T_ref = ref.size * dt
    zv = ia.shape(ref, dt, *ia.zv_shaper(p))
    zvd = ia.shape(ref, dt, *ia.zvd_shaper(p))

    curves = {"RL / signal": ia.sensitivity_curve(a, dt, p, OL_RATIOS, imp),
              "unshaped ref": ia.sensitivity_curve(ref, dt, p, OL_RATIOS),
              "ZV-shaped ref": ia.sensitivity_curve(zv, dt, p, OL_RATIOS),
              "ZVD-shaped ref": ia.sensitivity_curve(zvd, dt, p, OL_RATIOS)}
    thr_rel = 0.05 * float(np.max(curves["unshaped ref"]))
    widths = {}
    for k, c in curves.items():
        widths[k] = {"fixed": ia.insensitivity_width(OL_RATIOS, c, thr_deg),
                     "rel5": ia.insensitivity_width(OL_RATIOS, c, thr_rel)}
    if closed:
        r = np.array(sorted(closed))
        c = np.array([closed[k] for k in r])
        widths["closed loop (sim)"] = {"fixed": ia.insensitivity_width(r, c, thr_deg),
                                       "rel5": ia.insensitivity_width(r, c, thr_rel)}
    a_s = gaussian_filter1d(a, 0.03 / dt, mode="constant")
    act = np.flatnonzero(np.abs(a_s) >= 0.05 * np.max(np.abs(a_s)))
    t_active = float((act[-1] + 1) * dt) if act.size else math.nan
    return {"label": label, "signal": signal, "L": p.L, "zeta": p.zeta, "omega": p.omega,
            "omega_d": p.omega_d, "T_d": p.T_d, "T_move": T_move, "t_active_end": t_active,
            "v_brake": -J_brake, "residual_sim_deg": res_sim, "residual_lin_deg": res_lin,
            "theta_lin_max_err_deg": math.degrees(err), "theta_peak_deg": math.degrees(peak),
            "theta_lin_rel_err": err / peak if peak > 0 else math.nan,
            "P_end": [P_end.real, P_end.imag], "P_end_abs": abs(P_end),
            "lumps": ls, "spacing_Td": sp, "lump_sum_abs": abs(z_lumps),
            "n_lumps": len(ls), "n_lumps_accel": sum(o["sign"] > 0 for o in ls),
            "n_lumps_decel": sum(o["sign"] < 0 for o in ls),
            "eq": {"A": eq["A"].tolist(), "t": eq["t"].tolist(), "t_Td": eq["t_Td"].tolist(),
                   "R2": eq["R2"], "R2_zv": eq["R2_zv"], "R2_zvd": eq["R2_zvd"],
                   "a_max": eq["a_max"], "v_ref": eq["v_ref"], "scale": eq["scale"],
                   "n_major": eq["n_major"], "n_eff": eq["n_eff"],
                   "candidates": eq["candidates"]},
            "D": D, "v_peak": v_pk, "T_ref": T_ref, "T_zv": T_ref + p.T_d / 2,
            "T_zvd": T_ref + p.T_d, "thr_deg": thr_deg, "thr_rel_deg": thr_rel,
            "widths": widths, "closed_loop": closed or {},
            "_plot": {"a": a, "dt": dt, "te": te, "P": P, "th_lin": th_lin, "env": env,
                      "th_sim": th_sim, "eq": eq, "curves": curves, "imp": imp}}


def figure(res: dict, path: Path) -> None:
    """The 2x2 figure: a(t), phasor plane, theta(t), sensitivity."""
    d = res["_plot"]
    a, dt, Td = d["a"], d["dt"], res["T_d"]
    t = (np.arange(a.size) + 0.5) * dt
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    a0 = ax[0, 0]
    a0.plot(t, a, lw=0.8, color="0.3", label="trolley acceleration (sim)")
    eq = d["eq"]
    th = (np.arange(eq["yhat"].size) + 0.5) * eq["h"]
    a0.plot(th, eq["yhat"], lw=1.2, color="C1",
            label=f"equivalent shaper fit (R$^2$={eq['R2']:.2f})")
    for k in range(int(res["T_move"] / (Td / 2)) + 1):
        a0.axvline(k * Td / 2, color="C0", lw=0.6, ls=":", alpha=0.7)
    for o in res["lumps"]:
        a0.axvline(o["t_c"], color="C3" if o["sign"] > 0 else "C2", lw=1.2, alpha=0.8)
    a0.annotate(f"brake {res['v_brake']*-1:+.3f} m/s", (res["T_move"], 0), fontsize=8)
    a0.set(xlabel="t [s]", ylabel="a [m/s$^2$]",
           title="acceleration; dotted: multiples of T$_d$/2; solid: lump centroids")
    a0.legend(fontsize=8)
    a1 = ax[0, 1]
    P = d["P"]
    n_mv = int(round(res["T_move"] / dt)) + 1
    sc = a1.scatter(P[:n_mv].real, P[:n_mv].imag, c=d["te"][:n_mv], s=3, cmap="viridis")
    fig.colorbar(sc, ax=a1, label="t [s]")
    a1.plot(0, 0, "k+", ms=14, mew=2, label="origin (zero residual)")
    a1.plot(P[-1].real, P[-1].imag, "rx", ms=10, mew=2,
            label=f"end (|P|={abs(P[-1]):.3f} m/s)")
    a1.set_aspect("equal", "datalim")
    a1.set(xlabel="Re P [m/s]", ylabel="Im P [m/s]", title="phasor plane P(t)")
    a1.legend(fontsize=8)
    a2 = ax[1, 0]
    a2.plot(d["te"], np.degrees(d["th_sim"]), lw=1.0, label="theta sim (nonlinear)")
    a2.plot(d["te"], np.degrees(d["th_lin"]), lw=0.8, ls="--", label="theta_lin")
    a2.plot(d["te"], np.degrees(d["env"]), lw=0.8, color="C3", label="envelope A(t)")
    a2.plot(d["te"], -np.degrees(d["env"]), lw=0.8, color="C3")
    a2.axvline(res["T_move"], color="k", lw=0.6, ls=":")
    a2.set(xlabel="t [s]", ylabel="theta [deg]",
           title=f"swing; residual sim {res['residual_sim_deg']:.3f} deg, "
                 f"lin {res['residual_lin_deg']:.3f} deg")
    a2.legend(fontsize=8)
    a3 = ax[1, 1]
    sty = {"RL / signal": ("k", "-"), "unshaped ref": ("0.6", "-"),
           "ZV-shaped ref": ("C0", "--"), "ZVD-shaped ref": ("C2", "--")}
    for k, c in d["curves"].items():
        a3.plot(OL_RATIOS, c, color=sty[k][0], ls=sty[k][1], label=f"{k} (open loop)")
    if res["closed_loop"]:
        r = sorted(res["closed_loop"])
        a3.plot(r, [res["closed_loop"][k] for k in r], "o-", color="C3", ms=4,
                label="policy closed loop (sim)")
    a3.axhline(res["thr_deg"], color="k", lw=0.6, ls=":")
    a3.set_yscale("log")
    a3.set_ylim(1e-3, 30)
    a3.set(xlabel="L'/L", ylabel="residual [deg]", title="cable-length sensitivity")
    a3.legend(fontsize=7)
    fig.suptitle(f"{res['label']}  (L={res['L']:.2f} m, T_d={res['T_d']:.3f} s)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def summary_md(res: dict) -> str:
    """Text summary of one policy."""
    L = [f"# Impulse analysis: {res['label']}", "",
         f"L = {res['L']:.3f} m, omega = {res['omega']:.4f} rad/s, T_d = {res['T_d']:.4f} s, "
         f"zeta = {res['zeta']}; signal = {res['signal']}; T_move = {res['T_move']:.2f} s, "
         f"brake impulse {-res['v_brake']:+.4f} m/s.", "",
         f"- Residual sway: sim (nonlinear, max |theta| in the hold) "
         f"**{res['residual_sim_deg']:.3f} deg**, linear phasor {res['residual_lin_deg']:.3f} "
         f"deg (|P(T_end)| = {res['P_end_abs']:.4f} m/s).",
         f"- theta_lin vs sim: max error {res['theta_lin_max_err_deg']:.4f} deg "
         f"({100*res['theta_lin_rel_err']:.2f} % of the peak {res['theta_peak_deg']:.2f} deg)"
         + ("  **WARNING: large linearization error**" if res["theta_lin_rel_err"] > 0.05
            else "."),
         "", "## Lumps", "",
         "| # | sign | area [m/s] | centroid [s] | start-end [s] | width [T_d] | phase [deg] |",
         "|---|---|---|---|---|---|---|"]
    for i, o in enumerate(res["lumps"]):
        L.append(f"| {i} | {'+' if o['sign'] > 0 else '-'} | {o['area']:+.4f} | {o['t_c']:.3f} |"
                 f" {o['t_start']:.2f}-{o['t_end']:.2f} | {o['width_Td']:.3f} |"
                 f" {o['phase_deg']:.0f} |")
    sp = res["spacing_Td"]
    def f(v: list[float]) -> str:
        return ", ".join(f"{x:.3f}" for x in v) or "-"

    L += ["", f"Spacing in T_d (ZV: 0.5): consecutive {f(sp['all'])}; accel {f(sp['accel'])}; "
              f"decel {f(sp['decel'])}.",
          f"|sum area exp(s t_c)| incl. brake = {res['lump_sum_abs']:.4f} m/s vs |P(T_end)| = "
          f"{res['P_end_abs']:.4f} m/s.", "", "## Equivalent shaper (NNLS deconvolution)", ""]
    eq = res["eq"]
    L += [f"Reference: bang-coast-bang, D = {res['D']:.3f} m, peak speed {eq['v_ref']:.3f} m/s "
          f"(move's peak {res['v_peak']:.3f} m/s), a_max = {eq['a_max']:.3f} m/s^2 (both chosen "
          f"by the parsimony rule), "
          f"T_ref = {res['T_ref']:.2f} s; raw gain sum c = {eq['scale']:.3f}.", "",
          "| impulse | A_i | t_i [s] | t_i/T_d |", "|---|---|---|---|"]
    for i, (A, t, tt) in enumerate(zip(eq["A"], eq["t"], eq["t_Td"], strict=True)):
        L.append(f"| {i} | {A:.3f} | {t:.3f} | {tt:.3f} |")
    L += ["", f"Fit R^2 = {eq['R2']:.3f} ({eq['n_major']} impulses with A >= 0.1, effective "
              f"number 1/sum A^2 = {eq['n_eff']:.2f}). "
              f"Fixed shapers on the same reference: ZV [0.5, 0.5] at [0, 0.5] T_d: "
              f"R^2 = {eq['R2_zv']:.3f}; ZVD [0.25, 0.5, 0.25] at [0, 0.5, 1] T_d: "
              f"R^2 = {eq['R2_zvd']:.3f}.", "", "## Insensitivity (L'/L range with residual "
              f"<= {res['thr_deg']} deg | <= 5 % of the unshaped peak = "
              f"{res['thr_rel_deg']:.3f} deg)", "",
          "| curve | range (fixed) | width | range (5 %) | width |", "|---|---|---|---|---|"]
    for k, w in res["widths"].items():
        a, b = w["fixed"], w["rel5"]
        L.append(f"| {k} | {a[0]:.2f}-{a[1]:.2f} | {a[2]:.2f} | {b[0]:.2f}-{b[1]:.2f} |"
                 f" {b[2]:.2f} |")
    if res["closed_loop"]:
        L += ["", "Closed loop (policy in the sim at each L'): " + ", ".join(
            f"{k}: {v:.3f}" for k, v in sorted(res["closed_loop"].items())) + " deg."]
    L += ["", "## Move duration", "",
          f"RL: T_move = {res['T_move']:.2f} s (fixed by the task), last significant "
          f"acceleration at {res['t_active_end']:.2f} s. Matched unshaped reference "
          f"{res['T_ref']:.2f} s; ZV-shaped {res['T_zv']:.2f} s; ZVD-shaped {res['T_zvd']:.2f} s.",
          ""]
    return "\n".join(L)


def closed_loop(env_fn, pol, cfg) -> dict[float, float]:  # noqa: ANN001
    """Sim residual [deg] of the policy at each L'/L (inf if the episode fails)."""
    from crane_rl.analysis.metrics import episode_metrics

    out = {}
    for r in CL_RATIOS:
        tr = rollout(env_fn, pol, cfg, r)
        m = episode_metrics(tr, cfg.sim.dt_ctrl)
        out[r] = float(m["residual_deg"]) if m["failure"] is None else math.inf
    return out


def run_one(out: Path, label: str | None, policy: str | None = None, baseline: str | None = None,
            which: str = "final", csv: str | None = None, L: float | None = None,
            zeta: float | None = None, signal: str = "vel", amax: float | None = None,
            thr_deg: float = 0.5, no_closed: bool = False) -> dict:
    """Extract (or load) a rollout, analyse it and write the per-policy outputs."""
    out.mkdir(parents=True, exist_ok=True)
    closed = None
    if csv:
        df = pd.read_csv(csv)
        jp = Path(csv).with_suffix(".json")
        meta = json.loads(jp.read_text(encoding="utf-8")) if jp.exists() else {}
        if not meta:
            if L is None:
                raise SystemExit("--csv without its .json needs --L")
            dt = float(df["t"].iloc[1] - df["t"].iloc[0])
            mv = df["phase"].to_numpy() == 0
            v_last = float(df["v"].to_numpy()[mv][-1] + df["a"].to_numpy()[mv][-1] * dt)
            meta = {"L": L, "zeta": zeta or 0.0, "g": ia.G, "dt": dt, "v_brake": v_last}
        closed = {float(k): float(v) for k, v in meta.get("closed_loop", {}).items()} or None
        label = label or meta.get("label") or Path(csv).parent.name
    else:
        env_fn, pol, cfg, name, _ = _env_and_policy(policy, baseline, which)
        tr = rollout(env_fn, pol, cfg)
        df, meta = trajectory_frame(tr, cfg)
        meta.update({"source": policy or f"baseline:{baseline}", "model": which, "label": label})
        if not no_closed:
            closed = closed_loop(env_fn, pol, cfg)
            meta["closed_loop"] = closed
        df.to_csv(out / "rollout.csv", index=False)
        (out / "rollout.json").write_text(json.dumps(meta, indent=2, default=str),
                                          encoding="utf-8")
    if L is not None:
        meta["L"] = L
    if zeta is not None:
        meta["zeta"] = zeta
    res = analyse(df, meta, label, signal, amax, thr_deg, closed)
    figure(res, out / "impulse.png")
    (out / "summary.md").write_text(summary_md(res), encoding="utf-8")
    js = {k: v for k, v in res.items() if k != "_plot"}
    js["source"] = meta.get("source", csv)
    js["env_metrics"] = meta.get("metrics", {})
    (out / "summary.json").write_text(json.dumps(js, indent=2, default=float), encoding="utf-8")
    print(f"{label}: residual sim {res['residual_sim_deg']:.3f} deg, lumps {res['n_lumps']}, "
          f"eq shaper {np.round(res['eq']['A'], 2)} at {np.round(res['eq']['t_Td'], 3)} T_d, "
          f"R2 {res['eq']['R2']:.2f}", flush=True)
    return js


# --------------------------------------------------------------------------- combined summary

def verdict(js: dict) -> str:
    """Plain-language classification from the pre-stated rules in the combined summary."""
    eq = js["eq"]
    A = np.array(eq["A"])
    t = np.array(eq["t_Td"])
    maj = A >= 0.1
    sp = js["spacing_Td"]
    acc, dec = sp["accel"], sp["decel"]
    def near(v: list[float], c: float, tol: float) -> bool:
        return len(v) > 0 and all(abs(x - c) <= tol for x in v)

    impulse_like = js["n_lumps_accel"] >= 2 and js["n_lumps_decel"] >= 2 and eq["R2"] >= 0.8
    rel = t[maj] - (t[maj][0] if maj.any() else 0)
    zv_like = maj.sum() == 2 and abs(rel[1] - 0.5) <= 0.05 and eq["R2"] >= 0.8
    zvd_like = maj.sum() == 3 and np.all(np.abs(rel - [0, 0.5, 1.0]) <= 0.07) and eq["R2"] >= 0.8
    lump_zv = near(acc[:1], 0.5, 0.05) and near(dec[-1:], 0.5, 0.05)
    parts = []
    why = (f"lumps +{js['n_lumps_accel']}/-{js['n_lumps_decel']}, shaper fit R^2 "
           f"{eq['R2']:.2f}")
    parts.append(("impulse-like" if impulse_like else "not impulse-like") + f" ({why})")
    if zv_like or (lump_zv and not zvd_like):
        kind = "ZV-like"
    elif zvd_like:
        kind = "ZVD-like"
    else:
        kind = "something else"
    shp = ", ".join(f"{A[k]:.2f}@{t[k]:.2f}" for k in np.flatnonzero(maj))
    parts.append(f"{kind} (equivalent shaper {shp} T_d, n_eff {eq.get('n_eff', math.nan):.2f})")
    res = js["residual_sim_deg"]
    parts.append(f"residual {res:.3f} deg"
                 + (" (ZV-comparable, <= 0.142)" if res <= 0.142 else
                    " (above ZV level, <= 0.5 deg tolerance)" if res <= 0.5 else
                    " (fails the 0.5 deg tolerance)"))
    return "; ".join(parts)


def combine(root: Path) -> None:
    """Write ``root/summary.md`` from the per-policy ``summary.json`` files."""
    rows = []
    order = [p[0] for p in PRESET]
    dirs = sorted([d for d in root.iterdir() if (d / "summary.json").exists()],
                  key=lambda d: order.index(d.name) if d.name in order else 99)
    for d in dirs:
        js = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        eq = js["eq"]
        maj = [i for i, A in enumerate(eq["A"]) if A >= 0.1]
        shaper = ", ".join(f"{eq['A'][i]:.2f}@{eq['t_Td'][i]:.2f}" for i in maj)
        w = js["widths"]
        sp = js["spacing_Td"]
        def ff(v: list[float]) -> str:
            return "/".join(f"{x:.2f}" for x in v) or "-"

        cl = w.get("closed loop (sim)", {}).get("fixed", (math.nan, math.nan, math.nan))
        rows.append({
            "policy": js["label"], "dir": d.name,
            "residual_deg": f"{js['residual_sim_deg']:.3f}",
            "lumps (+/-)": f"{js['n_lumps_accel']}/{js['n_lumps_decel']}",
            "spacing acc / dec [T_d]": f"{ff(sp['accel'])} ; {ff(sp['decel'])}",
            "eq. shaper A@t/T_d": shaper, "n_eff": f"{eq.get('n_eff', math.nan):.2f}",
            "R2": f"{eq['R2']:.2f}",
            "R2 ZV / ZVD": f"{eq['R2_zv']:.2f} / {eq['R2_zvd']:.2f}",
            "OL width RL / ZV / ZVD": "{:.2f} / {:.2f} / {:.2f}".format(
                w["RL / signal"]["fixed"][2], w["ZV-shaped ref"]["fixed"][2],
                w["ZVD-shaped ref"]["fixed"][2]),
            "CL width": f"{cl[2]:.2f}" + (f" ({cl[0]:.1f}-{cl[1]:.1f})" if cl[2] else ""),
            "T: RL active / move ; ZV ; ZVD [s]":
                f"{js['t_active_end']:.2f} / {js['T_move']:.1f} ; {js['T_zv']:.2f} ; "
                f"{js['T_zvd']:.2f}",
            "verdict": verdict(js)})
    df = pd.DataFrame(rows)
    cols = [c for c in df.columns if c not in ("verdict", "dir")]
    lines = ["# Impulse / input-shaping analysis: comparison", "",
             "Generated by `scripts/impulse_analysis.py --combine`. Nominal plant (L = 6 m), "
             "deterministic final models, the simulated trolley acceleration (not the action; "
             "the action is a motor voltage) incl. the brake impulse at T_move. "
             "Widths are L'/L ranges around 1 with residual <= 0.5 deg: OL = open-loop replay "
             "of the same acceleration on a linear pendulum of length L'; CL = the policy run "
             "in the nonlinear sim at L' = 0.5-1.5 L (step 0.1, so CL widths are quantized to "
             "0.1). ZV / ZVD OL widths are for the ZV / ZVD-shaped version of each policy's "
             "matched bang-coast-bang reference. Equivalent shaper: major impulses (A >= 0.1) "
             "as A@t/T_d.", "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    lines += ["", "## Verdicts", "",
              "Rules (fixed in the code before the RL rollouts were analysed): "
              "*impulse-like* = at least two separate "
              "acceleration lumps and two deceleration lumps (10 % threshold, 3 % area floor) "
              "and an equivalent-shaper fit R^2 >= 0.8. *ZV-like* = two major equivalent "
              "impulses spaced 0.5 +- 0.05 T_d, or first accel / last decel lump spacing "
              "0.5 +- 0.05 T_d; *ZVD-like* = three major impulses at 0 / 0.5 / 1 T_d +- 0.07; "
              "otherwise *something else*. A zero at omega_n (low residual) is necessary for any "
              "rest-to-rest move and is not by itself evidence of shaping (D-045).", ""]
    for _, r in df.iterrows():
        lines.append(f"- **{r['policy']}** (`{r['dir']}`): {r['verdict']}.")
    extra = root / "VERDICTS.md"  # hand-written interpretation, kept across re-runs
    if extra.exists():
        lines += ["", extra.read_text(encoding="utf-8")]
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# --------------------------------------------------------------------------- CLI

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--policy", help="run directory of a trained policy")
    src.add_argument("--baseline", choices=["unshaped", "zv", "zvd"])
    src.add_argument("--csv", help="offline mode: a rollout.csv written by this script")
    src.add_argument("--preset", action="store_true", help="the D-057 policy set")
    src.add_argument("--combine", help="only write <dir>/summary.md from per-policy outputs")
    ap.add_argument("--which", default="final", help="model: final | best")
    ap.add_argument("--label", default=None)
    ap.add_argument("--L", type=float, default=None, help="cable length [m] (default: rollout)")
    ap.add_argument("--zeta", type=float, default=None)
    ap.add_argument("--signal", choices=["acc", "vel", "pos"], default="vel")
    ap.add_argument("--amax", type=float, default=None,
                    help="reference acceleration limit [m/s^2] (default: parsimony search)")
    ap.add_argument("--thr-deg", type=float, default=0.5)
    ap.add_argument("--no-closed-loop", action="store_true")
    ap.add_argument("--out", default="results/impulse")
    a = ap.parse_args()
    out = Path(a.out)
    if a.combine:
        combine(Path(a.combine))
        return 0
    if a.preset:
        import glob

        for name, src_, which, label in PRESET:
            kw = {}
            if src_.startswith("baseline:"):
                kw["baseline"] = src_.split(":")[1]
            else:
                hits = sorted(h for h in glob.glob(src_) if "_ft_" not in h)
                if not hits:
                    print(f"missing {src_}", file=sys.stderr)
                    continue
                kw["policy"] = hits[-1]
                kw["which"] = which
            run_one(out / name, label, signal=a.signal, amax=a.amax, thr_deg=a.thr_deg,
                    no_closed=a.no_closed_loop, **kw)
        combine(out)
        return 0
    label = a.label or (Path(a.policy).name if a.policy else
                        f"{a.baseline} baseline" if a.baseline else None)
    run_one(out, label, a.policy, a.baseline, a.which, a.csv, a.L, a.zeta, a.signal, a.amax,
            a.thr_deg, a.no_closed_loop)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
