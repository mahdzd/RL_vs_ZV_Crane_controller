"""D-053 Step 0.1: P7 shaping invariance / bug check.

Rolls out a stalled P7 policy and a successful Z2 policy through the exact P7 wrapper chain
(reward v10.1 + position potential + swing potential, gamma 0.998), and reports for each: the
discounted base return, the discounted shaping sum vs its telescoped value -Phi(s_0)
(Phi(terminal) = 0), and the total shaped return. Saves results/final/p7_trap.png
(e_x(t), swing amplitude A(t), cumulative discounted shaping).

Usage:
    python scripts/p7_trap_check.py --stall "runs/*_P7_ppo_z2_swing_s0" --success "runs/*_P2-Z2_ppo_s1"
"""

from __future__ import annotations

import argparse
import glob
import math
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from crane_rl.config import load_env_config  # noqa: E402
from crane_rl.training.algos import load_model  # noqa: E402
from crane_rl.training.factory import make_env  # noqa: E402

GAMMA = 0.998


def rollout(run: Path, env_cfg_path: Path) -> dict:
    """Deterministic episode of ``run``'s model in the P7 wrapper chain."""
    model = load_model(run)
    cfg = load_env_config(env_cfg_path)
    env = make_env(cfg, shaping={"eta": 1.0, "scale_m": 0.5}, gamma=GAMMA,
                   shaping_swing={"eta": 1.0, "a_ref_deg": 5.0})()
    obs, _ = env.reset(seed=2999)
    # Phi(s_0) of both potentials, from the wrappers themselves
    w, phis = env, {}
    while hasattr(w, "env"):
        if hasattr(w, "phi"):
            phis[type(w).__name__] = w.phi()
        w = w.env
    base_ret = sh_x = sh_s = 0.0
    k, done = 0, False
    ex, amp, cum = [], [], []
    b = env.unwrapped
    wn = b.d_nom.omega_n_nominal
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, r, done, trunc, info = env.step(a)
        rt = info["reward_terms"]
        fx, fs = rt.get("shaping_x", 0.0), rt.get("shaping_swing", 0.0)
        sh_x += GAMMA ** k * fx
        sh_s += GAMMA ** k * fs
        base_ret += GAMMA ** k * (float(r) - fx - fs)
        s = b.state
        ex.append(float(b.cfg.task.x_target - s[0]))
        amp.append(math.degrees(math.hypot(float(s[2]), float(s[3]) / wn)))
        cum.append(sh_x + sh_s)
        k += 1
        done = done or trunc
    m = info.get("episode_metrics", {})
    return {"run": run.name, "base_return": base_ret, "shaping_x": sh_x, "shaping_swing": sh_s,
            "telescoped_x": -phis.get("PositionShapingWrapper", math.nan),
            "telescoped_swing": -phis.get("SwingShapingWrapper", math.nan),
            "total": base_ret + sh_x + sh_s, "pos_err_m": m.get("pos_err_m"),
            "residual_deg": m.get("residual_max_deg"), "ex": ex, "amp": amp, "cum": cum}


def main() -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stall", default="runs/*_P7_ppo_z2_swing_s0")
    ap.add_argument("--success", default="runs/*_P2-Z2_ppo_s1")
    ap.add_argument("--out", default="results/final")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    out = Path(args.out)
    stall = Path(sorted(glob.glob(args.stall))[-1])
    succ = Path(sorted(glob.glob(args.success))[-1])
    env_cfg = stall / "env_config.yaml"  # identical plant / reward for both
    res = [rollout(stall, env_cfg), rollout(succ, env_cfg)]
    lines = ["# D-053 Step 0.1: P7 shaping invariance check", "",
             "Deterministic episodes in the exact P7 chain (v10.1 + position + swing potentials, "
             f"gamma {GAMMA}); discounted sums. Telescoping requires shaping sum = -Phi(s_0).", "",
             "| run | pos_err_m | residual_deg | base return | shaping_x (tel.) | shaping_swing "
             "(tel.) | total |", "|---|---|---|---|---|---|---|"]
    for r in res:
        lines.append(f"| {r['run']} | {r['pos_err_m']:.3f} | {r['residual_deg']:.3f} | "
                     f"{r['base_return']:.3f} | {r['shaping_x']:.6f} ({r['telescoped_x']:.6f}) | "
                     f"{r['shaping_swing']:.6f} ({r['telescoped_swing']:.6f}) | {r['total']:.3f} |")
    tel_ok = all(abs(r["shaping_x"] - r["telescoped_x"]) < 1e-6
                 and abs(r["shaping_swing"] - r["telescoped_swing"]) < 1e-6 for r in res)
    order_ok = res[0]["total"] < res[1]["total"]
    lines += ["", f"Telescoping holds: {tel_ok}. Stall scores lower than success: {order_ok}. "
              f"Verdict: {'no bug' if tel_ok and order_ok else 'BUG'}."]
    (out / "p7_check.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    fig, axs = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    for r, lab in zip(res, ("P7 stall", "Z2 success"), strict=False):
        t = np.arange(len(r["ex"])) * 0.05
        axs[0].plot(t, r["ex"], label=lab)
        axs[1].plot(t, r["amp"], label=lab)
        axs[2].plot(t, r["cum"], label=lab)
    axs[0].set_ylabel("x_target - x [m]")
    axs[1].set_ylabel("swing amplitude A [deg]")
    axs[2].set_ylabel("cumulative discounted\nshaping (x + swing)")
    axs[2].set_xlabel("t [s]")
    for ax in axs:
        ax.grid(alpha=0.3)
    axs[0].legend()
    fig.tight_layout()
    fig.savefig(out / "p7_trap.png", dpi=150)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
