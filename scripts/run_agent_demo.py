"""Run one agent for one episode and save an animation of it next to ZV.

HOW TO CHOOSE THE AGENT
    Either edit the line   AGENT = "sac_sn_s9"   below, or pass it on the command line:

        python scripts/run_agent_demo.py                      # uses AGENT below
        python scripts/run_agent_demo.py --agent roc_s3       # any name from AGENTS
        python scripts/run_agent_demo.py --list               # print every name
        python scripts/run_agent_demo.py --agent t3_s5 --out my.gif --no-compare

    The names, what each one is, and the model file it loads are in the AGENTS table below.
    Every model is the final model (the one in the report tables) and is committed under
    checkpoints/, so this works from a fresh clone. Any other run folder can be passed with
    --agent <path to a run or checkpoint folder>.

WHAT IT DOES
    1. Runs one deterministic episode on the nominal crane (6 m cable, 4 m move in 8.5 s, then
       a braked 10 s hold).
    2. Prints the residual swing, energy relative to ZV, position error and success.
    3. Writes a GIF to outputs/<agent>.gif: the agent (and ZV beside it unless --no-compare),
       each with its swing angle and motor voltage over time.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import os  # noqa: E402

# work from the repository root whatever folder (or VS Code "Run") it is started from
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))
try:
    import stable_baselines3  # noqa: E402, F401  (checked here for a clear message)
    import yaml  # noqa: E402

    from crane_rl.baselines.policies import make_baseline  # noqa: E402
    from crane_rl.config import load_env_config  # noqa: E402
    from crane_rl.evaluation.rollout import rollout  # noqa: E402
    from crane_rl.training.factory import make_env  # noqa: E402
    from crane_rl.viz.animation import animate_comparison  # noqa: E402
except ModuleNotFoundError as e:
    sys.exit(f"{e}\nThis Python ({sys.executable}) lacks the project packages (crane_rl, "
             "torch, stable-baselines3). Run the script with the project environment, e.g. "
             r"C:\Users\HpVictus\venvs\crane-rl\Scripts\python.exe, or any venv after "
             "`pip install -e .`; in VS Code pick it with Ctrl+Shift+P > Python: Select "
             "Interpreter.")

# ------------------------------------------------------------------ choose the agent here
AGENT = "ppo_z2_s8"

CK = "checkpoints"
# name: (description, what is loaded). "zv" / "zvd" are the classical baselines (a PD +
# feedforward controller tracking the shaped reference); every other entry loads
# <folder>/final_model.zip with that folder's own env_config.yaml (and base command, if any).
AGENTS = {
    "zv":          ("ZV input shaping (baseline), residual 0.071 deg", "zv"),
    "zvd":         ("ZVD input shaping compressed to 8.5 s (baseline), 0.026 deg", "zvd"),
    "sac_sn_s9":   ("SAC + entropy anneal, seed 9: best agent, 0.035 deg, 1.01 E_ZV",
                    f"{CK}/20261203-135911_P2-SN_sac_s9"),
    "sac_sn_s1":   ("SAC + entropy anneal, seed 1: 0.062 deg, 0.94 E_ZV",
                    f"{CK}/20261202-191341_P2-SN_sac_s1"),
    "t3_s5":       ("SAC + entropy anneal + swing shaping (T3), seed 5: 0.043 deg",
                    f"{CK}/20261205-135752_T3_sac_sn_swingshaping_s5"),
    "t3_s8":       ("SAC + entropy anneal + swing shaping (T3), seed 8: 0.099 deg",
                    f"{CK}/20261205-135752_T3_sac_sn_swingshaping_s8"),
    "ppo_z2_s8":   ("PPO, log-space reward + position shaping (Z2), seed 8: 0.23 deg",
                    f"{CK}/20261203-074400_P2-Z2_ppo_s8"),
    "roc_s3":      ("PPO residual on the minimum-energy command (ROC), seed 3: 0.085 deg, "
                    "0.79 E_ZV", f"{CK}/20261207-033610_ROC_ppo_residual_oc_randl_s3"),
    "fail_trolley_only": ("FAILING control: SAC that cannot see the swing (T1), seed 2: 2.6 deg",
                          f"{CK}/20261204-204518_T1_sac_sn_trolley_s2"),
}
NOMINAL = "configs/env/crane_nominal.yaml"


def episode(spec: str, label: str, seed: int = 0):  # noqa: ANN201
    """One deterministic episode of a baseline name or a run/checkpoint folder."""
    if spec in ("zv", "zvd", "unshaped"):
        cfg = load_env_config(NOMINAL)
        env = make_env(cfg, record=True)()
        return rollout(env, make_baseline(spec, cfg, seed=seed), seed, label=label)
    from crane_rl.training.algos import load_model

    run = Path(spec)
    cfg = load_env_config(run / "env_config.yaml")
    # nominal plant, also for agents trained with random cable lengths (ROC)
    cfg = dataclasses.replace(cfg, randomization=dataclasses.replace(cfg.randomization,
                                                                     enabled=False))
    tc_path = run / "train_config.yaml"
    tc = yaml.safe_load(tc_path.read_text(encoding="utf-8")) if tc_path.exists() else {}
    bc = (tc or {}).get("base_command")
    env = make_env(cfg, record=True, **({"base_command": bc} if bc else {}))()
    return rollout(env, load_model(run, "final"), seed, label=label)


def main() -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--agent", default=AGENT, help="a name from AGENTS (see --list) or a folder")
    ap.add_argument("--list", action="store_true", help="print the agent names and exit")
    ap.add_argument("--out", default=None, help="GIF path (default outputs/<agent>.gif)")
    ap.add_argument("--no-compare", action="store_true", help="animate the agent alone")
    ap.add_argument("--dpi", type=int, default=110)
    args = ap.parse_args()
    if args.list:
        for k, (desc, src) in AGENTS.items():
            print(f"{k:<20} {desc}\n{'':<20} -> {src}")
        return 0
    warnings.filterwarnings("ignore")
    name = args.agent
    desc, spec = AGENTS.get(name, (name, name))
    if spec not in ("zv", "zvd") and not Path(spec, "final_model.zip").exists():
        sys.exit(f"unknown agent {name!r}: use --list, or a folder with final_model.zip")
    print(f"agent: {name}: {desc}")
    trajs = [episode(spec, name)]
    if not args.no_compare and spec != "zv":
        trajs.insert(0, episode("zv", "zv"))
    for tr in trajs:
        m = tr.metrics
        print(f"  {tr.label:<20} residual {m['residual_max_deg']:.3f} deg | E/E_ZV "
              f"{m['E_ratio_zv']:.2f} | position error {1000 * m['pos_err_m']:+.1f} mm | "
              f"success {bool(m['success'])}")
    out = Path(args.out or f"outputs/{name}.gif")
    out = animate_comparison(trajs, out, action=True, dpi=args.dpi, side_by_side=len(trajs) > 1)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
