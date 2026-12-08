"""D-053 Block A: fine-tune one successful SAC checkpoint toward lower energy (arms E1 / E2).

Usage:
    python scripts/finetune.py --src "runs/*_P2-SN_sac_s9" --arm E1 --steps 450000 --stages 1.0,0.9,0.8
    python scripts/finetune.py --src "runs/*_P2-SN_sac_s9" --arm E2 --steps 450000 \
        --reward-config configs/reward/shared_v6_gated.yaml
"""

from __future__ import annotations

import argparse
import datetime as _dt
import glob
import warnings
from pathlib import Path

from crane_rl.training.finetune import finetune, stage_list


def main() -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", required=True)
    ap.add_argument("--arm", required=True, choices=["E1", "E2", "E3", "smoke"])
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stages", default=None)
    ap.add_argument("--reward-config", default="configs/reward/shared_v6.yaml")
    ap.add_argument("--eval-every", type=int, default=25_000)
    ap.add_argument("--auto-entropy", type=float, default=None,
                    help="re-enable automatic entropy tuning with this target (D-055 E3)")
    ap.add_argument("--runs-root", default="runs")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    src = Path(sorted(glob.glob(args.src))[-1])
    tag = src.name.split("_", 1)[1]
    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(args.runs_root) / f"{ts}_{args.arm}_ft_{tag}"
    meta = finetune(src, args.arm, run_dir, args.steps, args.seed, args.reward_config,
                    stage_list(args.stages), args.eval_every,
                    auto_entropy=args.auto_entropy)
    print(run_dir.name, meta["status"], meta["start_eval"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
