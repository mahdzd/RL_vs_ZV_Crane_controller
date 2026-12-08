"""Print derived crane parameters and run the actuator feasibility check.

Usage:
    python scripts/show_params.py --config configs/env/crane_nominal.yaml [--set plant.l=8]
"""

from __future__ import annotations

import argparse
import math

from crane_rl.config import compute_derived, config_hash, load_env_config

FORCE_MARGIN = 0.8  # fraction of F_max allowed for the unshaped base profile
VOLTAGE_MARGIN = 0.9  # fraction of V_max allowed at v_max and peak force


def main() -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/env/crane_nominal.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="dotted config overrides, e.g. plant.l=8")
    args = ap.parse_args()

    cfg = load_env_config(args.config, args.set)
    d = compute_derived(cfg)
    p, m, bp = cfg.plant, cfg.motor, cfg.task.base_profile

    rows = [
        ("config_hash", config_hash(cfg), ""),
        ("k_F", d.kF, "N/A"),
        ("k_v", d.kv, "V/(m/s)"),
        ("m_eff", d.m_eff, "kg"),
        ("F_max", d.F_max, "N"),
        ("c_emf", d.c_emf, "N s/m"),
        ("omega_n", d.omega_n, "rad/s"),
        ("omega_d", d.omega_d, "rad/s"),
        ("T_n", d.T_n, "s"),
        ("T_d", d.T_d, "s"),
        ("T_d/2", d.T_d / 2, "s"),
        ("K", d.K, "-"),
        ("D", d.D, "m"),
        ("T_base", d.T_base, "s"),
        ("duration_match", cfg.task.duration_match, ""),
        ("T_move", d.T_move, "s"),
        ("n_move", d.n_move, "steps"),
        ("n_sub", d.n_sub, "substeps/step"),
        ("T_hold", cfg.task.T_hold, "s"),
    ]
    print(f"{'quantity':<16}{'value':>14}  unit")
    print("-" * 40)
    for name, val, unit in rows:
        sval = f"{val:.6g}" if isinstance(val, float) else str(val)
        print(f"{name:<16}{sval:>14}  {unit}")

    print("\nFeasibility check (unshaped base profile)")
    F_peak = (d.m_eff + p.mp) * bp.a_max + p.b_visc * bp.v_max + p.f_coulomb
    ok_f = F_peak < FORCE_MARGIN * d.F_max
    print(f"  [{'PASS' if ok_f else 'WARN'}] peak force {F_peak:.2f} N "
          f"< {FORCE_MARGIN} * F_max = {FORCE_MARGIN * d.F_max:.2f} N")
    i_peak = F_peak / d.kF
    V_need = d.kv * bp.v_max + i_peak * m.R
    ok_v = V_need < VOLTAGE_MARGIN * m.V_max
    print(f"  [{'PASS' if ok_v else 'WARN'}] back-EMF + IR = {d.kv * bp.v_max:.2f} + "
          f"{i_peak * m.R:.2f} = {V_need:.2f} V < {VOLTAGE_MARGIN} * V_max = "
          f"{VOLTAGE_MARGIN * m.V_max:.2f} V")
    print(f"  (payload swing scale for reference: a_max/g = "
          f"{math.degrees(math.atan(bp.a_max / p.g)):.2f} deg)")
    return 0 if (ok_f and ok_v) else 1


if __name__ == "__main__":
    raise SystemExit(main())
