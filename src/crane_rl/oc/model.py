"""CasADi copy of the env's plant + drive for optimal control (SI units).

Identical to ``crane_rl.dynamics.integrators.crane_substeps`` (same RK4, same tanh-smoothed
Coulomb friction, same reflected rotor inertia and payload damping) except the drive current
limit: instead of clipping the current, the optimizer keeps |i| <= i_max as a path constraint, so
the clip is never active in a feasible solution and the two models coincide.
"""

from __future__ import annotations

from dataclasses import dataclass

import casadi as ca

from crane_rl.config import DerivedParams, EnvConfig, compute_derived


@dataclass(frozen=True)
class OcModel:
    """Symbolic interval map and helpers.

    ``F(x, V) -> (x_next, I_sub, P_sub)``: state [x, xdot, theta, thetadot] after one control
    interval of ``n_sub`` RK4 steps of ``dt`` [s] at constant voltage V [V]; ``I_sub`` and
    ``P_sub`` are the current [A] and electrical power [W] at each substep start.
    """

    F: ca.Function
    n_sub: int
    dt: float
    d: DerivedParams


def build_model(cfg: EnvConfig, delta: float) -> OcModel:
    """Interval map for control period ``delta`` [s] (multiple of ``cfg.sim.dt_phys``)."""
    p, m = cfg.plant, cfg.motor
    d = compute_derived(cfg)
    dt = cfg.sim.dt_phys
    n_sub = int(round(delta / dt))
    l, mp, g = p.l, p.mp, p.g
    M = d.m_eff + mp
    c_damp = 2.0 * p.zeta * d.omega_n * l

    x = ca.SX.sym("x", 4)
    V = ca.SX.sym("V")

    def current(xd: ca.SX) -> ca.SX:
        return (V - d.kv * xd) / m.R

    def f(s: ca.SX) -> ca.SX:
        xd, th, thd = s[1], s[2], s[3]
        F = d.kF * current(xd)
        fr = p.b_visc * xd + p.f_coulomb * ca.tanh(xd / p.coulomb_eps)
        sn, cs = ca.sin(th), ca.cos(th)
        r1 = F - fr + mp * l * thd * thd * sn
        r2 = -g * sn - c_damp * thd
        det = l * (d.m_eff + mp * sn * sn)
        xdd = (l * r1 - mp * l * cs * r2) / det
        thdd = (M * r2 - cs * r1) / det
        return ca.vertcat(xd, xdd, thd, thdd)

    s = x
    I_sub, P_sub = [], []
    for _ in range(n_sub):
        i_k = current(s[1])
        I_sub.append(i_k)
        P_sub.append(V * i_k)
        k1 = f(s)
        k2 = f(s + 0.5 * dt * k1)
        k3 = f(s + 0.5 * dt * k2)
        k4 = f(s + dt * k3)
        s = s + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    F = ca.Function("F", [x, V], [s, ca.vertcat(*I_sub), ca.vertcat(*P_sub)],
                    ["x", "V"], ["x_next", "I", "P"])
    return OcModel(F, n_sub, dt, d)
