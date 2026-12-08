"""DC motor + drive model (pure functions, SI units).

Inductance is neglected (electrical time constant << dt_phys). The drive clips the commanded
voltage to the supply and limits the current; the terminal voltage actually applied is then
``V_eff = i R + K_e omega_m``. With ``K_e = K_t`` (SI), ``P_el = V_eff i = i^2 R + F_m xdot``
exactly, which is the basis of the energy balance test.
"""

from __future__ import annotations

import math
from typing import NamedTuple

from crane_rl.config import DerivedParams, MotorParams


class MotorOutput(NamedTuple):
    """Motor drive output.

    Fields: F_m trolley force [N], i current [A], V_eff terminal voltage [V], P_el electrical
    power [W], P_cu copper loss [W], saturated_v (command clipped to +-V_max), saturated_i
    (current limit active).
    """

    F_m: float
    i: float
    V_eff: float
    P_el: float
    P_cu: float
    saturated_v: bool
    saturated_i: bool


def motor_output(V_cmd: float, x_dot: float, m: MotorParams, d: DerivedParams) -> MotorOutput:
    """Evaluate the motor drive.

    Args:
        V_cmd: commanded voltage [V].
        x_dot: trolley speed [m/s].
        m: motor parameters.
        d: derived parameters (``kF`` [N/A], ``kv`` [V/(m/s)]).

    Returns:
        :class:`MotorOutput`.
    """
    V = min(max(V_cmd, -m.V_max), m.V_max)
    sat_v = V != V_cmd
    emf = d.kv * x_dot  # = K_e * omega_m with omega_m = N xdot / r
    i_raw = (V - emf) / m.R
    i = min(max(i_raw, -m.i_max), m.i_max)
    sat_i = i != i_raw
    V_eff = i * m.R + emf
    return MotorOutput(d.kF * i, i, V_eff, V_eff * i, i * i * m.R, sat_v, sat_i)


def partial_regen_power(P_el: float, eta_regen: float) -> float:
    """Power [W] counted by the partial-regeneration energy variant."""
    return max(P_el, 0.0) + eta_regen * min(P_el, 0.0)


def is_finite(*values: float) -> bool:
    """True if every value is finite."""
    return all(math.isfinite(v) for v in values)
