"""Trolley + hanging pendulum equations of motion (pure functions, SI units).

State ``s = [x, xdot, theta, thetadot]``: trolley position [m] and velocity [m/s], cable angle
[rad] from the downward vertical (positive when the payload is displaced toward +x, payload at
``(x + l sin(theta), -l cos(theta))``) and its rate [rad/s]. Accelerating the trolley toward +x
swings the payload to negative theta.

Lagrangian (Appendix A of the spec), with ``M = m_eff + m_p``::

    M xdd + m_p l (thdd cos(th) - thd^2 sin(th)) = F_m - b xd - F_c tanh(xd/eps)
    l thdd + xdd cos(th) + g sin(th) + 2 zeta omega_n l thd = 0

The ``2 zeta omega_n l thd`` term is a phenomenological payload damping (air drag on the
payload) that does **not** react on the trolley. With the trolley motion prescribed and small
angles this gives ``thdd + 2 zeta omega_n thd + omega_n^2 th = -xdd / l``, the model the input
shapers are designed on.
"""

from __future__ import annotations

import math

import numpy as np

from crane_rl.config import DerivedParams, PlantParams


def friction_force(x_dot: float, p: PlantParams) -> float:
    """Trolley friction force [N] opposing motion at speed ``x_dot`` [m/s] (viscous + tanh Coulomb).

    Returns the magnitude-signed resistive force ``b xd + F_c tanh(xd/eps)`` (to be subtracted).
    """
    return p.b_visc * x_dot + p.f_coulomb * math.tanh(x_dot / p.coulomb_eps)


def cart_pendulum_accel(
    x_dot: float, theta: float, theta_dot: float, F_m: float, p: PlantParams, d: DerivedParams
) -> tuple[float, float]:
    """Trolley and cable accelerations for the coupled system.

    Args:
        x_dot: trolley velocity [m/s].
        theta: cable angle [rad].
        theta_dot: cable angular rate [rad/s].
        F_m: motor force on the trolley [N].
        p: plant parameters.
        d: derived parameters (uses ``m_eff`` [kg] and ``omega_n`` [rad/s]).

    Returns:
        ``(xdd, thdd)``: trolley acceleration [m/s^2] and angular acceleration [rad/s^2].
        The 2x2 mass matrix is solved in closed form; its determinant
        ``l (m_eff + m_p sin^2 theta)`` is always positive.
    """
    l, mp = p.l, p.mp
    s, c = math.sin(theta), math.cos(theta)
    M = d.m_eff + mp
    r1 = F_m - friction_force(x_dot, p) + mp * l * theta_dot * theta_dot * s
    r2 = -p.g * s - 2.0 * p.zeta * d.omega_n * l * theta_dot
    det = l * (d.m_eff + mp * s * s)
    xdd = (l * r1 - mp * l * c * r2) / det
    thdd = (M * r2 - c * r1) / det
    return xdd, thdd


def fixed_pivot_accel(theta: float, theta_dot: float, p: PlantParams, d: DerivedParams) -> float:
    """Angular acceleration [rad/s^2] of the pendulum with the trolley locked (hold phase).

    ``thdd = -(g/l) sin(theta) - 2 zeta omega_n theta_dot``; ``theta`` [rad], ``theta_dot`` [rad/s].
    """
    return -(p.g / p.l) * math.sin(theta) - 2.0 * p.zeta * d.omega_n * theta_dot


def mechanical_energy(s: np.ndarray | list[float], p: PlantParams, d: DerivedParams) -> float:
    """Kinetic + potential energy [J] of state ``s = [x, xdot, theta, thetadot]``.

    ``KE = 1/2 m_eff xd^2 + 1/2 m_p (xd^2 + 2 xd l thd cos th + l^2 thd^2)`` (m_eff includes the
    reflected rotor inertia), ``PE = m_p g l (1 - cos th)``.
    """
    _, xd, th, thd = (float(v) for v in s[:4])
    l = p.l
    ke = 0.5 * d.m_eff * xd * xd + 0.5 * p.mp * (
        xd * xd + 2.0 * xd * l * thd * math.cos(th) + l * l * thd * thd
    )
    pe = p.mp * p.g * l * (1.0 - math.cos(th))
    return ke + pe


def brake_transition(s: np.ndarray | list[float], p: PlantParams) -> np.ndarray:
    """Instantaneous trolley lock: returns ``[x, 0, theta, thetadot + xdot cos(theta) / l]``.

    Obtained by integrating ``l thdd + xdd cos(th) = (bounded terms)`` across the velocity
    impulse ``dxd = -xd``: ``l dthd = xd cos(th)``. Braking a trolley moving toward +x throws the
    payload forward (positive theta rate). Units: [m, m/s, rad, rad/s].
    """
    x, xd, th, thd = (float(v) for v in s[:4])
    return np.array([x, 0.0, th, thd + xd * math.cos(th) / p.l])


def linear_residual_amplitude(
    theta: float, theta_dot: float, omega_n: float, zeta: float
) -> float:
    """Amplitude [rad] of the free, linear, damped oscillation starting at (theta, theta_dot).

    ``sqrt(theta^2 + ((theta_dot + zeta omega_n theta) / omega_d)^2)`` with
    ``omega_d = omega_n sqrt(1 - zeta^2)``; ``omega_n`` in rad/s.
    """
    omega_d = omega_n * math.sqrt(1.0 - zeta * zeta)
    return math.sqrt(theta * theta + ((theta_dot + zeta * omega_n * theta) / omega_d) ** 2)
