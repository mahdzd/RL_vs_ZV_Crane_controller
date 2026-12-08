"""Direct multiple shooting on the env's model (CasADi + IPOPT), and a TV-LQR tracker.

Decision variables: states X_k (k = 0..N), ZOH voltages V_k, and power slacks p_{k,j} >= max(0,
V_k i_{k,j}) at every 5 ms substep start (no smoothing of the no-regen max). Rest-to-rest:
X_0 = 0, x_N = x_target, xdot_N = 0; |V| <= V_max, |i| <= i_max, |theta| <= theta_max.
Residual amplitude of the free pendulum after the move: A_T = sqrt(theta_N^2 + (thetadot_N /
omega_n)^2) (the trolley is at rest at T, so braking adds nothing).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import casadi as ca
import numpy as np

from crane_rl.baselines.policies import BaselinePolicy
from crane_rl.config import EnvConfig
from crane_rl.oc.model import OcModel


@dataclass
class OcSolution:
    """Solver result: states X [N+1 x 4], voltages V [N] [V], solver energy [J] and A_T [rad]."""

    X: np.ndarray
    V: np.ndarray
    E_solver: float
    A_solver: float
    status: str
    info: dict[str, Any] = field(default_factory=dict)


def solve_oc(cfg: EnvConfig, model: OcModel, T: float, *, A_max: float | None = None,
             E_max: float | None = None, guess: tuple[np.ndarray, np.ndarray] | None = None,
             max_iter: int = 3000) -> OcSolution:
    """Minimum energy s.t. ``A_T <= A_max`` [rad], or minimum ``A_T^2`` s.t. ``E <= E_max`` [J].

    Exactly one of ``A_max`` / ``E_max`` must be given. ``guess = (X [N+1 x 4], V [N])``.
    """
    if (A_max is None) == (E_max is None):
        raise ValueError("give exactly one of A_max, E_max")
    delta = model.n_sub * model.dt
    N = int(round(T / delta))
    m, d = cfg.motor, model.d
    opti = ca.Opti()
    X = opti.variable(4, N + 1)
    V = opti.variable(1, N)
    P = opti.variable(model.n_sub, N)
    opti.subject_to(X[:, 0] == 0)
    for k in range(N):
        xn, I_k, P_k = model.F(X[:, k], V[0, k])
        opti.subject_to(X[:, k + 1] == xn)
        opti.subject_to(opti.bounded(-m.i_max, I_k, m.i_max))
        opti.subject_to(P[:, k] >= P_k)
    opti.subject_to(ca.vec(P) >= 0)
    opti.subject_to(opti.bounded(-m.V_max, ca.vec(V), m.V_max))
    th_max = math.radians(cfg.failure.theta_max_deg)
    opti.subject_to(opti.bounded(-th_max, X[2, :].T, th_max))
    opti.subject_to(opti.bounded(cfg.failure.rail_min, X[0, :].T, cfg.failure.rail_max))
    opti.subject_to(X[0, N] == cfg.task.x_target)
    opti.subject_to(X[1, N] == 0)
    E = ca.sum1(ca.sum2(P)) * model.dt
    A2 = X[2, N] ** 2 + (X[3, N] / d.omega_n) ** 2
    if A_max is not None:
        opti.subject_to(A2 <= A_max**2)
        opti.minimize(E)
    else:
        opti.subject_to(E <= E_max)
        opti.minimize(A2 * 1e4 + 1e-6 * E)
    if guess is not None:
        opti.set_initial(X, guess[0].T)
        opti.set_initial(V, guess[1].reshape(1, -1))
    opti.solver("ipopt", {"print_time": False},
                {"max_iter": max_iter, "print_level": 0, "tol": 1e-8,
                 "acceptable_tol": 1e-6, "mu_strategy": "adaptive"})
    try:
        sol = opti.solve()
        status = "solved"
    except RuntimeError:
        sol = opti.debug
        status = "failed:" + str(opti.stats().get("return_status"))
    Xs = np.asarray(sol.value(X)).T
    Vs = np.asarray(sol.value(V)).reshape(-1)
    return OcSolution(Xs, Vs, float(sol.value(E)), float(math.sqrt(max(sol.value(A2), 0.0))),
                      status, {"iter": opti.stats().get("iter_count")})


def tvlqr_gains(model: OcModel, X: np.ndarray, V: np.ndarray, Q: np.ndarray, R: float,
                Qf: np.ndarray) -> np.ndarray:
    """Time-varying LQR gains K_k [1 x 4] (V per SI state unit) along (X, V).

    Discrete linearization of the interval map: x_{k+1} ~ A_k dx + B_k dV; backward Riccati.
    """
    xs, vs = ca.SX.sym("x", 4), ca.SX.sym("V")
    xn = model.F(xs, vs)[0]
    jac = ca.Function("lin_map", [xs, vs], [ca.jacobian(xn, xs), ca.jacobian(xn, vs)])
    N = len(V)
    K = np.zeros((N, 4))
    S = Qf.copy()
    for k in range(N - 1, -1, -1):
        A, B = (np.asarray(v, dtype=float) for v in jac(X[k], V[k]))
        BtS = B.T @ S
        Kk = np.linalg.solve(R + BtS @ B, BtS @ A)
        S = Q + A.T @ S @ (A - B @ Kk)
        S = 0.5 * (S + S.T)
        K[k] = Kk.reshape(-1)
    return K


class TvLqrPolicy(BaselinePolicy):
    """``OC+LQR``: V = V_ref,k - K_k (s - X_ref,k), saturated at +-V_max, from the true state.

    Uses the full state [x, xdot, theta, thetadot] (the same information as the closed-loop RL
    observation). After the last reference step it outputs 0.
    """

    name = "oc_lqr"

    def __init__(self, cfg: EnvConfig, X: np.ndarray, V: np.ndarray, K: np.ndarray) -> None:
        self.cfg, self.X, self.V, self.K = cfg, X, V, K

    def predict(self, obs: np.ndarray, state: Any = None, episode_start: Any = None,
                deterministic: bool = True) -> tuple[np.ndarray, None]:
        """Tracking action for the env's current step (normalized voltage)."""
        k = int(self.env.step_index)
        if k >= len(self.V):
            return np.zeros(1, dtype=np.float32), None
        s = np.asarray(self.env.state, dtype=float)
        v = self.V[k] - float(self.K[k] @ (s - self.X[k]))
        vm = self.cfg.motor.V_max
        return np.array([min(max(v / vm, -1.0), 1.0)], dtype=np.float32), None
