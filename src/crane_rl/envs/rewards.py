"""THE reward file: every piece of reward arithmetic lives here (PPO spec Section 2).

Reward settings live in ``configs/reward/*.yaml`` (or the ``reward:`` block of an env YAML).
The env only builds a :class:`StepContext` / :class:`TerminalContext` and calls
:meth:`RewardFunction.step` / :meth:`RewardFunction.terminal`.

reward = sum_k w_k * clip_k(term_k), where each term returns its **unweighted, sign-included**
value (penalties <= 0, bonuses >= 0). ``info["reward_terms"]`` holds the **weighted** values, so
their sum equals the reward exactly. Terms with weight 0 are still evaluated and logged (as 0).

Per step (dense):
    step_energy  = -dE_noregen / E_ref                       (E_ref = E_ZV at nominal l)
    action_rate  = -(u - u_prev)^2
    sway         = -(theta / theta_scale)^2 * dt_ctrl / T_move   (ablation only)
    saturation   = -[saturated_i or saturated_v] * dt_ctrl / T_move
    progress     = gamma * Phi(x') - Phi(x),  Phi = -|x_target - x| / D   (potential-based)

Terminal (end of move + braked hold), only if no failure:
    pos           = -|pos_err| / tol_pos
    pos_log       = -log10(1 + |pos_err| / pos_floor)   (pull for the last centimetres)
    vel           = -|v_brake| / tol_vel
    residual      = -theta_res / theta_tol       (theta_res: max | rms | amp_lin of the hold)
    residual_log  = -log10(1 + theta_res / theta_floor)
    energy_budget = -max(0, E / E_budget - 1)    (weight: energy_budget.lambda)
    energy_linear = -E / E_ref
    closeness     = c(pos) c(vel) c(residual) exp(-k max(0, E/E_budget - 1)) exp(-k_eff E/E_ref)
                    in [0, 1], c(e) = 0.5 exp(-|e|/(near tol)) + 0.5 exp(-|e|/(far tol))
                    (bounded form, D-031; near = 1, k_eff = 0 in v6; v7: near 0.5, k_eff 0.2)
    success       = +1 if success
On failure only ``failure = -1`` (weight key ``fail``); there is no valid end state.

Form ``v8`` (D-036; :class:`RewardV8`): its own terms, not the weighted registry above:
    shaping_v8    = gamma Phi(s') - Phi(s) every step, Phi(terminal) = 0,
                    Phi = -beta [(e_x/D)^2 + (xdot/v_ref)^2 + (A/A_ref)^2]
    closeness_v8  = w mean(c(e_x/tol_x), c(v_b/tol_v), c(res/tol_res)),
                    c(eps) = mean_s 1 / (1 + (eps/s)^2), s in {1, 10, 100}
    success_v8    = bonus if all three eps <= 1 and E <= E_budget
    energy_hinge_v8 = -min(cap, slope max(0, E/E_budget - 1))
    failure       = -weights.fail (only term on a crash)

How to edit: see ``configs/reward/README.md``.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from crane_rl.config import RewardParams, TaskParams

RESIDUAL_METRICS = ("max", "rms", "amp_lin")


# --------------------------------------------------------------------------------------------
# Contexts
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class StepContext:
    """Everything a per-step term may use. SI units.

    ``dE_noregen`` energy used this control step [J]; ``u``, ``u_prev`` applied normalized
    actions; ``x``, ``x_next`` trolley position before / after the step [m]; ``theta`` [rad] and
    ``thetadot`` [rad/s] at the end of the step; saturation flags of the step; ``t`` time at the
    end of the step [s]; ``T_move`` move horizon [s]; ``dt`` control step [s].
    """

    dE_noregen: float
    u: float
    u_prev: float
    x: float
    x_next: float
    theta: float
    thetadot: float
    saturated_i: bool
    saturated_v: bool
    t: float
    T_move: float
    dt: float
    # added for the v8 form (defaults keep older callers valid): trolley velocity before /
    # after the step [m/s], angle and rate before the step [rad, rad/s], whether the step ends
    # the episode, and the episode's natural frequency [rad/s]
    xdot: float = 0.0
    xdot_next: float = 0.0
    theta_prev: float = 0.0
    thetadot_prev: float = 0.0
    terminal: bool = False
    omega_n: float = float("nan")


@dataclass(frozen=True)
class TerminalContext:
    """Everything a terminal term may use (from ``episode_metrics``). Units in the names."""

    pos_err_m: float
    v_brake_mps: float
    residual_max_deg: float
    residual_rms_deg: float
    residual_amp_lin_deg: float
    E_noregen_J: float
    E_budget_J: float
    E_ref_J: float
    success: bool
    failure: str | None
    # added for D-044 (defaults keep older callers valid): band excitation of the move's trolley
    # acceleration (normalized by the unshaped profile's, RMS over the v11 band), int theta^2 dt
    # over the move [rad^2 s], and J_du of the applied actions [1/s]
    band_excitation: float = float("nan")
    transit_swing: float = float("nan")
    J_du: float = float("nan")


# --------------------------------------------------------------------------------------------
# Term registry
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TermSpec:
    """A registered term: ``kind`` step | terminal; ``weight_key`` key under ``weights`` (or
    ``None`` if the weight is ``energy_budget.lambda``); ``default`` weight of the env spec."""

    name: str
    kind: str
    fn: Callable[[Any, RewardFunction], float]
    weight_key: str | None
    default: float


TERMS: dict[str, TermSpec] = {}
STEP_TERMS: dict[str, Callable[[StepContext, RewardFunction], float]] = {}
TERMINAL_TERMS: dict[str, Callable[[TerminalContext, RewardFunction], float]] = {}


def _register(kind: str, name: str, default: float, weight_key: str | None) -> Callable:
    def deco(fn: Callable) -> Callable:
        if name in TERMS:
            raise ValueError(f"reward term {name!r} registered twice")
        TERMS[name] = TermSpec(name, kind, fn, weight_key, default)
        (STEP_TERMS if kind == "step" else TERMINAL_TERMS)[name] = fn
        return fn
    return deco


def step_term(name: str, default: float = 0.0, weight_key: str | None = "") -> Callable:
    """Decorator registering a per-step term (weight key = ``name`` unless given)."""
    return _register("step", name, default, name if weight_key == "" else weight_key)


def terminal_term(name: str, default: float = 0.0, weight_key: str | None = "") -> Callable:
    """Decorator registering a terminal term (weight key = ``name`` unless given)."""
    return _register("terminal", name, default, name if weight_key == "" else weight_key)


def weight_keys() -> tuple[str, ...]:
    """Every key that must appear under ``weights`` (in registry order)."""
    return tuple(s.weight_key for s in TERMS.values() if s.weight_key is not None)


def default_weights() -> dict[str, float]:
    """The env spec's default weights (new terms 0)."""
    return {s.weight_key: s.default for s in TERMS.values() if s.weight_key is not None}


def _theta_res_deg(ctx: TerminalContext, metric: str) -> float:
    return {"max": ctx.residual_max_deg, "rms": ctx.residual_rms_deg,
            "amp_lin": ctx.residual_amp_lin_deg}[metric]


# ---- per-step terms ------------------------------------------------------------------------
@step_term("step_energy")
def _step_energy(ctx: StepContext, rf: RewardFunction) -> float:
    return -ctx.dE_noregen / rf.E_ref


@step_term("action_rate")
def _action_rate(ctx: StepContext, rf: RewardFunction) -> float:
    return -((ctx.u - ctx.u_prev) ** 2)


@step_term("sway")
def _sway(ctx: StepContext, rf: RewardFunction) -> float:
    scale = math.radians(rf.rp.sway_scale_deg)
    return -((ctx.theta / scale) ** 2) * ctx.dt / ctx.T_move


@step_term("saturation")
def _saturation(ctx: StepContext, rf: RewardFunction) -> float:
    return -(1.0 if (ctx.saturated_i or ctx.saturated_v) else 0.0) * ctx.dt / ctx.T_move


@step_term("progress")
def _progress(ctx: StepContext, rf: RewardFunction) -> float:
    return rf.rp.gamma * rf.phi(ctx.x_next) - rf.phi(ctx.x)


# ---- terminal terms ------------------------------------------------------------------------
@terminal_term("pos", default=1.0)
def _pos(ctx: TerminalContext, rf: RewardFunction) -> float:
    return -abs(ctx.pos_err_m) / rf.task.tol_pos


@terminal_term("pos_log")
def _pos_log(ctx: TerminalContext, rf: RewardFunction) -> float:
    return -math.log10(1.0 + abs(ctx.pos_err_m) / rf.rp.pos_floor_m)


@terminal_term("vel", default=1.0)
def _vel(ctx: TerminalContext, rf: RewardFunction) -> float:
    return -abs(ctx.v_brake_mps) / rf.task.tol_vel


@terminal_term("residual", default=1.0)
def _residual(ctx: TerminalContext, rf: RewardFunction) -> float:
    return -_theta_res_deg(ctx, rf.rp.residual_metric) / rf.task.tol_residual_deg


@terminal_term("residual_log")
def _residual_log(ctx: TerminalContext, rf: RewardFunction) -> float:
    return -math.log10(1.0 + _theta_res_deg(ctx, rf.rp.residual_metric)
                       / rf.rp.residual_floor_deg)


@terminal_term("energy_budget", default=10.0, weight_key=None)
def _energy_budget(ctx: TerminalContext, rf: RewardFunction) -> float:
    return -energy_excess(ctx.E_noregen_J, ctx.E_budget_J)


@terminal_term("energy_linear")
def _energy_linear(ctx: TerminalContext, rf: RewardFunction) -> float:
    return -ctx.E_noregen_J / ctx.E_ref_J


def closeness(err: float, tol: float, far: float, near: float = 1.0) -> float:
    """Two-scale closeness in (0, 1]: 0.5 exp(-|e|/(near tol)) + 0.5 exp(-|e|/(far tol)).

    ``err`` and ``tol`` in the same unit; ``near`` and ``far`` are multiples of ``tol``.
    """
    a = abs(err)
    return 0.5 * math.exp(-a / (near * tol)) + 0.5 * math.exp(-a / (far * tol))


@terminal_term("closeness")
def _closeness(ctx: TerminalContext, rf: RewardFunction) -> float:
    """Bounded joint arrival score in [0, 1] (D-031, D-033): high only if position, brake speed
    and residual are all close to zero, scaled down by exp(-k * energy excess over the budget)
    and by exp(-k_eff * E / E_ref) (a pull toward low energy also below the budget)."""
    p, t = rf.rp, rf.task
    res = _theta_res_deg(ctx, p.residual_metric)
    if not math.isfinite(res):
        return 0.0
    near = p.closeness_near
    c = (closeness(ctx.pos_err_m, t.tol_pos, p.closeness_far_pos, near)
         * closeness(ctx.v_brake_mps, t.tol_vel, p.closeness_far_vel, near)
         * closeness(res, t.tol_residual_deg, p.closeness_far_res, near))
    e = math.exp(-p.closeness_energy_k * energy_excess(ctx.E_noregen_J, ctx.E_budget_J))
    f = p.factors
    if f is not None:  # D-044 multiplicative factors (T4 transit swing, T5 smoothness)
        if f.transit_k > 0 and math.isfinite(ctx.transit_swing):
            e *= math.exp(-f.transit_k * ctx.transit_swing / f.transit_ref)
        if f.smooth_k > 0 and math.isfinite(ctx.J_du):
            e *= math.exp(-f.smooth_k * max(0.0, ctx.J_du / f.smooth_ref - 1.0))
    if p.closeness_energy_eff > 0 and ctx.E_ref_J > 0:
        e *= math.exp(-p.closeness_energy_eff * ctx.E_noregen_J / ctx.E_ref_J)
    return c * e


@terminal_term("success", default=1.0)
def _success(ctx: TerminalContext, rf: RewardFunction) -> float:
    return 1.0 if ctx.success else 0.0


@terminal_term("failure", default=10.0, weight_key="fail")
def _failure(ctx: TerminalContext, rf: RewardFunction) -> float:
    return -1.0


def energy_excess(E_noregen: float, E_budget: float) -> float:
    """Relative budget excess ``max(0, E / E_budget - 1)`` (0 if the budget is disabled)."""
    if not math.isfinite(E_budget) or E_budget <= 0:
        return 0.0
    return max(0.0, E_noregen / E_budget - 1.0)


# --------------------------------------------------------------------------------------------
# Reward forms
# --------------------------------------------------------------------------------------------
REWARD_FORMS: dict[str, type[RewardFunction]] = {}
_OVERRIDE_BUDGET_KEYS = ("factor", "lambda")


def reward_form(name: str) -> Callable[[type], type]:
    """Class decorator registering a reward form (``form:`` in the reward YAML)."""
    def deco(cls: type) -> type:
        REWARD_FORMS[name] = cls
        return cls
    return deco


@reward_form("terminal_hinge")
class RewardFunction:
    """Weighted sum of named terms (default form ``terminal_hinge``).

    Args:
        rp: reward parameters. task: tolerances and target. E_ref [J]: energy normalization
        (E_ZV at nominal l; 1.0 if the env has no reference because the budget is off).
    """

    def __init__(self, rp: RewardParams, task: TaskParams, E_ref: float) -> None:
        self.rp = rp
        self.task = task
        self.E_ref = E_ref
        self.D = abs(task.x_target - task.x0)
        self.E_budget = math.inf
        self._pending: dict[str, Any] | None = None

    # ---------------------------------------------------------------- helpers
    def phi(self, x: float) -> float:
        """Potential ``-|x_target - x| / D`` [-] for the progress term."""
        return -abs(self.task.x_target - x) / self.D

    def weight(self, spec: TermSpec) -> float:
        """Weight of a registered term."""
        if spec.weight_key is None:
            return float(self.rp.energy_budget.lam)
        return float(self.rp.weights[spec.weight_key])

    def _weighted(self, spec: TermSpec, ctx: Any) -> float:
        v = float(spec.fn(ctx, self))
        if not math.isfinite(v):  # e.g. NaN state on a failure step
            v = 0.0
        c = self.rp.clip.get(spec.name)
        if c is not None:
            v = math.copysign(min(abs(v), float(c)), v)
        w = self.weight(spec)
        return w * v if w != 0.0 else 0.0

    # ---------------------------------------------------------------- episode API
    def reset(self, E_zv: float) -> float:
        """Start an episode; apply pending overrides. ``E_zv`` [J] = E_ZV(l) of this episode.

        Returns the episode's energy budget E_budget [J] (``inf`` if the budget is off).
        """
        if self._pending is not None:
            self.rp = apply_reward_overrides(self.rp, self._pending)
            self._pending = None
        eb = self.rp.energy_budget
        if eb.mode == "none":
            self.E_budget = math.inf
        elif eb.mode == "absolute":
            self.E_budget = float(eb.factor)
        else:
            self.E_budget = float(eb.factor) * E_zv
        return self.E_budget

    def step(self, ctx: StepContext) -> tuple[float, dict[str, float]]:
        """Per-step reward and weighted terms."""
        terms = {n: self._weighted(TERMS[n], ctx) for n in STEP_TERMS}
        return float(sum(terms.values())), terms

    def terminal(self, ctx: TerminalContext
                 ) -> tuple[float, dict[str, float], dict[str, float]]:
        """Terminal reward, weighted terms and constraint costs.

        On failure only the ``failure`` term is returned and the costs are 0.
        """
        if ctx.failure is not None:
            terms = {"failure": self._weighted(TERMS["failure"], ctx)}
            return terms["failure"], terms, {"energy_excess": 0.0, "residual_excess": 0.0}
        terms = {n: self._weighted(TERMS[n], ctx) for n in TERMINAL_TERMS if n != "failure"}
        theta_res = _theta_res_deg(ctx, self.rp.residual_metric)
        g = self.rp.gated_energy
        if g is not None:  # D-053 E2: energy bonus only for a task success (energy excluded)
            t = self.task
            ok = (abs(ctx.pos_err_m) <= t.tol_pos and abs(ctx.v_brake_mps) <= t.tol_vel
                  and math.isfinite(theta_res) and theta_res <= t.tol_residual_deg)
            ratio = ctx.E_noregen_J / ctx.E_ref_J if ctx.E_ref_J > 0 else math.inf
            terms["gated_energy"] = (g.weight * min(1.0, max(0.0, (g.E_hi - ratio) / g.span))
                                     if ok else 0.0)
        costs = {
            "energy_excess": energy_excess(ctx.E_noregen_J, ctx.E_budget_J),
            "residual_excess": max(0.0, theta_res / self.task.tol_residual_deg - 1.0),
        }
        return float(sum(terms.values())), terms, costs

    def set_overrides(self, overrides: dict[str, Any]) -> None:
        """Runtime change (curriculum) taking effect at the next :meth:`reset`.

        Allowed: ``{"weights": {...}, "energy_budget": {"factor": f, "lambda": lam}}``.
        """
        apply_reward_overrides(self.rp, overrides)  # validate now, raise early
        merged = dict(self._pending or {})
        for k, v in overrides.items():
            merged[k] = {**merged.get(k, {}), **v}
        self._pending = merged


def closeness_v8(eps: float, scales: tuple[float, ...]) -> float:
    """Multi-scale closeness in (0, 1]: mean over s of 1 / (1 + (eps/s)^2); eps >= 0 normalized
    error. Never exactly 0, 0.5 + at eps = tol for s = 1, a gradient remains at eps ~ 100."""
    e = abs(eps)
    return sum(1.0 / (1.0 + (e / s) ** 2) for s in scales) / len(scales)


def energy_penalty_v8(excess: float, cap: float, slope: float, shape: str) -> float:
    """Magnitude (>= 0, <= cap) of the v8 energy term for a relative budget excess >= 0.

    ``linear_cap`` (v8): min(cap, slope x), flat once x >= cap / slope (no gradient beyond).
    ``rational`` (v8.1, D-038): cap * slope x / (1 + slope x), strictly increasing for all x.
    """
    x = max(0.0, excess)
    if shape == "linear_cap":
        return min(cap, slope * x)
    if shape == "rational":
        return cap * slope * x / (1.0 + slope * x)
    raise ValueError(f"unknown v8 hinge_shape {shape!r}")


@reward_form("v8")
class RewardV8(RewardFunction):
    """Reward v8 (D-036): bounded terminal closeness + success bonus + capped energy hinge, crash
    -1, and potential-based shaping (Ng et al. 1999) with Phi(terminal) = 0.

    Every arrival scores >= -hinge_cap > -1 = crash (with the default cap 0.5), so crashing
    never pays. ``rp.v8`` must be set.
    """

    def __init__(self, rp: RewardParams, task: TaskParams, E_ref: float) -> None:
        super().__init__(rp, task, E_ref)
        if rp.v8 is None:
            raise ValueError("reward.form = v8 needs a reward.v8 block")

    def potential(self, x: float, xdot: float, theta: float, thetadot: float,
                  omega_n: float) -> float:
        """Phi(s) [-] of a non-terminal state (SI inputs)."""
        p = self.rp.v8
        assert p is not None
        A = math.sqrt(theta * theta + (thetadot / omega_n) ** 2)
        e = (self.task.x_target - x) / self.D
        return -p.shaping_beta * (e * e + (xdot / p.shaping_v_ref) ** 2
                                  + (A / math.radians(p.shaping_a_ref_deg)) ** 2)

    def step(self, ctx: StepContext) -> tuple[float, dict[str, float]]:
        """Shaping term only: gamma Phi(s') - Phi(s), with Phi(s') = 0 on the final step."""
        phi0 = self.potential(ctx.x, ctx.xdot, ctx.theta_prev, ctx.thetadot_prev, ctx.omega_n)
        phi1 = 0.0 if ctx.terminal else self.potential(ctx.x_next, ctx.xdot_next, ctx.theta,
                                                       ctx.thetadot, ctx.omega_n)
        v = self.rp.gamma * phi1 - phi0
        if not math.isfinite(v):
            v = 0.0
        return v, {"shaping_v8": v}

    def terminal(self, ctx: TerminalContext
                 ) -> tuple[float, dict[str, float], dict[str, float]]:
        """Terminal terms (see the class docstring)."""
        p = self.rp.v8
        assert p is not None
        if ctx.failure is not None:
            v = -float(self.rp.weights["fail"])
            return v, {"failure": v}, {"energy_excess": 0.0, "residual_excess": 0.0}
        t = self.task
        res = _theta_res_deg(ctx, self.rp.residual_metric)
        eps = (abs(ctx.pos_err_m) / t.tol_pos, abs(ctx.v_brake_mps) / t.tol_vel,
               (res if math.isfinite(res) else 1e9) / t.tol_residual_deg)
        cs = [closeness_v8(e, p.closeness_scales) for e in eps]
        excess = energy_excess(ctx.E_noregen_J, ctx.E_budget_J)
        ok = all(e <= 1.0 for e in eps) and excess <= 0.0
        if p.combine == "product":  # v9 (D-039): v6 structure, nothing for parking, energy x
            c = cs[0] * cs[1] * cs[2] * math.exp(-p.energy_factor_k * excess)
            hinge = 0.0
        elif p.combine == "mean":
            c = sum(cs) / 3.0
            hinge = -energy_penalty_v8(excess, p.hinge_cap, p.hinge_slope, p.hinge_shape)
        else:
            raise ValueError(f"unknown v8 combine {p.combine!r}")
        terms = {"closeness_v8": p.closeness_weight * c,
                 "success_v8": p.success_bonus if ok else 0.0,
                 "energy_hinge_v8": hinge}
        costs = {"energy_excess": excess,
                 "residual_excess": max(0.0, res / t.tol_residual_deg - 1.0)}
        return float(sum(terms.values())), terms, costs


@reward_form("v10_1")
class RewardV10(RewardFunction):
    """Reward v10.1 (D-042): log-space terminal reward, no per-step reward.

    r_T = B [D-034 primary success] - ln(1 + |e_x|/tol_x) - ln(1 + |v_b|/tol_v)
          - ln(1 + theta_res/tol_res) - lam_E z_E,  z_E = max(0, E / (E_ref_factor E_ZV) - 1)
    (optionally z_E <= cap); failure: ``r_fail`` (below the worst possible arrival,
    results/phase2/phase0_rfail.md). E_ZV = E_budget / energy_budget.factor (per episode).
    """

    def __init__(self, rp: RewardParams, task: TaskParams, E_ref: float) -> None:
        super().__init__(rp, task, E_ref)
        if rp.v10 is None:
            raise ValueError("reward.form = v10_1 needs a reward.v10 block")

    def step(self, ctx: StepContext) -> tuple[float, dict[str, float]]:
        """No per-step reward."""
        return 0.0, {}

    def terminal(self, ctx: TerminalContext
                 ) -> tuple[float, dict[str, float], dict[str, float]]:
        """Terminal terms: ``success_v10``, ``closeness_log``, ``energy_v10`` (or ``failure``)."""
        from crane_rl.analysis.metrics import primary_success

        p = self.rp.v10
        assert p is not None
        if ctx.failure is not None:
            return p.r_fail, {"failure": p.r_fail}, {"energy_excess": 0.0,
                                                      "residual_excess": 0.0}
        t = self.task
        res = _theta_res_deg(ctx, self.rp.residual_metric)
        res = res if math.isfinite(res) else 90.0
        J_p = (math.log1p(abs(ctx.pos_err_m) / t.tol_pos)
               + math.log1p(abs(ctx.v_brake_mps) / t.tol_vel)
               + math.log1p(abs(res) / t.tol_residual_deg))
        E_zv = ctx.E_budget_J / float(self.rp.energy_budget.factor)
        z_E = max(0.0, ctx.E_noregen_J / (p.E_ref_factor * E_zv) - 1.0)
        if p.cap is not None:
            z_E = min(z_E, p.cap)
        ok = primary_success(ctx.success, ctx.E_noregen_J, ctx.E_budget_J)
        terms = {"success_v10": p.success_bonus if ok else 0.0, "closeness_log": -J_p,
                 "energy_v10": -p.lam_E * z_E}
        costs = {"energy_excess": energy_excess(ctx.E_noregen_J, ctx.E_budget_J),
                 "residual_excess": max(0.0, res / t.tol_residual_deg - 1.0)}
        return float(sum(terms.values())), terms, costs


@reward_form("v11")
class RewardV11(RewardFunction):
    """Reward v11 (D-044): like v10.1, but the swing term is ln(1 + X_band / x_tol), where
    X_band is the RMS over omega in [band_lo, band_hi] omega_n of the trolley acceleration's
    excitation |X(omega)| normalized by the unshaped profile's (computed by the env). Rewards
    not exciting the pendulum mode over a frequency band (the input-shaping principle) without
    prescribing how. Primary success (D-034) and failure as v10.1."""

    def __init__(self, rp: RewardParams, task: TaskParams, E_ref: float) -> None:
        super().__init__(rp, task, E_ref)
        if rp.v11 is None:
            raise ValueError("reward.form = v11 needs a reward.v11 block")

    def step(self, ctx: StepContext) -> tuple[float, dict[str, float]]:
        """No per-step reward."""
        return 0.0, {}

    def terminal(self, ctx: TerminalContext
                 ) -> tuple[float, dict[str, float], dict[str, float]]:
        """Terminal terms ``success_v11``, ``closeness_log``, ``band_excitation``, ``energy``."""
        from crane_rl.analysis.metrics import primary_success

        p = self.rp.v11
        assert p is not None
        if ctx.failure is not None:
            return p.r_fail, {"failure": p.r_fail}, {"energy_excess": 0.0,
                                                      "residual_excess": 0.0}
        t = self.task
        xb = ctx.band_excitation if math.isfinite(ctx.band_excitation) else 100.0
        J = (math.log1p(abs(ctx.pos_err_m) / t.tol_pos)
             + math.log1p(abs(ctx.v_brake_mps) / t.tol_vel))
        E_zv = ctx.E_budget_J / float(self.rp.energy_budget.factor)
        z_E = max(0.0, ctx.E_noregen_J / (p.E_ref_factor * E_zv) - 1.0)
        ok = primary_success(ctx.success, ctx.E_noregen_J, ctx.E_budget_J)
        terms = {"success_v11": p.success_bonus if ok else 0.0, "closeness_log": -J,
                 "band_excitation": -math.log1p(xb / p.x_tol), "energy_v11": -p.lam_E * z_E}
        res = _theta_res_deg(ctx, self.rp.residual_metric)
        costs = {"energy_excess": energy_excess(ctx.E_noregen_J, ctx.E_budget_J),
                 "residual_excess": max(0.0, res / t.tol_residual_deg - 1.0)
                 if math.isfinite(res) else 0.0}
        return float(sum(terms.values())), terms, costs


def apply_reward_overrides(rp: RewardParams, overrides: dict[str, Any]) -> RewardParams:
    """Return ``rp`` with ``weights`` / ``energy_budget.factor|lambda`` overrides applied."""
    unknown = set(overrides) - {"weights", "energy_budget"}
    if unknown:
        raise ValueError(f"reward overrides: only weights / energy_budget allowed, got "
                         f"{sorted(unknown)}")
    weights = dict(rp.weights)
    for k, v in overrides.get("weights", {}).items():
        if k not in weights:
            raise ValueError(f"reward overrides: unknown weight {k!r}")
        weights[k] = float(v)
    eb = rp.energy_budget
    ebo = overrides.get("energy_budget", {})
    bad = set(ebo) - set(_OVERRIDE_BUDGET_KEYS)
    if bad:
        raise ValueError(f"reward overrides: energy_budget keys must be factor/lambda, got "
                         f"{sorted(bad)}")
    eb = dataclasses.replace(eb, factor=float(ebo.get("factor", eb.factor)),
                             lam=float(ebo.get("lambda", eb.lam)))
    return dataclasses.replace(rp, weights=weights, energy_budget=eb)


def make_reward(rp: RewardParams, task: TaskParams, E_ref: float) -> RewardFunction:
    """Instantiate the reward form ``rp.form``."""
    if rp.form not in REWARD_FORMS:
        raise ValueError(f"unknown reward form {rp.form!r}; known: {sorted(REWARD_FORMS)}")
    return REWARD_FORMS[rp.form](rp, task, E_ref)


def needs_energy_reference(rp: RewardParams) -> bool:
    """Whether E_ref = E_ZV(nominal) is needed (energy budget on or an energy term weighted).
    Without it the env passes E_ref = 1.0 (only the reference-table builder runs that way)."""
    return (rp.energy_budget.mode != "none" or rp.weights["step_energy"] != 0.0
            or rp.weights["energy_linear"] != 0.0)


PENALTY_TERMS = ("pos", "pos_log", "vel", "residual", "residual_log", "energy_budget",
                 "energy_linear")


def max_terminal_penalty(rp: RewardParams) -> float:
    """Worst-case total weighted penalty of a non-failure terminal step (from the clips).

    ``inf`` if a penalty term with non-zero weight is unclipped. A reward is free of the
    "crash on purpose" exploit only if the failure penalty exceeds this value (D-026).
    """
    total = 0.0
    for name in PENALTY_TERMS:
        spec = TERMS[name]
        w = abs(rp.energy_budget.lam if spec.weight_key is None else rp.weights[spec.weight_key])
        if w == 0.0:
            continue
        c = rp.clip.get(name)
        if c is None:
            return math.inf
        total += w * float(c)
    return total


def validate_reward_params(rp: RewardParams) -> None:
    """Raise ``ValueError`` on unknown form / weight / clip keys or invalid values."""
    if rp.form not in REWARD_FORMS:
        raise ValueError(f"reward.form = {rp.form!r} is not one of {sorted(REWARD_FORMS)}")
    unknown = set(rp.weights) - set(weight_keys())
    if unknown:
        raise ValueError(f"reward.weights: unknown terms {sorted(unknown)}")
    missing = set(weight_keys()) - set(rp.weights)
    if missing:
        raise ValueError(f"reward.weights: missing terms {sorted(missing)}")
    bad_clip = set(rp.clip) - set(TERMS)
    if bad_clip:
        raise ValueError(f"reward.clip: unknown terms {sorted(bad_clip)}")
    for k, c in rp.clip.items():
        if not (isinstance(c, (int, float)) and c > 0):
            raise ValueError(f"reward.clip.{k} must be positive, got {c!r}")
    if rp.residual_metric not in RESIDUAL_METRICS:
        raise ValueError(f"reward.residual_metric must be one of {RESIDUAL_METRICS}")
    far = min(rp.closeness_far_pos, rp.closeness_far_vel, rp.closeness_far_res)
    if far < 1.0 or rp.closeness_energy_k < 0:
        raise ValueError("reward.closeness_far_* must be >= 1, closeness_energy_k >= 0")
    if not (0 < rp.closeness_near <= far) or rp.closeness_energy_eff < 0:
        raise ValueError("reward.closeness_near must be in (0, closeness_far_*], "
                         "closeness_energy_eff >= 0")
    if rp.residual_floor_deg <= 0 or rp.sway_scale_deg <= 0 or rp.pos_floor_m <= 0:
        raise ValueError("reward.residual_floor_deg, sway_scale_deg and pos_floor_m must be "
                         "positive")
