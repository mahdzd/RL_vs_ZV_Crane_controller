"""Typed configuration: frozen dataclasses, YAML loading, dotted overrides, validation.

All values are SI unless the key name ends in ``_deg``. Derived quantities (Section 3.2 of the
spec) are computed by :func:`compute_derived` and never stored in YAML.

A YAML file may contain ``base: other.yaml`` (path relative to the file); the base file is loaded
first and the current file is deep-merged on top of it.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

OBS_MODES = ("full", "trolley_only", "open_loop", "full_v8")
DURATION_MATCHES = ("zv", "zvd", "fixed")
PROFILE_TYPES = ("trapezoidal", "min_jerk")
BUDGET_MODES = ("relative_to_zv", "absolute", "none")
DISTS = ("fixed", "uniform", "loguniform")
RANDOMIZABLE_PLANT_FIELDS = ("l", "mp", "b_visc", "f_coulomb")
_DT_TOL = 1e-9


# --------------------------------------------------------------------------------------------
# Parameter groups
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PlantParams:
    """Trolley + hanging pendulum parameters.

    Attributes: mc trolley mass [kg], mp payload mass [kg], l cable length [m], zeta payload
    damping ratio [-], g gravity [m/s^2], b_visc trolley viscous friction [N s/m], f_coulomb
    trolley Coulomb friction [N], coulomb_eps tanh smoothing speed [m/s].
    """

    mc: float = 20.0
    mp: float = 40.0
    l: float = 6.0  # noqa: E741  (spec symbol)
    zeta: float = 0.005
    g: float = 9.81
    b_visc: float = 5.0
    f_coulomb: float = 5.0
    coulomb_eps: float = 0.01


@dataclass(frozen=True)
class MotorParams:
    """DC motor, gear and pulley parameters.

    Attributes: R armature resistance [ohm], Kt torque constant [N m/A], Ke back-EMF constant
    [V s/rad], N gear ratio [-], r pulley radius [m], J_m rotor inertia [kg m^2], V_max supply
    voltage [V], i_max drive current limit [A], eta_regen partial-regeneration efficiency [-].
    """

    R: float = 0.5
    Kt: float = 0.05
    Ke: float = 0.05
    N: float = 10.0
    r: float = 0.05
    J_m: float = 1.0e-4
    V_max: float = 24.0
    i_max: float = 12.0
    eta_regen: float = 0.6


@dataclass(frozen=True)
class BaseProfileParams:
    """Unshaped reference profile: type, v_max [m/s], a_max [m/s^2], T [s] (min_jerk only)."""

    type: str = "trapezoidal"
    v_max: float = 1.0
    a_max: float = 0.5
    T: float | None = None


@dataclass(frozen=True)
class TaskParams:
    """Rest-to-rest task: positions [m], durations [s], tolerances [m, m/s, deg]."""

    x0: float = 0.0
    x_target: float = 4.0
    base_profile: BaseProfileParams = field(default_factory=BaseProfileParams)
    duration_match: str = "zv"
    T_fixed: float | None = None
    T_hold: float = 10.0
    tol_pos: float = 0.02
    tol_vel: float = 0.05
    tol_residual_deg: float = 0.5


@dataclass(frozen=True)
class SimParams:
    """Time steps [s]: physics (RK4) and control (zero-order hold)."""

    dt_phys: float = 0.005
    dt_ctrl: float = 0.05


@dataclass(frozen=True)
class ObsScales:
    """Normalization scales: x [m], xdot [m/s], theta [rad], thetadot [rad/s]."""

    x: float = 4.0
    xdot: float = 1.0
    theta: float = 0.1
    thetadot: float = 0.15


@dataclass(frozen=True)
class ObsParams:
    """Observation configuration (protocol P-10)."""

    mode: str = "full"
    oracle: bool = False
    include_energy: bool = True
    include_prev_action: bool = True
    scales: ObsScales = field(default_factory=ObsScales)


@dataclass(frozen=True)
class ActionParams:
    """Optional action processing: rate_limit [-/step], lowpass_tau [s], delay_steps [steps]."""

    rate_limit: float | None = None
    lowpass_tau: float | None = None
    delay_steps: int = 0


def _parse_weights(value: Any) -> dict[str, float]:
    """Reward weights: missing registered terms get their env-spec default (unknown keys are
    kept so that validation reports them)."""
    from crane_rl.envs.rewards import default_weights

    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise ValueError(f"reward.weights: expected a mapping, got {type(value).__name__}")
    out = default_weights()
    out.update({str(k): float(v) for k, v in value.items()})
    return out


def _default_weights() -> dict[str, float]:
    return _parse_weights({})


def _parse_clip(value: Any) -> dict[str, float]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"reward.clip: expected a mapping, got {type(value).__name__}")
    return {str(k): float(v) for k, v in value.items()}


@dataclass(frozen=True)
class EnergyBudgetParams:
    """Energy budget: mode, factor (x E_ZV or J if absolute), lam = hinge weight (YAML: lambda)."""

    mode: str = "relative_to_zv"
    factor: float = 1.2
    lam: float = field(default=10.0, metadata={"yaml": "lambda"})


def _parse_v8(value: Any) -> V8Params | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"reward.v8: expected a mapping, got {type(value).__name__}")
    data = dict(value)
    if "closeness_scales" in data:
        data["closeness_scales"] = tuple(float(v) for v in data["closeness_scales"])
    known = {f.name for f in dataclasses.fields(V8Params)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"reward.v8: unknown keys {sorted(unknown)}")
    return V8Params(**{k: (v if isinstance(v, (tuple, str)) else float(v))
                       for k, v in data.items()})


def _dump_v8(value: V8Params | None) -> Any:
    if value is None:
        return None
    out = dataclasses.asdict(value)
    out["closeness_scales"] = list(value.closeness_scales)
    # fields added after v8 are omitted at their defaults so v8 / v8.1 configs keep their hash
    for k, default in (("hinge_shape", "linear_cap"), ("combine", "mean"),
                       ("energy_factor_k", 1.0)):
        if out.get(k) == default:
            del out[k]
    return out


@dataclass(frozen=True)
class V8Params:
    """Settings of the ``v8`` reward form (D-036). Errors are normalized by the task tolerances.

    ``closeness_scales``: multiples s of the tolerance in c(e) = mean_s 1 / (1 + (e/s)^2);
    ``closeness_weight``: weight of mean(c_x, c_v, c_res); ``success_bonus``: added when all
    three errors are within tolerance and E <= E_budget; energy hinge = -min(hinge_cap,
    hinge_slope * max(0, E/E_budget - 1)); potential shaping gamma Phi(s') - Phi(s) with
    Phi = -shaping_beta [(e_x/D)^2 + (xdot/shaping_v_ref)^2 + (A/A_ref)^2], A = sqrt(theta^2 +
    (thetadot/omega_n)^2) [rad], A_ref = shaping_a_ref_deg, Phi(terminal) = 0.
    ``shaping_v_ref`` [m/s]. ``hinge_shape``: ``linear_cap`` (v8) = -min(cap, slope x), or
    ``rational`` (v8.1, D-038) = -cap * slope x / (1 + slope x), x = max(0, E/E_budget - 1),
    which keeps a gradient at any excess. ``combine``: ``mean`` (v8) = w mean(c) + additive energy
    term, or ``product`` (v9, D-039) = w c_x c_v c_r exp(-energy_factor_k x) with no additive
    energy term (the v6 structure).
    """

    closeness_scales: tuple[float, ...] = (1.0, 10.0, 100.0)
    closeness_weight: float = 10.0
    success_bonus: float = 10.0
    hinge_slope: float = 5.0
    hinge_cap: float = 0.5
    shaping_beta: float = 1.0
    shaping_a_ref_deg: float = 5.0
    shaping_v_ref: float = 1.0
    hinge_shape: str = "linear_cap"  # v8: linear_cap; v8.1 (D-038): rational
    combine: str = "mean"  # v8/v8.1: mean + additive energy term; v9 (D-039): product
    energy_factor_k: float = 1.0  # v9: closeness x exp(-k max(0, E/E_budget - 1))


@dataclass(frozen=True)
class V10Params:
    """Settings of the ``v10_1`` reward form (D-042, Phase 2 plan).

    r_T = B [primary success] - sum_i ln(1 + |err_i| / tol_i) - lam_E max(0, E/(E_ref_factor
    E_ZV) - 1) (optionally capped at ``cap``); failure = ``r_fail``.
    """

    success_bonus: float = 5.0
    lam_E: float = 3.0
    E_ref_factor: float = 1.1
    cap: float | None = None
    r_fail: float = -58.0


def _parse_v10(value: Any) -> V10Params | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"reward.v10: expected a mapping, got {type(value).__name__}")
    known = {f.name for f in dataclasses.fields(V10Params)}
    if set(value) - known:
        raise ValueError(f"reward.v10: unknown keys {sorted(set(value) - known)}")
    return V10Params(**{k: (None if v is None else float(v)) for k, v in value.items()})


def _dump_v10(value: V10Params | None) -> Any:
    return None if value is None else dataclasses.asdict(value)


@dataclass(frozen=True)
class V11Params:
    """Reward v11 (D-044): log-space terminal reward whose swing term is the band excitation of
    the trolley acceleration around omega_n (what input shaping minimizes), not the hold-phase
    residual. ``band_lo``/``band_hi`` [x omega_n], ``n_freq`` grid points, ``x_tol`` normalized
    excitation corresponding to ~0.5 deg residual; other fields as v10.1."""

    success_bonus: float = 5.0
    lam_E: float = 3.0
    E_ref_factor: float = 1.1
    band_lo: float = 0.85
    band_hi: float = 1.15
    n_freq: int = 31
    x_tol: float = 0.085
    r_fail: float = -58.0


@dataclass(frozen=True)
class GatedEnergyParams:
    """Success-gated energy bonus on the arrival reward (D-053 arm E2):
    ``1[|e_x| <= tol_pos, |v_b| <= tol_vel, residual <= tol_res] * weight *
    clip((E_hi - E/E_ZV) / span, 0, 1)``; zero at >= ``E_hi`` x E_ZV, ``weight`` at <=
    ``E_hi - span``. Energy can never be bought by giving up the task (the v7 lesson)."""

    weight: float = 5.0
    E_hi: float = 1.0
    span: float = 0.3


@dataclass(frozen=True)
class ProductFactors:
    """Extra multiplicative factors on the v6 ``closeness`` arrival score (D-044):
    ``transit_k`` x int theta^2 dt over the move / ``transit_ref`` [rad^2 s] (T4), and
    ``smooth_k`` x max(0, J_du / ``smooth_ref`` - 1) (T5, J_du [1/s] of the action sequence)."""

    transit_k: float = 0.0
    transit_ref: float = 1.0
    smooth_k: float = 0.0
    smooth_ref: float = 1.0


def _parse_block(cls: type) -> Any:
    def parse(value: Any) -> Any:
        if value is None:
            return None
        if not isinstance(value, dict):
            raise ValueError(f"reward.{cls.__name__}: expected a mapping")
        known = {f.name: f for f in dataclasses.fields(cls)}
        if set(value) - set(known):
            raise ValueError(f"reward block {cls.__name__}: unknown keys "
                             f"{sorted(set(value) - set(known))}")
        return cls(**{k: (int(v) if known[k].type in ("int", int) else float(v))
                      for k, v in value.items()})
    return parse


def _dump_block(value: Any) -> Any:
    return None if value is None else dataclasses.asdict(value)


@dataclass(frozen=True)
class RewardParams:
    """Reward configuration (PPO spec Section 2; terms in ``crane_rl.envs.rewards``).

    ``weights``: one weight per registered term (key ``fail`` for the failure term; the
    energy-budget term uses ``energy_budget.lambda``). ``clip``: bound on the absolute unweighted
    value per term name. ``residual_metric``: max | rms | amp_lin. ``pos_floor_m`` [m] for
    ``pos_log``; ``closeness_far_*`` far scales of the ``closeness`` term in multiples of the
    tolerance, ``closeness_near`` its inner scale in multiples of the tolerance (1 in v6,
    0.5 in v7), ``closeness_energy_k`` its energy-excess rate, ``closeness_energy_eff`` its
    rate on E / E_ref below and above the budget (0 in v6); ``residual_floor_deg`` [deg]
    for ``residual_log``; ``sway_scale_deg`` [deg] for ``sway``; ``gamma`` for ``progress``.
    """

    form: str = "terminal_hinge"
    residual_metric: str = "max"
    residual_floor_deg: float = 0.01
    sway_scale_deg: float = 5.0
    pos_floor_m: float = 0.005
    closeness_far_pos: float = 50.0
    closeness_far_vel: float = 10.0
    closeness_far_res: float = 10.0
    closeness_energy_k: float = 1.0
    closeness_near: float = 1.0
    closeness_energy_eff: float = 0.0
    weights: dict[str, float] = field(default_factory=_default_weights,
                                      metadata={"parse": _parse_weights, "dump": dict})
    clip: dict[str, float] = field(default_factory=dict,
                                   metadata={"parse": _parse_clip, "dump": dict})
    energy_budget: EnergyBudgetParams = field(default_factory=EnergyBudgetParams)
    gamma: float = 0.99
    v8: V8Params | None = field(default=None, metadata={"parse": _parse_v8, "dump": _dump_v8,
                                                        "omit_if_none": True})
    v10: V10Params | None = field(default=None, metadata={"parse": _parse_v10,
                                                          "dump": _dump_v10, "omit_if_none": True})
    v11: V11Params | None = field(default=None, metadata={
        "parse": _parse_block(V11Params), "dump": _dump_block, "omit_if_none": True})
    factors: ProductFactors | None = field(default=None, metadata={
        "parse": _parse_block(ProductFactors), "dump": _dump_block, "omit_if_none": True})
    gated_energy: GatedEnergyParams | None = field(default=None, metadata={
        "parse": _parse_block(GatedEnergyParams), "dump": _dump_block, "omit_if_none": True})


@dataclass(frozen=True)
class FailureParams:
    """Early-termination limits: theta_max_deg [deg], rail_min / rail_max [m]."""

    theta_max_deg: float = 30.0
    rail_min: float = -1.0
    rail_max: float = 5.0


@dataclass(frozen=True)
class RangeSpec:
    """A randomized scalar: dist in {fixed, uniform, loguniform}, bounds low/high (SI)."""

    dist: str = "fixed"
    low: float = 0.0
    high: float = 0.0


@dataclass(frozen=True)
class NoiseStd:
    """Sensor noise standard deviations: x [m], xdot [m/s], theta [rad], thetadot [rad/s]."""

    x: float = 0.0
    xdot: float = 0.0
    theta: float = 0.0
    thetadot: float = 0.0


@dataclass(frozen=True)
class IntRange:
    """Inclusive integer range."""

    low: int = 0
    high: int = 0


def _parse_range(value: Any) -> RangeSpec | None:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return RangeSpec("fixed", float(value), float(value))
    if isinstance(value, dict):
        unknown = set(value) - {"dist", "low", "high", "value"}
        if unknown:
            raise ValueError(f"unknown keys in range spec: {sorted(unknown)}")
        if "value" in value:
            v = float(value["value"])
            return RangeSpec("fixed", v, v)
        return RangeSpec(str(value.get("dist", "uniform")), float(value["low"]),
                         float(value["high"]))
    raise ValueError(f"invalid range spec: {value!r}")


def _dump_range(spec: RangeSpec | None) -> Any:
    if spec is None:
        return None
    return {"dist": spec.dist, "low": spec.low, "high": spec.high}


def _parse_held_out(value: Any) -> dict[str, tuple[tuple[float, float], ...]]:
    if not value:
        return {}
    out: dict[str, tuple[tuple[float, float], ...]] = {}
    for key, bands in value.items():
        out[str(key)] = tuple((float(lo), float(hi)) for lo, hi in bands)
    return out


def _dump_held_out(value: dict[str, tuple[tuple[float, float], ...]]) -> Any:
    return {k: [[lo, hi] for lo, hi in v] for k, v in value.items()}


@dataclass(frozen=True)
class RandomizationParams:
    """Domain randomization (protocol P-11). A ``None`` field means "use the nominal value"."""

    enabled: bool = False
    l: RangeSpec | None = field(  # noqa: E741
        default=None, metadata={"parse": _parse_range, "dump": _dump_range})
    mp: RangeSpec | None = field(
        default=None, metadata={"parse": _parse_range, "dump": _dump_range})
    b_visc: RangeSpec | None = field(
        default=None, metadata={"parse": _parse_range, "dump": _dump_range})
    f_coulomb: RangeSpec | None = field(
        default=None, metadata={"parse": _parse_range, "dump": _dump_range})
    sensor_noise_std: NoiseStd = field(default_factory=NoiseStd)
    delay_steps: IntRange = field(default_factory=IntRange)
    held_out: dict[str, tuple[tuple[float, float], ...]] = field(
        default_factory=dict, metadata={"parse": _parse_held_out, "dump": _dump_held_out})


@dataclass(frozen=True)
class EnvConfig:
    """Complete environment configuration."""

    seed: int = 0
    plant: PlantParams = field(default_factory=PlantParams)
    motor: MotorParams = field(default_factory=MotorParams)
    sim: SimParams = field(default_factory=SimParams)
    task: TaskParams = field(default_factory=TaskParams)
    obs: ObsParams = field(default_factory=ObsParams)
    action: ActionParams = field(default_factory=ActionParams)
    reward: RewardParams = field(default_factory=RewardParams)
    failure: FailureParams = field(default_factory=FailureParams)
    randomization: RandomizationParams = field(default_factory=RandomizationParams)

    def to_dict(self) -> dict[str, Any]:
        """Plain nested dict using YAML key names (round-trips through :func:`config_from_dict`)."""
        return _to_dict(self)

    def replace(self, **groups: Any) -> EnvConfig:
        """Return a copy with whole groups replaced (e.g. ``plant=new_plant``)."""
        return dataclasses.replace(self, **groups)


# --------------------------------------------------------------------------------------------
# Generic dict <-> dataclass conversion
# --------------------------------------------------------------------------------------------
def _yaml_name(f: dataclasses.Field) -> str:
    return f.metadata.get("yaml", f.name)


def _nested_type(cls: type, f: dataclasses.Field) -> type | None:
    default = f.default_factory if f.default_factory is not dataclasses.MISSING else None
    if default is not None and dataclasses.is_dataclass(default):
        return default  # type: ignore[return-value]
    return None


def _from_dict(cls: type, data: dict[str, Any] | None, where: str) -> Any:
    data = {} if data is None else data
    if not isinstance(data, dict):
        raise ValueError(f"{where}: expected a mapping, got {type(data).__name__}")
    fields = {_yaml_name(f): f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(fields)
    if unknown:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for yname, f in fields.items():
        if yname not in data:
            continue
        value = data[yname]
        if "parse" in f.metadata:
            kwargs[f.name] = f.metadata["parse"](value)
        elif (sub := _nested_type(cls, f)) is not None:
            kwargs[f.name] = _from_dict(sub, value, f"{where}.{yname}")
        else:
            kwargs[f.name] = value
    return cls(**kwargs)


def _to_dict(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj):
        out: dict[str, Any] = {}
        for f in dataclasses.fields(obj):
            value = getattr(obj, f.name)
            if value is None and f.metadata.get("omit_if_none"):
                continue  # optional groups added later keep older configs' hashes unchanged
            if "dump" in f.metadata:
                out[_yaml_name(f)] = f.metadata["dump"](value)
            else:
                out[_yaml_name(f)] = _to_dict(value)
        return out
    if isinstance(obj, (list, tuple)):
        return [_to_dict(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _to_dict(v) for k, v in obj.items()}
    return obj


def _deep_merge(base: dict[str, Any], top: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in top.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_yaml_with_base(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    base = data.pop("base", None)
    if base is not None:
        data = _deep_merge(_load_yaml_with_base((path.parent / base).resolve()), data)
    return data


def apply_overrides(data: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply dotted ``key=value`` overrides (value parsed with ``yaml.safe_load``) to a raw dict."""
    data = copy.deepcopy(data)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must be key=value, got {item!r}")
        key, raw = item.split("=", 1)
        parts = key.strip().split(".")
        node = data
        for p in parts[:-1]:
            if node.get(p) is None:
                node[p] = {}
            node = node[p]
            if not isinstance(node, dict):
                raise ValueError(f"override {item!r}: {p} is not a mapping")
        node[parts[-1]] = yaml.safe_load(raw)
    return data


def config_from_dict(data: dict[str, Any], overrides: list[str] | None = None) -> EnvConfig:
    """Build and validate an :class:`EnvConfig` from a raw nested dict."""
    data = apply_overrides(data, overrides)
    data.pop("base", None)
    cfg = _from_dict(EnvConfig, data, "config")
    validate(cfg)
    return cfg


def load_reward_yaml(path: str | Path) -> dict[str, Any]:
    """Raw reward section from a ``configs/reward/*.yaml`` file (``base:`` allowed).

    Strict: every registered term must have an explicit weight, so that adding a term never
    changes an existing reward config silently.
    """
    from crane_rl.envs.rewards import weight_keys

    data = _load_yaml_with_base(Path(path))
    missing = set(weight_keys()) - set(data.get("weights") or {})
    if missing:
        raise ValueError(f"reward config {path}: missing explicit weights {sorted(missing)}")
    return data


def load_env_config(path: str | Path, overrides: list[str] | None = None,
                    reward_config: str | Path | None = None) -> EnvConfig:
    """Load an env config YAML (following ``base:`` includes), apply overrides, validate.

    Precedence: env YAML -> ``reward_config`` YAML (replaces the ``reward:`` block wholesale)
    -> dotted ``overrides``.
    """
    data = _load_yaml_with_base(Path(path))
    if reward_config is not None:
        data["reward"] = load_reward_yaml(reward_config)
    return config_from_dict(data, overrides)


def save_config(cfg: EnvConfig, path: str | Path) -> None:
    """Write the resolved config to YAML."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, sort_keys=False)


def _hash10(obj: Any) -> str:
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:10]


def config_hash(cfg: EnvConfig) -> str:
    """First 10 hex chars of SHA-256 of the canonical JSON of ``cfg.to_dict()``."""
    return _hash10(cfg.to_dict())


def reward_hash(cfg: EnvConfig) -> str:
    """First 10 hex chars of SHA-256 of the canonical JSON of the reward section."""
    return _hash10(cfg.to_dict()["reward"])


# --------------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------------
def _check_enum(value: str, allowed: tuple[str, ...], name: str) -> None:
    if value not in allowed:
        raise ValueError(f"{name} = {value!r} is not one of {allowed}")


def _check_positive(obj: Any, names: tuple[str, ...], group: str) -> None:
    for n in names:
        v = getattr(obj, n)
        if not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0):
            raise ValueError(f"{group}.{n} must be positive and finite, got {v!r}")


def validate(cfg: EnvConfig) -> None:
    """Raise ``ValueError`` with a clear message if the configuration is inconsistent."""
    p, m, s, t = cfg.plant, cfg.motor, cfg.sim, cfg.task
    _check_positive(p, ("mc", "mp", "l", "g", "coulomb_eps"), "plant")
    if p.b_visc < 0 or p.f_coulomb < 0:
        raise ValueError("plant.b_visc and plant.f_coulomb must be non-negative")
    if not 0.0 <= p.zeta < 1.0:
        raise ValueError(f"plant.zeta must satisfy 0 <= zeta < 1, got {p.zeta}")
    _check_positive(m, ("R", "Kt", "Ke", "N", "r", "V_max", "i_max"), "motor")
    if m.J_m < 0:
        raise ValueError("motor.J_m must be non-negative")
    if not 0.0 <= m.eta_regen <= 1.0:
        raise ValueError("motor.eta_regen must be in [0, 1]")
    _check_positive(s, ("dt_phys", "dt_ctrl"), "sim")
    ratio = s.dt_ctrl / s.dt_phys
    if abs(ratio - round(ratio)) * s.dt_phys > _DT_TOL or round(ratio) < 1:
        raise ValueError(
            f"sim.dt_ctrl ({s.dt_ctrl}) must be an integer multiple of sim.dt_phys ({s.dt_phys})")
    if t.x_target == t.x0:
        raise ValueError("task.x_target must differ from task.x0")
    _check_enum(t.duration_match, DURATION_MATCHES, "task.duration_match")
    _check_enum(t.base_profile.type, PROFILE_TYPES, "task.base_profile.type")
    _check_positive(t.base_profile, ("v_max", "a_max"), "task.base_profile")
    if t.base_profile.type == "min_jerk" and not (t.base_profile.T and t.base_profile.T > 0):
        raise ValueError("task.base_profile.T must be positive for min_jerk")
    if t.duration_match == "fixed" and not (t.T_fixed and t.T_fixed > 0):
        raise ValueError("task.T_fixed must be positive when duration_match = fixed")
    _check_positive(t, ("T_hold", "tol_pos", "tol_vel", "tol_residual_deg"), "task")
    _check_enum(cfg.obs.mode, OBS_MODES, "obs.mode")
    _check_positive(cfg.obs.scales, ("x", "xdot", "theta", "thetadot"), "obs.scales")
    a = cfg.action
    if a.rate_limit is not None and a.rate_limit <= 0:
        raise ValueError("action.rate_limit must be positive or null")
    if a.lowpass_tau is not None and a.lowpass_tau <= 0:
        raise ValueError("action.lowpass_tau must be positive or null")
    if int(a.delay_steps) != a.delay_steps or a.delay_steps < 0:
        raise ValueError("action.delay_steps must be a non-negative integer")
    from crane_rl.envs.rewards import validate_reward_params

    validate_reward_params(cfg.reward)
    _check_enum(cfg.reward.energy_budget.mode, BUDGET_MODES, "reward.energy_budget.mode")
    if cfg.reward.energy_budget.mode != "none" and cfg.reward.energy_budget.factor <= 0:
        raise ValueError("reward.energy_budget.factor must be positive")
    if not 0.0 < cfg.reward.gamma <= 1.0:
        raise ValueError("reward.gamma must be in (0, 1]")
    f = cfg.failure
    if f.rail_min >= f.rail_max:
        raise ValueError("failure.rail_min must be < failure.rail_max")
    if not (f.rail_min < t.x0 < f.rail_max and f.rail_min < t.x_target < f.rail_max):
        raise ValueError("task.x0 and task.x_target must lie strictly inside the rail limits")
    _check_positive(f, ("theta_max_deg",), "failure")
    r = cfg.randomization
    for name in RANDOMIZABLE_PLANT_FIELDS:
        spec: RangeSpec | None = getattr(r, name)
        if spec is None:
            continue
        _check_enum(spec.dist, DISTS, f"randomization.{name}.dist")
        if spec.low > spec.high:
            raise ValueError(f"randomization.{name}: low ({spec.low}) > high ({spec.high})")
        if spec.low <= 0 and (spec.dist == "loguniform" or name in ("l", "mp")):
            raise ValueError(f"randomization.{name}: bounds must be positive")
    if r.delay_steps.low > r.delay_steps.high or r.delay_steps.low < 0:
        raise ValueError("randomization.delay_steps: need 0 <= low <= high")
    for n in ("x", "xdot", "theta", "thetadot"):
        if getattr(r.sensor_noise_std, n) < 0:
            raise ValueError(f"randomization.sensor_noise_std.{n} must be non-negative")
    for name, bands in r.held_out.items():
        if name not in RANDOMIZABLE_PLANT_FIELDS:
            raise ValueError(f"randomization.held_out: unknown parameter {name!r}")
        for lo, hi in bands:
            if lo > hi:
                raise ValueError(f"randomization.held_out.{name}: band low > high")


# --------------------------------------------------------------------------------------------
# Derived quantities
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class DerivedParams:
    """Quantities derived from the config (spec Section 3.2). SI units.

    Plant-dependent quantities (m_eff, omega_n, ...) use the plant passed to
    :func:`compute_derived`; the task timing (T_move, n_move) always uses the nominal plant
    because the move duration is part of the task, not of the plant.
    """

    kF: float  # force per amp [N/A]
    kv: float  # back-EMF per trolley speed [V/(m/s)]
    m_eff: float  # trolley mass incl. reflected rotor inertia [kg]
    F_max: float  # peak motor force [N]
    c_emf: float  # electrical damping when shorted [N s/m]
    omega_n: float  # pendulum natural frequency [rad/s]
    omega_d: float  # damped frequency [rad/s]
    T_n: float  # natural period [s]
    T_d: float  # damped period [s]
    K: float  # shaper ratio [-]
    omega_n_nominal: float  # natural frequency at the nominal cable length [rad/s]
    T_d_nominal: float  # damped period at the nominal cable length [s]
    D: float  # travel distance x_target - x0 [m]
    T_base: float  # unshaped move time [s]
    T_move: float  # move horizon [s]
    n_move: int  # env steps per episode
    n_sub: int  # physics substeps per control step


def base_move_time(D: float, bp: BaseProfileParams) -> float:
    """Duration [s] of the unshaped base profile for travel distance ``D`` [m]."""
    D = abs(D)
    if bp.type == "min_jerk":
        assert bp.T is not None
        return float(bp.T)
    if D >= bp.v_max**2 / bp.a_max:
        return D / bp.v_max + bp.v_max / bp.a_max
    return 2.0 * math.sqrt(D / bp.a_max)


def ceil_to_multiple(T: float, dt: float) -> int:
    """Smallest integer n with n*dt >= T (tolerance 1e-9 s)."""
    return int(math.ceil(T / dt - _DT_TOL / dt))


def _pendulum(p: PlantParams) -> tuple[float, float, float]:
    omega_n = math.sqrt(p.g / p.l)
    omega_d = omega_n * math.sqrt(1.0 - p.zeta**2)
    return omega_n, omega_d, 2.0 * math.pi / omega_d


def compute_derived(cfg: EnvConfig, plant: PlantParams | None = None) -> DerivedParams:
    """Compute :class:`DerivedParams` for ``plant`` (default: the nominal ``cfg.plant``)."""
    p = cfg.plant if plant is None else plant
    m = cfg.motor
    kF = m.N * m.Kt / m.r
    kv = m.N * m.Ke / m.r
    omega_n, omega_d, T_d = _pendulum(p)
    omega_n_nom, _, T_d_nom = _pendulum(cfg.plant)
    D = cfg.task.x_target - cfg.task.x0
    T_base = base_move_time(D, cfg.task.base_profile)
    dm = cfg.task.duration_match
    if dm == "zv":
        T_req = T_base + T_d_nom / 2.0
    elif dm == "zvd":
        T_req = T_base + T_d_nom
    else:
        assert cfg.task.T_fixed is not None
        T_req = float(cfg.task.T_fixed)
    n_move = ceil_to_multiple(T_req, cfg.sim.dt_ctrl)
    return DerivedParams(
        kF=kF,
        kv=kv,
        m_eff=p.mc + m.J_m * m.N**2 / m.r**2,
        F_max=kF * m.i_max,
        c_emf=kF * kv / m.R,
        omega_n=omega_n,
        omega_d=omega_d,
        T_n=2.0 * math.pi / omega_n,
        T_d=T_d,
        K=math.exp(-p.zeta * math.pi / math.sqrt(1.0 - p.zeta**2)),
        omega_n_nominal=omega_n_nom,
        T_d_nominal=T_d_nom,
        D=D,
        T_base=T_base,
        T_move=n_move * cfg.sim.dt_ctrl,
        n_move=n_move,
        n_sub=int(round(cfg.sim.dt_ctrl / cfg.sim.dt_phys)),
    )
