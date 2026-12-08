"""Domain randomization (protocol P-11): per-episode plant parameters, noise and delay."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from crane_rl.config import (
    RANDOMIZABLE_PLANT_FIELDS,
    EnvConfig,
    NoiseStd,
    PlantParams,
    RandomizationParams,
    RangeSpec,
)

_MAX_REJECTIONS = 10_000


@dataclass(frozen=True)
class EpisodeParams:
    """Parameters of one episode: plant (possibly randomized), sensor noise std (SI), delay."""

    plant: PlantParams
    sensor_noise_std: NoiseStd
    delay_steps: int

    def to_dict(self) -> dict[str, Any]:
        """Flat dict: plant fields plus ``noise_<name>`` and ``delay_steps``."""
        out: dict[str, Any] = dict(asdict(self.plant))
        out.update({f"noise_{k}": v for k, v in asdict(self.sensor_noise_std).items()})
        out["delay_steps"] = self.delay_steps
        return out


def _in_bands(value: float, bands: tuple[tuple[float, float], ...]) -> bool:
    return any(lo <= value <= hi for lo, hi in bands)


def _draw(spec: RangeSpec, rng: np.random.Generator) -> float:
    if spec.dist == "fixed" or spec.low == spec.high:
        return float(spec.low)
    if spec.dist == "uniform":
        return float(rng.uniform(spec.low, spec.high))
    if spec.dist == "loguniform":
        return float(math.exp(rng.uniform(math.log(spec.low), math.log(spec.high))))
    raise ValueError(f"unknown distribution {spec.dist!r}")


class ParamSampler:
    """Samples :class:`EpisodeParams` from the randomization config.

    When randomization is disabled, :meth:`sample` returns the nominal values (plant from the
    config, noise zero, ``action.delay_steps``) and consumes no randomness. Held-out bands are
    excluded by rejection sampling (training distribution); evaluation sets values inside them
    explicitly via ``reset(options={"params": ...})``.
    """

    def __init__(self, rcfg: RandomizationParams, nominal: PlantParams,
                 nominal_delay_steps: int = 0) -> None:
        self.rcfg = rcfg
        self.nominal = nominal
        self.nominal_delay_steps = int(nominal_delay_steps)

    def nominal_params(self) -> EpisodeParams:
        """Nominal episode parameters (no randomness)."""
        return EpisodeParams(self.nominal, NoiseStd(), self.nominal_delay_steps)

    def sample(self, rng: np.random.Generator) -> EpisodeParams:
        """Draw one set of episode parameters using ``rng``."""
        r = self.rcfg
        if not r.enabled:
            return self.nominal_params()
        values: dict[str, float] = {}
        for name in RANDOMIZABLE_PLANT_FIELDS:
            spec: RangeSpec | None = getattr(r, name)
            if spec is None:
                continue
            bands = r.held_out.get(name, ())
            for _ in range(_MAX_REJECTIONS):
                v = _draw(spec, rng)
                if not _in_bands(v, bands):
                    break
            else:
                raise RuntimeError(f"held-out bands for {name} cover the whole sampling range")
            values[name] = v
        lo, hi = r.delay_steps.low, r.delay_steps.high
        # a degenerate range keeps the configured action.delay_steps if that is larger
        delay = int(rng.integers(lo, hi + 1)) if hi > lo else max(int(lo),
                                                                   self.nominal_delay_steps)
        return EpisodeParams(replace(self.nominal, **values), r.sensor_noise_std, delay)

    def with_overrides(self, base: EpisodeParams, overrides: dict[str, Any]) -> EpisodeParams:
        """Apply explicit values (plant fields, ``delay_steps``) on top of ``base``."""
        plant_kw = {k: float(v) for k, v in overrides.items() if hasattr(base.plant, k)}
        unknown = set(overrides) - set(plant_kw) - {"delay_steps"}
        if unknown:
            raise ValueError(f"unknown episode parameter overrides: {sorted(unknown)}")
        delay = int(overrides.get("delay_steps", base.delay_steps))
        return EpisodeParams(replace(base.plant, **plant_kw), base.sensor_noise_std, delay)


def evaluation_grid(cfg: EnvConfig, omega_low: float = 0.6, omega_high: float = 1.4,
                    n: int = 17, mp_values: list[float] | None = None) -> list[dict[str, float]]:
    """Parameter dicts for sensitivity sweeps.

    Returns ``{"l": g / (r omega_nominal)^2, "omega_ratio": r}`` for ``n`` ratios ``r`` evenly
    spaced in ``[omega_low, omega_high]``, followed by ``{"mp": value}`` entries (default: the
    randomization range ends and the nominal mass) at the nominal cable length.
    """
    p = cfg.plant
    omega_nom = math.sqrt(p.g / p.l)
    grid: list[dict[str, float]] = []
    for ratio in np.linspace(omega_low, omega_high, n):
        grid.append({"l": p.g / (ratio * omega_nom) ** 2, "omega_ratio": float(ratio)})
    if mp_values is None:
        spec = cfg.randomization.mp
        mp_values = [spec.low, p.mp, spec.high] if spec is not None else []
    for mp in mp_values:
        grid.append({"mp": float(mp)})
    return grid
