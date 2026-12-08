"""Pre-registered verdict of an RL variant vs the ZV baseline (PPO spec Section 5.2).

Thresholds come from ``configs/eval/ppo_eval.yaml`` (``verdict:``). Do not change them after
seeing results without a documented reason.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class VerdictThresholds:
    """residual [deg], energy ratio E/E_ZV, zvness, pulse-split error [s], seed fraction."""

    residual_comparable_deg: float = 0.5
    residual_zv_level_deg: float = 0.2
    energy_ratio_max: float = 1.2
    zvness_shaping_min: float = 0.9
    pulse_split_tol_s: float = 0.3
    min_seed_fraction: float = 0.8

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> VerdictThresholds:
        """From the ``verdict:`` block (unknown keys raise)."""
        return cls(**{k: float(v) for k, v in (d or {}).items()})


def _ok(v: Any, pred) -> bool:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f) and pred(f)


def seed_checks(row: pd.Series, th: VerdictThresholds) -> dict[str, bool]:
    """Per-seed criteria from a row with success, residual_max_deg, E_ratio_zv, zvness,
    pulse_split_err_s (seed means over eval episodes; success as a fraction)."""
    return {
        "success": _ok(row.get("success"), lambda f: f >= 1.0),
        "residual_comparable": _ok(row.get("residual_max_deg"),
                                   lambda f: f <= th.residual_comparable_deg),
        "residual_zv_level": _ok(row.get("residual_max_deg"),
                                 lambda f: f <= th.residual_zv_level_deg),
        "energy": _ok(row.get("E_ratio_zv"), lambda f: f <= th.energy_ratio_max),
        "zvness": _ok(row.get("zvness"), lambda f: f >= th.zvness_shaping_min),
        "pulse_split": _ok(row.get("pulse_split_err_s"),
                           lambda f: abs(f) <= th.pulse_split_tol_s),
    }


def _dominant_failure(c: dict[str, bool]) -> str:
    for k in ("success", "residual_comparable", "energy"):
        if not c[k]:
            return k
    return "none"


def compute_verdict(df: pd.DataFrame, th: VerdictThresholds) -> dict[str, Any]:
    """Verdict for one variant; ``df`` has one row per training seed.

    Returns ``{"verdict": str, "shaping_evidence": bool, "n_seeds", "n_comparable",
    "n_zv_level", "n_shaping", "per_seed": [{"train_seed", "comparable", "zv_level",
    "shaping", "dominant_failure"}]}``. Crashed seeds (NaN metrics) count as failing.
    """
    per = []
    for _, row in df.iterrows():
        c = seed_checks(row, th)
        comparable = c["success"] and c["residual_comparable"] and c["energy"]
        per.append({
            "train_seed": row.get("train_seed"),
            "comparable": comparable,
            "zv_level": comparable and c["residual_zv_level"],
            "shaping": c["zvness"] and c["pulse_split"],
            "dominant_failure": _dominant_failure(c),
        })
    n = len(per)
    need = math.ceil(th.min_seed_fraction * n - 1e-9) if n else 1
    n_comp = sum(p["comparable"] for p in per)
    n_zv = sum(p["zv_level"] for p in per)
    n_sh = sum(p["shaping"] for p in per)
    if n and n_zv >= need:
        verdict = "ZV-level"
    elif n and n_comp >= need:
        verdict = "ZV-comparable"
    else:
        verdict = "Not comparable"
    return {"verdict": verdict, "shaping_evidence": bool(n and n_sh >= need), "n_seeds": n,
            "n_comparable": n_comp, "n_zv_level": n_zv, "n_shaping": n_sh, "need": need,
            "per_seed": per}


def _seed(v: Any) -> str:
    try:
        return str(int(float(v)))
    except (TypeError, ValueError):
        return str(v)


def verdict_text(name: str, v: dict[str, Any]) -> str:
    """One Markdown paragraph with the verdict and the per-seed dominant failures."""
    s = (f"**{name}: {v['verdict']}** ({v['n_comparable']}/{v['n_seeds']} seeds comparable, "
         f"{v['n_zv_level']}/{v['n_seeds']} ZV-level, need {v['need']}); shaping evidence: "
         f"{'yes' if v['shaping_evidence'] else 'no'} ({v['n_shaping']}/{v['n_seeds']}).")
    fails = [f"s{_seed(p['train_seed'])}: {p['dominant_failure']}" for p in v["per_seed"]
             if not p["comparable"]]
    if fails:
        s += " Failing criterion per seed: " + ", ".join(fails) + "."
    return s
