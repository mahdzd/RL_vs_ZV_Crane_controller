"""Aggregation, bootstrap CIs and verdict branches on synthetic metrics."""

import math

import numpy as np
import pandas as pd
import pytest

from crane_rl.evaluation.aggregate import (
    bootstrap_ci,
    bootstrap_diff_ci,
    failure_flags,
    group_summary,
    seed_table,
)
from crane_rl.evaluation.verdict import VerdictThresholds, compute_verdict

TH = VerdictThresholds()


def _rows(run_name, seeds, residual, energy, success=True, algo="ppo", status="done"):
    rows = []
    for s, r, e in zip(seeds, residual, energy, strict=True):
        for k in range(2):  # two eval episodes per seed
            rows.append(dict(run_name=run_name, algo=algo, variant="full", reward_hash="h",
                             run_id=f"{run_name}_s{s}", train_seed=s, which="final",
                             status=status, setting="nominal", seed=10000 + k,
                             controller=algo, success=success, residual_max_deg=r,
                             residual_rms_deg=r / 2, E_noregen_J=59 * e, E_ratio_zv=e,
                             E_fullregen_J=40.0, peak_current_A=5.0, sat_frac_i=0.0,
                             settling_time_s=8.0, zvness=0.95, pulse_split_s=2.4,
                             pulse_split_err_s=-0.05, pos_err_m=0.001, v_brake_mps=0.01,
                             env_steps=2e6, wall_clock_h=0.3))
    return rows


@pytest.fixture
def df():
    rows = _rows("A", [0, 1, 2], [0.1, 0.2, 0.3], [1.0, 1.1, 1.2])
    rows += _rows("B", [0, 1], [1.0, 3.0], [2.0, 2.0], success=False, algo="sac")
    return pd.DataFrame(rows)


def test_seed_table_and_summary(df):
    seeds = seed_table(df)
    assert len(seeds) == 5
    s = group_summary(seeds).set_index("run_name")
    assert s.loc["A", "residual_max_deg_mean"] == pytest.approx(0.2)
    assert s.loc["A", "residual_max_deg_std"] == pytest.approx(0.1)
    assert s.loc["A", "residual_max_deg_median"] == pytest.approx(0.2)
    assert s.loc["A", "n_success_seeds"] == 3 and s.loc["B", "n_success_seeds"] == 0
    assert s.loc["B", "E_ratio_zv_mean"] == pytest.approx(2.0)
    lo, hi = s.loc["A", "residual_max_deg_ci_lo"], s.loc["A", "residual_max_deg_ci_hi"]
    assert 0.1 <= lo <= 0.2 <= hi <= 0.3


def test_crashed_seed_is_listed(df):
    extra = pd.DataFrame([dict(run_name="A", algo="ppo", variant="full", reward_hash="h",
                               run_id="A_s3", train_seed=3, which="final", status="crashed",
                               setting="nominal", seed=-1, controller="ppo", success=False)])
    seeds = seed_table(pd.concat([df, extra], ignore_index=True))
    assert (seeds["status"] == "crashed").sum() == 1
    s = group_summary(seeds).set_index("run_name")
    assert s.loc["A", "n_seeds"] == 4 and s.loc["A", "n_crashed"] == 1
    flags = failure_flags(seeds, seeds.iloc[0:0], {})
    assert "crashed" in set(flags["flag"])


def test_bootstrap_ci_properties():
    lo, hi = bootstrap_ci(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert lo < 3.0 < hi and 1.0 <= lo and hi <= 5.0
    assert bootstrap_ci(np.array([1.0, 2.0, 3.0])) == bootstrap_ci(np.array([1.0, 2.0, 3.0]))
    assert all(math.isnan(v) for v in bootstrap_ci(np.array([1.0])))
    d, lo, hi = bootstrap_diff_ci(np.array([2.0, 2.1, 1.9]), np.array([1.0, 1.1, 0.9]))
    assert d == pytest.approx(1.0) and lo > 0


def _vdf(residual, energy, success=None, zvness=None, split=None):
    n = len(residual)
    return pd.DataFrame({"train_seed": range(n), "residual_max_deg": residual,
                         "E_ratio_zv": energy, "success": success or [1.0] * n,
                         "zvness": zvness or [0.5] * n, "pulse_split_err_s": split or [1.0] * n})


def test_verdict_zv_level():
    v = compute_verdict(_vdf([0.1, 0.1, 0.15, 0.1, 0.4], [1.0] * 5), TH)
    assert v["verdict"] == "ZV-level" and v["n_zv_level"] == 4 and v["need"] == 4


def test_verdict_comparable():
    v = compute_verdict(_vdf([0.3, 0.4, 0.45, 0.1, 0.4], [1.1] * 5), TH)
    assert v["verdict"] == "ZV-comparable"


def test_verdict_not_comparable_energy():
    v = compute_verdict(_vdf([0.1] * 5, [1.5] * 5), TH)
    assert v["verdict"] == "Not comparable"
    assert {p["dominant_failure"] for p in v["per_seed"]} == {"energy"}


def test_verdict_not_comparable_success_and_nan():
    v = compute_verdict(_vdf([0.1, float("nan"), 0.1], [1.0] * 3, success=[0.0, 1.0, 1.0]),
                        TH)
    assert v["verdict"] == "Not comparable"
    assert [p["dominant_failure"] for p in v["per_seed"]] == ["success", "residual_comparable",
                                                              "none"]


def test_shaping_evidence():
    v = compute_verdict(_vdf([0.1] * 5, [1.0] * 5, zvness=[0.95] * 5, split=[0.1] * 5), TH)
    assert v["shaping_evidence"]
    v = compute_verdict(_vdf([0.1] * 5, [1.0] * 5, zvness=[0.95] * 5, split=[0.5] * 5), TH)
    assert not v["shaping_evidence"]


def test_flags(df):
    rows = _rows("C", [0], [0.9], [1.0])  # arrives swinging
    rows += _rows("D", [0], [0.1], [1.0])
    d = pd.DataFrame(rows)
    d.loc[d["run_name"] == "D", "pos_err_m"] = 1.0  # creep / no-go
    d.loc[d["run_name"] == "D", "sat_frac_i"] = 0.5  # bang-bang
    seeds = seed_table(d)
    best = seeds.copy()
    best.loc[best["run_name"] == "C", "residual_max_deg"] = 0.3  # final 0.9 > 2 x 0.3
    flags = failure_flags(seeds, best, {})
    got = set(zip(flags["run_name"], flags["flag"], strict=True))
    assert got == {("C", "arrives_swinging"), ("C", "seed_collapse"), ("D", "creep_no_go"),
                   ("D", "bang_bang")}
