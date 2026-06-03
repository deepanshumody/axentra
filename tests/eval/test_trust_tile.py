from __future__ import annotations

import math
from datetime import date

import pytest

from axentra.eval.trust_tile import (
    FamilyRow,
    TrustSummary,
    build_trust_summary,
    wilson_lower_bound,
)
from axentra.types import BacktestResult, RiskCategory


def test_wilson_lower_bound_zero_n_is_zero() -> None:
    assert wilson_lower_bound(0, 0) == 0.0


def test_wilson_lower_bound_hand_computed() -> None:
    """Hand-computed Wilson 95% LB for successes=8, n=10, z=1.96.

    p = 0.8, z = 1.96, z2 = 3.8416
    denom  = 1 + z2/n = 1 + 0.38416 = 1.38416
    center = (p + z2/(2n)) / denom = (0.8 + 0.19208) / 1.38416 = 0.71674...
    margin = (z/denom) * sqrt(p(1-p)/n + z2/(4 n^2))
           = (1.96/1.38416) * sqrt(0.016 + 0.009604) = 1.41602 * 0.16001
           = 0.22658...
    lower  = center - margin = 0.71674 - 0.22658 = 0.49016...
    """
    lb = wilson_lower_bound(8, 10)
    assert lb == pytest.approx(0.4902, abs=1e-4)
    # Sanity: LB is strictly below the point estimate and within [0, 1].
    assert 0.0 <= lb < 0.8


def test_wilson_lower_bound_perfect_precision_below_one() -> None:
    """With successes==n the LB is < 1.0 (small-sample uncertainty)."""
    lb = wilson_lower_bound(5, 5)
    assert 0.0 < lb < 1.0
    # Closed-form check for n=5, p=1.0, z=1.96.
    z2 = 1.96**2
    denom = 1 + z2 / 5
    center = (1.0 + z2 / 10) / denom
    margin = (1.96 / denom) * math.sqrt((1.0 * 0.0) / 5 + z2 / (4 * 25))
    assert lb == pytest.approx(center - margin, abs=1e-9)


def _result(
    category: RiskCategory,
    slice_name: str,
    precision: float,
    n: int,
    passed: bool,
) -> BacktestResult:
    return BacktestResult(
        category=category,
        slice=slice_name,
        precision=precision,
        fpr=0.1,
        ece=0.02,
        coverage=0.7,
        n=n,
        passed=passed,
    )


def test_build_trust_summary_only_passing_cells_count() -> None:
    """Overall precision is support-weighted over passing cells only.

    Passing cell:  precision 0.90, n 20  (EGFR_ALK_NSCLC)
    Passing cell:  precision 0.80, n 30  (HER2)
    Failing cell:  precision 0.10, n 40  (PD_L1_IO) -> excluded from overall.

    overall = (0.90*20 + 0.80*30) / (20 + 30) = (18 + 24) / 50 = 0.84
    """
    cat = RiskCategory.ELIGIBILITY_RESTRICTIVENESS
    results = [
        _result(cat, "EGFR_ALK_NSCLC", 0.90, 20, passed=True),
        _result(cat, "HER2", 0.80, 30, passed=True),
        _result(cat, "PD_L1_IO", 0.10, 40, passed=False),
    ]
    passing = [(cat, "EGFR_ALK_NSCLC"), (cat, "HER2")]

    summary = build_trust_summary(
        results,
        passing,
        as_of=date(2026, 6, 1),
        label_kappa=0.82,
    )

    assert isinstance(summary, TrustSummary)
    assert summary.overall_precision == pytest.approx(0.84)
    # Only the two passing cells are shown; all three were evaluated.
    assert summary.k_shown == 2
    assert summary.m_total == 3
    assert summary.as_of == date(2026, 6, 1)
    assert summary.label_kappa == pytest.approx(0.82)

    shown_slices = {row.slice for row in summary.rows}
    assert shown_slices == {"EGFR_ALK_NSCLC", "HER2"}
    assert all(isinstance(row, FamilyRow) for row in summary.rows)
    # The failing cell is recorded as abstained.
    assert summary.abstained == [(cat, "PD_L1_IO")]
    # Each shown row carries a Wilson LB <= its point precision.
    for row in summary.rows:
        assert row.wilson_lb <= row.precision
        assert row.passed is True


def test_build_trust_summary_no_passing_cells_zero_overall() -> None:
    cat = RiskCategory.SOA_BURDEN
    results = [_result(cat, "HER2", 0.10, 40, passed=False)]
    summary = build_trust_summary(results, passing=[], as_of=date(2026, 6, 1))
    assert summary.overall_precision == 0.0
    assert summary.k_shown == 0
    assert summary.m_total == 1
    assert summary.rows == []
    assert summary.abstained == [(cat, "HER2")]
    assert summary.label_kappa is None


def test_build_trust_summary_wilson_lb_uses_successes_from_precision_and_n() -> None:
    """A passing row with precision 0.8 and n 10 -> successes 8 -> LB ~0.4902."""
    cat = RiskCategory.ENDPOINT_BIOMARKER_MISMATCH
    results = [_result(cat, "HER2", 0.80, 10, passed=True)]
    summary = build_trust_summary(results, [(cat, "HER2")], as_of=date(2026, 6, 1))
    assert len(summary.rows) == 1
    assert summary.rows[0].wilson_lb == pytest.approx(0.4902, abs=1e-4)
    assert summary.rows[0].n == 10
