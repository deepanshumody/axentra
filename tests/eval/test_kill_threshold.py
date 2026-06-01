from __future__ import annotations

from axentra.eval.kill_threshold import KILL, apply_kill_threshold, meets_kill_threshold
from axentra.types import BacktestResult, RiskCategory


def _result(
    category: RiskCategory,
    slice_name: str,
    *,
    precision: float,
    fpr: float,
    coverage: float,
    ece: float,
) -> BacktestResult:
    passed = (
        precision >= KILL["min_precision"]
        and fpr <= KILL["max_fpr"]
        and coverage >= KILL["min_coverage"]
        and ece <= KILL["max_ece"]
    )
    return BacktestResult(
        category=category,
        slice=slice_name,
        precision=precision,
        fpr=fpr,
        ece=ece,
        coverage=coverage,
        n=50,
        passed=passed,
    )


def test_kill_dict_thresholds() -> None:
    assert KILL == {
        "min_precision": 0.80,
        "max_fpr": 0.20,
        "min_coverage": 0.60,
        "max_ece": 0.05,
    }


def test_meets_kill_threshold_pass() -> None:
    r = _result(
        RiskCategory.ELIGIBILITY_RESTRICTIVENESS,
        "oncology",
        precision=0.85,
        fpr=0.10,
        coverage=0.70,
        ece=0.03,
    )
    assert meets_kill_threshold(r) is True


def test_meets_kill_threshold_fail() -> None:
    r = _result(
        RiskCategory.ELIGIBILITY_RESTRICTIVENESS,
        "immunology",
        precision=0.50,
        fpr=0.10,
        coverage=0.70,
        ece=0.03,
    )
    assert meets_kill_threshold(r) is False


def test_slice_wise_narrowing() -> None:
    passing_res = _result(
        RiskCategory.ELIGIBILITY_RESTRICTIVENESS,
        "oncology",
        precision=0.85,
        fpr=0.10,
        coverage=0.70,
        ece=0.03,
    )
    # Same category, other slice fails on precision -> disabled for that slice only.
    failing_res = _result(
        RiskCategory.ELIGIBILITY_RESTRICTIVENESS,
        "immunology",
        precision=0.50,
        fpr=0.10,
        coverage=0.70,
        ece=0.03,
    )
    passing, disabled = apply_kill_threshold([passing_res, failing_res])

    assert (RiskCategory.ELIGIBILITY_RESTRICTIVENESS, "oncology") in passing
    assert (RiskCategory.ELIGIBILITY_RESTRICTIVENESS, "immunology") in disabled
    assert (RiskCategory.ELIGIBILITY_RESTRICTIVENESS, "immunology") not in passing
    assert (RiskCategory.ELIGIBILITY_RESTRICTIVENESS, "oncology") not in disabled


def test_each_threshold_can_disable() -> None:
    base = {"precision": 0.90, "fpr": 0.05, "coverage": 0.80, "ece": 0.01}
    # Flip exactly one metric past its bound at a time.
    fails = [
        _result(RiskCategory.SOA_BURDEN, "oncology", **{**base, "precision": 0.79}),
        _result(RiskCategory.SOA_BURDEN, "oncology", **{**base, "fpr": 0.21}),
        _result(RiskCategory.SOA_BURDEN, "oncology", **{**base, "coverage": 0.59}),
        _result(RiskCategory.SOA_BURDEN, "oncology", **{**base, "ece": 0.06}),
    ]
    for r in fails:
        passing, disabled = apply_kill_threshold([r])
        assert passing == []
        assert disabled == [(RiskCategory.SOA_BURDEN, "oncology")]
