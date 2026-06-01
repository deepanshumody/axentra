from __future__ import annotations

from axentra.types import BacktestResult, RiskCategory

KILL: dict[str, float] = {
    "min_precision": 0.80,
    "max_fpr": 0.20,
    "min_coverage": 0.60,
    "max_ece": 0.05,
}


def meets_kill_threshold(result: BacktestResult) -> bool:
    """Return True iff this (category, slice) result passes ALL kill criteria."""
    return (
        result.precision >= KILL["min_precision"]
        and result.fpr <= KILL["max_fpr"]
        and result.coverage >= KILL["min_coverage"]
        and result.ece <= KILL["max_ece"]
    )


# Private alias used by backtest.py (imported as _meets_threshold).
_meets_threshold = meets_kill_threshold


def apply_kill_threshold(
    results: list[BacktestResult],
) -> tuple[list[tuple[RiskCategory, str]], list[tuple[RiskCategory, str]]]:
    """Partition (category, slice) keys into passing vs disabled.

    Slice-wise narrowing: a category may pass for the oncology slice while
    being disabled for immunology (and vice versa). The decision for a key is
    independent of every other key.
    """
    passing: list[tuple[RiskCategory, str]] = []
    disabled: list[tuple[RiskCategory, str]] = []
    for result in results:
        key = (result.category, result.slice)
        if meets_kill_threshold(result):
            passing.append(key)
        else:
            disabled.append(key)
    return passing, disabled
