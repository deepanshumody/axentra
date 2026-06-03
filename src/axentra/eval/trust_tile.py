from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from axentra.types import BacktestResult, RiskCategory


def wilson_lower_bound(successes: int, n: int, z: float = 1.96) -> float:
    """Wilson score interval lower bound for a binomial proportion.

    Hand-rolled (no scipy). Returns 0.0 when ``n == 0``. For successes==n the
    bound is strictly below 1.0, correctly penalizing small samples.

    With p = successes / n and z2 = z * z::

        denom  = 1 + z2 / n
        center = (p + z2 / (2n)) / denom
        margin = (z / denom) * sqrt( p(1 - p)/n + z2 / (4 n^2) )
        lower  = center - margin

    The result is clamped to [0.0, 1.0].
    """
    if n == 0:
        return 0.0
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    margin = (z / denom) * math.sqrt((p * (1.0 - p)) / n + z2 / (4 * n * n))
    lower = center - margin
    if lower < 0.0:
        return 0.0
    if lower > 1.0:
        return 1.0
    return lower


@dataclass(frozen=True)
class FamilyRow:
    """One passing (category, slice) cell surfaced in the trust tile."""

    category: RiskCategory
    slice: str
    precision: float
    wilson_lb: float
    n: int
    passed: bool


@dataclass(frozen=True)
class TrustSummary:
    """Honest, support-weighted rollup over the passing cells of a backtest."""

    rows: list[FamilyRow]
    overall_precision: float
    k_shown: int
    m_total: int
    as_of: date
    label_kappa: float | None
    abstained: list[tuple[RiskCategory, str]]


def build_trust_summary(
    results: list[BacktestResult],
    passing: list[tuple[RiskCategory, str]],
    as_of: date,
    label_kappa: float | None = None,
) -> TrustSummary:
    """Build a TrustSummary from backtest results and the passing-cell keys.

    Only the (category, slice) cells in ``passing`` contribute to ``rows`` and to
    the support-weighted ``overall_precision``; every other evaluated cell is
    recorded in ``abstained``. ``k_shown`` is the count of passing rows and
    ``m_total`` is the count of all evaluated cells. Per-row successes are
    reconstructed as round(precision * n) so the Wilson LB reflects the cell's
    observed support.
    """
    passing_set: set[tuple[RiskCategory, str]] = set(passing)
    rows: list[FamilyRow] = []
    abstained: list[tuple[RiskCategory, str]] = []
    weighted_sum = 0.0
    weight_total = 0

    for result in results:
        key = (result.category, result.slice)
        if key in passing_set:
            successes = round(result.precision * result.n)
            rows.append(
                FamilyRow(
                    category=result.category,
                    slice=result.slice,
                    precision=result.precision,
                    wilson_lb=wilson_lower_bound(successes, result.n),
                    n=result.n,
                    passed=True,
                )
            )
            weighted_sum += result.precision * result.n
            weight_total += result.n
        else:
            abstained.append(key)

    overall_precision = weighted_sum / weight_total if weight_total > 0 else 0.0

    return TrustSummary(
        rows=rows,
        overall_precision=overall_precision,
        k_shown=len(rows),
        m_total=len(results),
        as_of=as_of,
        label_kappa=label_kappa,
        abstained=abstained,
    )
