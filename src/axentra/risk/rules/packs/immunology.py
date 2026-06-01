from __future__ import annotations

from axentra.cto.feature_view import TrialFeatureView
from axentra.risk.rules.engine import Rule
from axentra.types import RiskCategory


def _over_restrictive_eligibility(fv: TrialFeatureView) -> bool:
    # Immunology trials are more sensitive: an exclusion burden >=8 flags.
    return fv.n_exclusion_criteria() >= 8


def _aggressive_visit_window(fv: TrialFeatureView) -> bool:
    min_window = fv.min_visit_window_days()
    if min_window is None:
        return False
    return min_window <= 14


def immunology_rules() -> list[Rule]:
    return [
        Rule(
            id="imm_over_restrictive_eligibility",
            category=RiskCategory.ELIGIBILITY_RESTRICTIVENESS,
            predicate=_over_restrictive_eligibility,
            evidence_basis=(
                "Immunology protocols with >=8 exclusion criteria show "
                "elevated eligibility-amendment rates in comparator cohorts."
            ),
        ),
        Rule(
            id="imm_aggressive_visit_window",
            category=RiskCategory.VISIT_WINDOW_AGGRESSIVENESS,
            predicate=_aggressive_visit_window,
            evidence_basis=(
                "Tight visit windows (<=14 days) in immunology trials are "
                "commonly relaxed via amendment for adherence."
            ),
        ),
    ]
