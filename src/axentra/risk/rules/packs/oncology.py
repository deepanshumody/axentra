from __future__ import annotations

from axentra.cto.feature_view import TrialFeatureView
from axentra.risk.rules.engine import Rule
from axentra.types import RiskCategory

_BIOMARKER_ENDPOINT_TERMS = (
    "biomarker",
    "pd-l1",
    "pd-1",
    "expression",
    "mutation",
    "her2",
    "egfr",
    "kras",
    "msi",
)


def _over_restrictive_eligibility(fv: TrialFeatureView) -> bool:
    # Oncology trials with a heavy exclusion burden tend to amend eligibility.
    return fv.n_exclusion_criteria() >= 10


def _aggressive_visit_window(fv: TrialFeatureView) -> bool:
    min_window = fv.min_visit_window_days()
    if min_window is None:
        return False
    return min_window <= 14


def _endpoint_biomarker_mismatch(fv: TrialFeatureView) -> bool:
    # A biomarker-framed primary endpoint with no captured biomarker is a mismatch.
    if fv.has_biomarker():
        return False
    for endpoint in fv.primary_endpoints():
        name = endpoint.name.lower()
        kind = endpoint.kind.lower()
        if any(term in name or term in kind for term in _BIOMARKER_ENDPOINT_TERMS):
            return True
    return False


def oncology_rules() -> list[Rule]:
    return [
        Rule(
            id="onc_over_restrictive_eligibility",
            category=RiskCategory.ELIGIBILITY_RESTRICTIVENESS,
            predicate=_over_restrictive_eligibility,
            evidence_basis=(
                "Oncology protocols with >=10 exclusion criteria show elevated "
                "rates of eligibility-loosening amendments in comparator cohorts."
            ),
        ),
        Rule(
            id="onc_aggressive_visit_window",
            category=RiskCategory.VISIT_WINDOW_AGGRESSIVENESS,
            predicate=_aggressive_visit_window,
            evidence_basis=(
                "Visit windows <=14 days are frequently widened in oncology "
                "amendments to accommodate site logistics."
            ),
        ),
        Rule(
            id="onc_endpoint_biomarker_mismatch",
            category=RiskCategory.ENDPOINT_BIOMARKER_MISMATCH,
            predicate=_endpoint_biomarker_mismatch,
            evidence_basis=(
                "Biomarker-defined primary endpoints without a captured "
                "biomarker correlate with endpoint-clarifying amendments."
            ),
        ),
    ]
