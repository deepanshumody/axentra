from __future__ import annotations

from datetime import date

from axentra.cto.feature_view import TrialFeatureView
from axentra.cto.schema import CanonicalTrialObject
from axentra.types import ComparatorCohort, ComparatorTrial


def _amended_as_of(member: ComparatorTrial, as_of: date) -> bool:
    """True iff the member has at least one amendment submitted on/before as_of.

    Amendments dated AFTER as_of are leakage and must be ignored (the trial
    is treated as not-yet-amended at as_of).

    If amendment_events is empty, fall back to member.amended as a best-effort
    signal (no date information available).
    """
    if not member.amendment_events:
        return member.amended
    return any(event.submitted_date <= as_of for event in member.amendment_events)


def build_features(
    cto: CanonicalTrialObject, cohort: ComparatorCohort, as_of: date
) -> dict[str, float]:
    """Build a flat feature dict from the CTO and comparator cohort.

    No future leakage: cohort_support counts ALL cohort members (every member
    is a valid comparator as-of design time). A member whose only amendment is
    dated strictly after as_of is RETAINED in support but counted as NOT amended
    for the purpose of cohort_amendment_rate.
    """
    fv = TrialFeatureView(cto)

    min_window = fv.min_visit_window_days()
    enrollment = fv.planned_enrollment()

    support = len(cohort.members)
    n_amended = sum(1 for m in cohort.members if _amended_as_of(m, as_of))
    amendment_rate = (n_amended / support) if support > 0 else 0.0

    return {
        "n_inclusion_criteria": float(fv.n_inclusion_criteria()),
        "n_exclusion_criteria": float(fv.n_exclusion_criteria()),
        "min_visit_window_days": float(min_window if min_window is not None else 0),
        "max_visit_density": float(fv.max_visit_density()),
        "has_biomarker": 1.0 if fv.has_biomarker() else 0.0,
        "n_primary_endpoints": float(fv.n_primary_endpoints()),
        "planned_enrollment": float(enrollment if enrollment is not None else 0),
        "cohort_support": float(support),
        "cohort_amendment_rate": amendment_rate,
    }
