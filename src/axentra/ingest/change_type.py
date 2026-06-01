"""Change-type classifier: map an AmendmentEvent to (ChangeCategory, substantial).

Priority-ordered heuristics over ``changed_fields``: the highest-priority field
present determines the category. An empty diff is ADMINISTRATIVE and not
substantial; any design-relevant field present makes the amendment substantial.
Validated against ``data/fixtures/adjudicated_diffs.csv`` at >= 0.85 agreement.

Note: ``data/fixtures/adjudicated_diffs.csv`` is a synthetic validation set
exercising the classifier's field→category priority resolution; a
clinician-adjudicated set of real ClinicalTrials.gov amendment pairs (~300–500
manually-adjudicated diffs) is future data-curation work per the product design.

Biomarker note: ``"biomarkers"`` (biomarker-stratified eligibility) is treated as
ELIGIBILITY / substantial, as biomarker requirement changes are substantial in
oncology.
"""

from __future__ import annotations

from axentra.types import AmendmentEvent, ChangeCategory

# Ordered most-substantial -> least; first match wins.
# "biomarkers" maps to ELIGIBILITY (biomarker-stratified eligibility criteria).
_PRIORITY: list[tuple[str, ChangeCategory]] = [
    ("endpoint", ChangeCategory.ENDPOINT),
    ("eligibility", ChangeCategory.ELIGIBILITY),
    ("biomarkers", ChangeCategory.ELIGIBILITY),
    ("arms", ChangeCategory.ARMS),
    ("design", ChangeCategory.STATS),
    ("phase", ChangeCategory.STATS),
    ("soa", ChangeCategory.SOA),
    ("indication", ChangeCategory.OTHER),
]

# Fields whose presence makes an amendment a substantial design change.
_SUBSTANTIAL_FIELDS: frozenset[str] = frozenset(
    {"endpoint", "eligibility", "biomarkers", "arms", "design", "phase", "soa", "indication"}
)


def classify_change(event: AmendmentEvent) -> tuple[ChangeCategory, bool]:
    """Classify an amendment into its category and whether it is substantial."""
    changed = set(event.changed_fields)

    if not changed:
        return ChangeCategory.ADMINISTRATIVE, False

    is_substantial = bool(changed & _SUBSTANTIAL_FIELDS)

    for field, category in _PRIORITY:
        if field in changed:
            return category, is_substantial

    return ChangeCategory.OTHER, is_substantial
