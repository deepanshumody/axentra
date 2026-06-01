from __future__ import annotations

from axentra.cto.schema import CanonicalTrialObject, Endpoint


class TrialFeatureView:
    """Stable accessor layer wrapping a CTO.

    Rule predicates and risk/stats/features.build_features MUST go through this
    view rather than reading a raw CTO, so accessor semantics stay in one place.
    """

    def __init__(self, cto: CanonicalTrialObject) -> None:
        self._cto = cto

    @property
    def cto(self) -> CanonicalTrialObject:
        return self._cto

    def n_inclusion_criteria(self) -> int:
        return sum(1 for c in self._cto.eligibility if c.is_inclusion)

    def n_exclusion_criteria(self) -> int:
        return sum(1 for c in self._cto.eligibility if not c.is_inclusion)

    def min_visit_window_days(self) -> int | None:
        visits = self._cto.soa.visits
        if not visits:
            return None
        return min(v.window_days for v in visits)

    def max_visit_density(self) -> int:
        visits = self._cto.soa.visits
        if not visits:
            return 0
        return max(len(v.procedures) for v in visits)

    def has_biomarker(self) -> bool:
        return len(self._cto.biomarkers) > 0

    def primary_endpoints(self) -> list[Endpoint]:
        return [e for e in self._cto.endpoints if e.is_primary]

    def n_primary_endpoints(self) -> int:
        return len(self.primary_endpoints())

    def planned_enrollment(self) -> int | None:
        return self._cto.design.planned_enrollment

    def therapeutic_area(self) -> str:
        return self._cto.therapeutic_area
