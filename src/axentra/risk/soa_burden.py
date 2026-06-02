from __future__ import annotations

from axentra.cto.schema import CanonicalTrialObject, ScheduleOfAssessments
from axentra.risk.rules.engine import (
    _cohort_amendment_rate,
    _placeholder_evidence,
    content_hash_for,
)
from axentra.types import ComparatorCohort, EvidenceBundle, FlagCandidate, RiskCategory

_DEFAULT_PROCEDURE_WEIGHT = 1.0


class SoaBurdenScorer:
    def __init__(self, weights: dict[str, float], threshold: float = 0.0) -> None:
        self.weights = weights
        self.threshold = threshold

    def score(self, soa: ScheduleOfAssessments) -> float:
        visits = soa.visits
        if not visits:
            return 0.0
        weighted_procedures = 0.0
        total_procedures = 0
        for visit in visits:
            for procedure in visit.procedures:
                weighted_procedures += self.weights.get(procedure, _DEFAULT_PROCEDURE_WEIGHT)
                total_procedures += 1
        if total_procedures == 0:
            return 0.0
        density = total_procedures / len(visits)
        return weighted_procedures * density

    def _cost_mapping(self, soa: ScheduleOfAssessments) -> dict[str, float]:
        """Aggregate per-procedure weight contributions across all visits."""
        mapping: dict[str, float] = {}
        for visit in soa.visits:
            for procedure in visit.procedures:
                weight = self.weights.get(procedure, _DEFAULT_PROCEDURE_WEIGHT)
                mapping[procedure] = mapping.get(procedure, 0.0) + weight
        return mapping

    def as_flag(self, cto: CanonicalTrialObject, cohort: ComparatorCohort) -> FlagCandidate | None:
        burden = self.score(cto.soa)
        if burden <= self.threshold:
            return None
        base_evidence = _placeholder_evidence(cohort)
        comparator_nct_versions = base_evidence.comparator_nct_versions
        cited_passages = base_evidence.cited_passages
        cost_mapping = self._cost_mapping(cto.soa)
        evidence = EvidenceBundle(
            comparator_nct_versions=comparator_nct_versions,
            cited_passages=cited_passages,
            cost_mapping=cost_mapping,
            content_hash=content_hash_for(comparator_nct_versions, cited_passages, cost_mapping),
        )
        return FlagCandidate(
            flag_id="soa_burden",
            category=RiskCategory.SOA_BURDEN,
            rule_or_model_id="soa_burden",
            comparators=cohort,
            effect_size=_cohort_amendment_rate(cohort),
            calibrated_probability=None,
            time_to_amendment_days=None,
            evidence=evidence,
        )
