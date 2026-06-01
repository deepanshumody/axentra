from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass

from axentra.cto.feature_view import TrialFeatureView
from axentra.cto.schema import CanonicalTrialObject
from axentra.types import (
    ComparatorCohort,
    EvidenceBundle,
    FlagCandidate,
    RiskCategory,
)


@dataclass
class Rule:
    id: str
    category: RiskCategory
    predicate: Callable[[TrialFeatureView], bool]
    evidence_basis: str


def _cohort_amendment_rate(cohort: ComparatorCohort) -> float:
    if cohort.support == 0 or not cohort.members:
        return 0.0
    n_amended = sum(1 for m in cohort.members if m.amended)
    return n_amended / len(cohort.members)


def _placeholder_evidence(cohort: ComparatorCohort) -> EvidenceBundle:
    """Build an EvidenceBundle with empty cited_passages for the ledger to fill.

    The content_hash is a real sha256 over the comparator identity so the
    bundle is stable and verifiable before passages are bound. There is
    EXACTLY ONE definition of this helper in the codebase; Task 15
    imports and reuses it for the stats flag.
    """
    comparator_nct_versions: list[tuple[str, str]] = [(m.nct_id, m.version) for m in cohort.members]
    payload = {
        "query_fingerprint": cohort.query_fingerprint,
        "comparator_nct_versions": comparator_nct_versions,
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    content_hash = hashlib.sha256(encoded).hexdigest()
    return EvidenceBundle(
        comparator_nct_versions=comparator_nct_versions,
        cited_passages=[],
        cost_mapping={},
        content_hash=content_hash,
    )


class RuleEngine:
    def __init__(self, rules: list[Rule]) -> None:
        self.rules = rules

    def evaluate(
        self,
        cto: CanonicalTrialObject,
        cohort_provider: Callable[[RiskCategory], ComparatorCohort],
    ) -> list[FlagCandidate]:
        view = TrialFeatureView(cto)
        flags: list[FlagCandidate] = []
        for rule in self.rules:
            if not rule.predicate(view):
                continue
            cohort = cohort_provider(rule.category)
            effect_size = _cohort_amendment_rate(cohort)
            flags.append(
                FlagCandidate(
                    flag_id=rule.id,
                    category=rule.category,
                    rule_or_model_id=rule.id,
                    comparators=cohort,
                    effect_size=effect_size,
                    calibrated_probability=None,
                    time_to_amendment_days=None,
                    evidence=_placeholder_evidence(cohort),
                )
            )
        return flags
