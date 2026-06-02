"""RiskEngine: orchestrates retrieval, rules, SoA burden, and the stats flag.

For each :class:`RiskCategory` we retrieve a comparator cohort once. On
``InsufficientSupport`` we emit an :class:`Abstention` for that category (carrying
the exception's own ``support``) and skip its flags. Rule flags, the SoA-burden
flag, and the ``VISIT_WINDOW_AGGRESSIVENESS`` stats flag are produced; the stats
flag additionally runs through the calibrated abstention gate. Every shipped
``FlagCandidate`` is bound to NON-EMPTY ``cited_passages`` (seam #6) — either via
the :class:`EvidenceLedger` when one is supplied, or by rebuilding the flag's
``EvidenceBundle`` from its OWN cohort. Finally we dedupe by category (best per
category) and rank by ``(calibrated_probability, effect_size)`` descending.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from typing import TYPE_CHECKING

from axentra.comparator.retrieve import ComparatorRetriever, InsufficientSupport
from axentra.cto.schema import CanonicalTrialObject
from axentra.risk.rules.engine import (
    RuleEngine,
    _cohort_amendment_rate,
    _placeholder_evidence,
    content_hash_for,
)
from axentra.risk.soa_burden import SoaBurdenScorer
from axentra.risk.stats.calibrate import CalibratedAbstentionGate
from axentra.risk.stats.features import build_features
from axentra.risk.stats.model import StatModel
from axentra.types import (
    Abstention,
    CitedPassage,
    ComparatorCohort,
    EvidenceBundle,
    FlagCandidate,
    RiskCategory,
)

if TYPE_CHECKING:
    from axentra.evidence.ledger import EvidenceLedger

# Every category we attempt to retrieve a cohort for.
_ALL_CATEGORIES: tuple[RiskCategory, ...] = (
    RiskCategory.ELIGIBILITY_RESTRICTIVENESS,
    RiskCategory.VISIT_WINDOW_AGGRESSIVENESS,
    RiskCategory.ENDPOINT_BIOMARKER_MISMATCH,
    RiskCategory.SOA_BURDEN,
    RiskCategory.UNDERPOWERED_ASSUMPTION,
)

# Cap on how many comparator members become cited passages per flag.
_MAX_CITED = 5


def _cited_from_cohort(cohort: ComparatorCohort) -> list[CitedPassage]:
    """One CitedPassage per (up to ~5) comparator members of THIS cohort.

    Seam #6: a flag must never ship a black-box summary, so each flag resolves at
    least one passage from its own comparator cohort.
    """
    passages: list[CitedPassage] = []
    for member in cohort.members[:_MAX_CITED]:
        passages.append(
            CitedPassage(
                source_system="ctgov",
                source_doc_id=member.nct_id,
                passage_locator=f"{member.nct_id}:{member.version}",
                text=f"Comparable trial {member.nct_id} (version {member.version})",
            )
        )
    return passages


class RiskEngine:
    """Central orchestrator: cohorts -> rules/soa/stats flags -> gate -> rank."""

    def __init__(
        self,
        rule_engine: RuleEngine,
        soa_scorer: SoaBurdenScorer,
        stat_model: StatModel,
        gate: CalibratedAbstentionGate,
        retriever: ComparatorRetriever,
        ledger: EvidenceLedger | None = None,
    ) -> None:
        self.rule_engine = rule_engine
        self.soa_scorer = soa_scorer
        self.stat_model = stat_model
        self.gate = gate
        self.retriever = retriever
        self.ledger = ledger

    def assess(
        self,
        cto: CanonicalTrialObject,
        as_of: date | None = None,
    ) -> list[FlagCandidate | Abstention]:
        # Effective as-of: caller-supplied > cto.design_date > today.
        # Task 17's temporal backtest passes a historical cutoff for reproducibility;
        # existing callers that pass nothing are unaffected.
        effective_as_of = as_of or cto.design_date or date.today()

        cohorts: dict[RiskCategory, ComparatorCohort] = {}
        abstentions: list[Abstention] = []

        # 1) Retrieve a cohort per category once. InsufficientSupport -> Abstention
        #    carrying the exception's OWN support; that category's flags are skipped.
        for category in _ALL_CATEGORIES:
            try:
                cohorts[category] = self.retriever.find(cto, category)
            except InsufficientSupport as exc:
                abstentions.append(
                    Abstention(
                        category=category,
                        reason=str(exc),
                        support=exc.support,
                    )
                )

        # cohort_provider only ever sees categories that have a cached cohort: the
        # RuleEngine consults it per-rule and we filter rules by available cohorts.
        cohort_provider: Callable[[RiskCategory], ComparatorCohort] = cohorts.__getitem__

        candidates: list[FlagCandidate] = []

        # 2) Rule flags (only for rules whose category retrieved a cohort).
        active_rule_engine = RuleEngine(
            rules=[r for r in self.rule_engine.rules if r.category in cohorts]
        )
        candidates.extend(active_rule_engine.evaluate(cto, cohort_provider))

        # 3) SoA-burden flag (uses the SOA_BURDEN cohort if present).
        soa_cohort = cohorts.get(RiskCategory.SOA_BURDEN)
        if soa_cohort is not None:
            soa_flag = self.soa_scorer.as_flag(cto, soa_cohort)
            if soa_flag is not None:
                candidates.append(soa_flag)

        # 4) Stats flag for VISIT_WINDOW_AGGRESSIVENESS, gated. Owns its evidence.
        stats_outcome = self._stats_flag(cto, cohorts, effective_as_of)
        if isinstance(stats_outcome, Abstention):
            abstentions.append(stats_outcome)
        elif stats_outcome is not None:
            candidates.append(stats_outcome)

        # 5) Bind NON-EMPTY cited passages to every candidate (seam #6).
        cited_flags = [self._bind_evidence(flag) for flag in candidates]

        # 6) Dedupe by category (best per category) then rank descending.
        deduped = self._dedupe(cited_flags)
        deduped.sort(key=self._rank_key, reverse=True)

        results: list[FlagCandidate | Abstention] = list(deduped)
        results.extend(abstentions)
        return results

    def _stats_flag(
        self,
        cto: CanonicalTrialObject,
        cohorts: dict[RiskCategory, ComparatorCohort],
        as_of: date,
    ) -> FlagCandidate | Abstention | None:
        category = RiskCategory.VISIT_WINDOW_AGGRESSIVENESS
        cohort = cohorts.get(category)
        if cohort is None:
            return None
        feats = build_features(cto, cohort, as_of)
        raw = self.stat_model.predict_proba(feats)
        calibrated, abstain = self.gate.apply(category, raw, cohort.support)
        if abstain:
            return Abstention(
                category=category,
                reason="calibrated lower bound below threshold or insufficient support",
                support=cohort.support,
            )
        return FlagCandidate(
            flag_id=f"stat.{category.value}",
            category=category,
            rule_or_model_id="stat_visit_window",
            comparators=cohort,
            effect_size=_cohort_amendment_rate(cohort),
            calibrated_probability=calibrated,
            time_to_amendment_days=self.stat_model.predict_ttoa(feats),
            # Evidence MUST derive from THIS flag's OWN cohort.
            evidence=_placeholder_evidence(cohort),
        )

    def _bind_evidence(self, flag: FlagCandidate) -> FlagCandidate:
        """Attach non-empty cited passages drawn from the flag's own cohort."""
        cited = _cited_from_cohort(flag.comparators)
        if self.ledger is not None:
            # Task 16: ledger.bind MUST call content_hash_for(comparator_nct_versions,
            # cited, cost_mapping) over the full bundle so hashes are consistent
            # across the ledger and non-ledger paths.
            bundle = self.ledger.bind(flag, cited)
        else:
            base = flag.evidence
            bundle = EvidenceBundle(
                comparator_nct_versions=base.comparator_nct_versions,
                cited_passages=cited,
                cost_mapping=base.cost_mapping,
                # Recompute over the FULL bundle (cited passages now included)
                # so the hash covers the actual evidence shipped, not the stale
                # placeholder hash that had empty cited_passages.
                content_hash=content_hash_for(
                    base.comparator_nct_versions, cited, base.cost_mapping
                ),
            )
        return flag.model_copy(update={"evidence": bundle})

    @staticmethod
    def _rank_key(flag: FlagCandidate) -> tuple[float, float]:
        prob = flag.calibrated_probability if flag.calibrated_probability is not None else 0.0
        return (prob, flag.effect_size)

    def _dedupe(self, flags: list[FlagCandidate]) -> list[FlagCandidate]:
        best: dict[RiskCategory, FlagCandidate] = {}
        for flag in flags:
            current = best.get(flag.category)
            if current is None or self._rank_key(flag) > self._rank_key(current):
                best[flag.category] = flag
        return list(best.values())
