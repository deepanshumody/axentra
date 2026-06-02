"""Tests for RiskEngine.assess: cohort retrieval, rule/soa/stats flags, abstention, ranking."""

from __future__ import annotations

from datetime import date

from axentra.comparator.retrieve import InsufficientSupport
from axentra.cto.schema import (
    Arm,
    CanonicalTrialObject,
    EligibilityCriterion,
    Endpoint,
    Indication,
    ScheduleOfAssessments,
    Sponsor,
    StudyDesign,
    Visit,
)
from axentra.risk.engine import RiskEngine
from axentra.risk.rules.engine import Rule, RuleEngine
from axentra.risk.soa_burden import SoaBurdenScorer
from axentra.risk.stats.calibrate import CalibratedAbstentionGate
from axentra.risk.stats.model import StatModel
from axentra.types import (
    Abstention,
    AmendmentEvent,
    ChangeCategory,
    ComparatorCohort,
    ComparatorTrial,
    FlagCandidate,
    Phase,
    RiskCategory,
)


def _cto() -> CanonicalTrialObject:
    return CanonicalTrialObject(
        nct_id="NCT00000001",
        phase=Phase.PHASE_2,
        indication=Indication(text="melanoma", mesh_id="D008545"),
        biomarkers=[],
        design=StudyDesign(randomized=True, blinding="double", n_arms=2, planned_enrollment=120),
        arms=[Arm(name="A", arm_type="experimental"), Arm(name="B", arm_type="control")],
        endpoints=[Endpoint(name="ORR", kind="response", is_primary=True)],
        eligibility=[
            EligibilityCriterion(text="age >= 18", is_inclusion=True, structured=None),
            EligibilityCriterion(text="ECOG <= 1", is_inclusion=True, structured=None),
            EligibilityCriterion(text="no brain mets", is_inclusion=False, structured=None),
        ],
        soa=ScheduleOfAssessments(
            visits=[
                Visit(name="V1", day=1, window_days=1, procedures=["ecg", "labs", "ct"]),
                Visit(name="V2", day=8, window_days=2, procedures=["labs", "pk", "biopsy"]),
            ]
        ),
        sponsor=Sponsor(name="Acme", sponsor_class="industry"),
        geographies=["US"],
        therapeutic_area="oncology",
        design_date=date(2024, 1, 1),
        provenance={},
    )


def _cohort(category: RiskCategory, amended_n: int, total: int) -> ComparatorCohort:
    events = [
        AmendmentEvent(
            nct_id="NCTX",
            from_version="1",
            to_version="2",
            submitted_date=date(2023, 6, 1),
            changed_fields=["soa"],
            category=ChangeCategory.SOA,
            is_substantial=True,
        )
    ]
    members: list[ComparatorTrial] = []
    for i in range(total):
        amended = i < amended_n
        members.append(
            ComparatorTrial(
                nct_id=f"NCT{i:08d}",
                version="2",
                similarity=0.9 - i * 0.001,
                amended=amended,
                amendment_events=events if amended else [],
            )
        )
    return ComparatorCohort(
        query_fingerprint=f"{category.value}-fp", members=members, support=total
    )


class _FakeRetriever:
    """Returns a fat cohort for most categories, raises InsufficientSupport for one."""

    def __init__(self, starve: RiskCategory) -> None:
        self._starve = starve

    def find(self, cto: CanonicalTrialObject, category: RiskCategory) -> ComparatorCohort:
        if category is self._starve:
            # Real 3-arg constructor: (category, support, min_support).
            raise InsufficientSupport(category, 0, 20)
        return _cohort(category, amended_n=30, total=40)


def _rule_engine() -> RuleEngine:
    rule = Rule(
        id="onc.elig.restrictive",
        category=RiskCategory.ELIGIBILITY_RESTRICTIVENESS,
        predicate=lambda fv: fv.n_exclusion_criteria() >= 1,
        evidence_basis="cohort amendment rate on restrictive eligibility",
    )
    return RuleEngine(rules=[rule])


def test_assess_produces_mix_with_at_least_one_abstention() -> None:
    engine = RiskEngine(
        rule_engine=_rule_engine(),
        soa_scorer=SoaBurdenScorer(
            weights={"ecg": 1.0, "labs": 0.5, "ct": 2.0, "pk": 1.5, "biopsy": 3.0},
            threshold=0.0,
        ),
        stat_model=StatModel(),
        gate=CalibratedAbstentionGate(threshold=0.10, min_support=20),
        retriever=_FakeRetriever(starve=RiskCategory.ENDPOINT_BIOMARKER_MISMATCH),
    )
    results = engine.assess(_cto())

    abstentions = [r for r in results if isinstance(r, Abstention)]
    flags = [r for r in results if isinstance(r, FlagCandidate)]
    assert len(abstentions) >= 1
    assert len(flags) >= 1
    # the starved category surfaced as an Abstention with the exception's support.
    starved = [a for a in abstentions if a.category is RiskCategory.ENDPOINT_BIOMARKER_MISMATCH]
    assert len(starved) == 1
    assert starved[0].support == 0


def test_every_flag_has_non_empty_cited_passages() -> None:
    engine = RiskEngine(
        rule_engine=_rule_engine(),
        soa_scorer=SoaBurdenScorer(
            weights={"ecg": 1.0, "labs": 0.5, "ct": 2.0, "pk": 1.5, "biopsy": 3.0},
            threshold=0.0,
        ),
        stat_model=StatModel(),
        gate=CalibratedAbstentionGate(threshold=0.10, min_support=20),
        retriever=_FakeRetriever(starve=RiskCategory.ENDPOINT_BIOMARKER_MISMATCH),
    )
    results = engine.assess(_cto())
    flags = [r for r in results if isinstance(r, FlagCandidate)]
    assert flags  # there is at least one flag to check
    for flag in flags:
        assert flag.evidence.cited_passages, f"{flag.category} shipped empty cited_passages"
        # passages are sourced from the flag's OWN comparator cohort members.
        cohort_ncts = {m.nct_id for m in flag.comparators.members}
        for passage in flag.evidence.cited_passages:
            assert passage.source_system == "ctgov"
            assert passage.source_doc_id in cohort_ncts


def test_results_ranked_by_calibrated_prob_then_effect_size() -> None:
    engine = RiskEngine(
        rule_engine=_rule_engine(),
        soa_scorer=SoaBurdenScorer(
            weights={"ecg": 1.0, "labs": 0.5, "ct": 2.0, "pk": 1.5, "biopsy": 3.0},
            threshold=0.0,
        ),
        stat_model=StatModel(),
        gate=CalibratedAbstentionGate(threshold=0.10, min_support=20),
        retriever=_FakeRetriever(starve=RiskCategory.ENDPOINT_BIOMARKER_MISMATCH),
    )
    results = engine.assess(_cto())
    flags = [r for r in results if isinstance(r, FlagCandidate)]

    def sort_key(f: FlagCandidate) -> tuple[float, float]:
        prob = f.calibrated_probability if f.calibrated_probability is not None else 0.0
        return (prob, f.effect_size)

    expected = sorted(flags, key=sort_key, reverse=True)
    assert flags == expected


def test_stats_flag_carries_its_own_cohort_evidence() -> None:
    engine = RiskEngine(
        rule_engine=_rule_engine(),
        soa_scorer=SoaBurdenScorer(weights={"ecg": 1.0, "labs": 0.5}, threshold=1e9),
        stat_model=StatModel(),
        gate=CalibratedAbstentionGate(threshold=0.0, min_support=20),
        retriever=_FakeRetriever(starve=RiskCategory.UNDERPOWERED_ASSUMPTION),
    )
    results = engine.assess(_cto())
    stats_flags = [
        r
        for r in results
        if isinstance(r, FlagCandidate) and r.category is RiskCategory.VISIT_WINDOW_AGGRESSIVENESS
    ]
    assert len(stats_flags) == 1
    flag = stats_flags[0]
    # evidence comparator pairs come from the stats cohort (40 members)
    assert len(flag.evidence.comparator_nct_versions) == 40
    assert flag.evidence.content_hash  # real non-empty sha256
    # cohort attached to the flag is the stats (VISIT_WINDOW_AGGRESSIVENESS) cohort
    assert flag.comparators.query_fingerprint.startswith(
        RiskCategory.VISIT_WINDOW_AGGRESSIVENESS.value
    )
    # cited passages reference THIS cohort's members, never another flag's.
    own_ncts = {m.nct_id for m in flag.comparators.members}
    assert flag.evidence.cited_passages
    for passage in flag.evidence.cited_passages:
        assert passage.source_doc_id in own_ncts


def test_dedupe_one_flag_per_category() -> None:
    # two rules in the SAME category: result must collapse to one flag for it
    r1 = Rule(
        id="onc.elig.a",
        category=RiskCategory.ELIGIBILITY_RESTRICTIVENESS,
        predicate=lambda fv: True,
        evidence_basis="a",
    )
    r2 = Rule(
        id="onc.elig.b",
        category=RiskCategory.ELIGIBILITY_RESTRICTIVENESS,
        predicate=lambda fv: True,
        evidence_basis="b",
    )
    engine = RiskEngine(
        rule_engine=RuleEngine(rules=[r1, r2]),
        soa_scorer=SoaBurdenScorer(weights={"labs": 0.5}, threshold=1e9),
        stat_model=StatModel(),
        gate=CalibratedAbstentionGate(threshold=0.10, min_support=20),
        retriever=_FakeRetriever(starve=RiskCategory.ENDPOINT_BIOMARKER_MISMATCH),
    )
    results = engine.assess(_cto())
    elig = [
        r
        for r in results
        if isinstance(r, FlagCandidate) and r.category is RiskCategory.ELIGIBILITY_RESTRICTIVENESS
    ]
    assert len(elig) == 1


def test_gate_abstention_for_stats_flag() -> None:
    """Gate with threshold=1.0 must abstain even when the cohort is present.

    No calibrated probability can exceed 1.0, so the lower-bound check always
    fails and the gate must emit an Abstention for VISIT_WINDOW_AGGRESSIVENESS.
    There must be NO FlagCandidate of that category in the results.
    """
    engine = RiskEngine(
        rule_engine=_rule_engine(),
        soa_scorer=SoaBurdenScorer(
            weights={"ecg": 1.0, "labs": 0.5, "ct": 2.0, "pk": 1.5, "biopsy": 3.0},
            threshold=1e9,
        ),
        stat_model=StatModel(),
        # threshold=1.0 means calibrated_prob - conformal_delta is always < 1.0,
        # so the gate MUST abstain regardless of support.
        # min_support=1 ensures the support condition is satisfied (cohort has 40).
        gate=CalibratedAbstentionGate(threshold=1.0, min_support=1),
        retriever=_FakeRetriever(starve=RiskCategory.ENDPOINT_BIOMARKER_MISMATCH),
    )
    results = engine.assess(_cto())

    # There must be an Abstention for VISIT_WINDOW_AGGRESSIVENESS (from the gate,
    # not from a missing cohort — the cohort IS present).
    abstentions = [r for r in results if isinstance(r, Abstention)]
    vwa_abstentions = [
        a for a in abstentions if a.category is RiskCategory.VISIT_WINDOW_AGGRESSIVENESS
    ]
    assert len(vwa_abstentions) == 1, (
        f"Expected exactly 1 gate-abstention for VISIT_WINDOW_AGGRESSIVENESS, got {vwa_abstentions}"
    )

    # There must be NO FlagCandidate for VISIT_WINDOW_AGGRESSIVENESS.
    vwa_flags = [
        r
        for r in results
        if isinstance(r, FlagCandidate) and r.category is RiskCategory.VISIT_WINDOW_AGGRESSIVENESS
    ]
    assert len(vwa_flags) == 0, (
        f"Expected no FlagCandidate for VISIT_WINDOW_AGGRESSIVENESS when gate "
        f"abstains, got {vwa_flags}"
    )


def test_ledger_bind_is_used_when_provided() -> None:
    captured: list[tuple[str, int]] = []

    class _FakeLedger:
        def bind(self, flag: FlagCandidate, cited: list[object]) -> object:
            captured.append((flag.flag_id, len(cited)))
            # Return a bundle that carries the cited passages so assess can attach it.
            return flag.evidence.model_copy(update={"cited_passages": list(cited)})

    engine = RiskEngine(
        rule_engine=_rule_engine(),
        soa_scorer=SoaBurdenScorer(weights={"labs": 0.5}, threshold=1e9),
        stat_model=StatModel(),
        gate=CalibratedAbstentionGate(threshold=0.10, min_support=20),
        retriever=_FakeRetriever(starve=RiskCategory.ENDPOINT_BIOMARKER_MISMATCH),
        ledger=_FakeLedger(),
    )
    results = engine.assess(_cto())
    flags = [r for r in results if isinstance(r, FlagCandidate)]
    assert flags
    # ledger.bind was called for every shipped flag, with non-empty cited passages.
    assert captured
    for _flag_id, n_cited in captured:
        assert n_cited >= 1
    for flag in flags:
        assert flag.evidence.cited_passages
