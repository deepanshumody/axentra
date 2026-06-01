from __future__ import annotations

from datetime import date

from axentra.cto.feature_view import TrialFeatureView
from axentra.cto.schema import (
    Arm,
    Biomarker,
    CanonicalTrialObject,
    EligibilityCriterion,
    Endpoint,
    Indication,
    ScheduleOfAssessments,
    Sponsor,
    StudyDesign,
    Visit,
)
from axentra.risk.rules.engine import (
    Rule,
    RuleEngine,
    _placeholder_evidence,
)
from axentra.types import (
    AmendmentEvent,
    ChangeCategory,
    ComparatorCohort,
    ComparatorTrial,
    Phase,
    RiskCategory,
)


def _make_cto(
    *,
    n_inclusion: int = 2,
    n_exclusion: int = 1,
    min_window: int = 30,
    biomarkers: list[Biomarker] | None = None,
    endpoints: list[Endpoint] | None = None,
    therapeutic_area: str = "oncology",
) -> CanonicalTrialObject:
    eligibility: list[EligibilityCriterion] = []
    for i in range(n_inclusion):
        eligibility.append(
            EligibilityCriterion(text=f"inc {i}", is_inclusion=True, structured=None)
        )
    for i in range(n_exclusion):
        eligibility.append(
            EligibilityCriterion(text=f"exc {i}", is_inclusion=False, structured=None)
        )
    visits = [
        Visit(name="screening", day=0, window_days=min_window, procedures=["ecg"]),
        Visit(name="cycle1", day=21, window_days=min_window + 3, procedures=["pk"]),
    ]
    if endpoints is None:
        endpoints = [Endpoint(name="ORR", kind="response", is_primary=True)]
    return CanonicalTrialObject(
        nct_id="NCT00000001",
        phase=Phase.PHASE_2,
        indication=Indication(text="NSCLC", mesh_id="D002289"),
        biomarkers=biomarkers if biomarkers is not None else [],
        design=StudyDesign(randomized=True, blinding="double", n_arms=2, planned_enrollment=120),
        arms=[
            Arm(name="experimental", arm_type="experimental"),
            Arm(name="control", arm_type="active_comparator"),
        ],
        endpoints=endpoints,
        eligibility=eligibility,
        soa=ScheduleOfAssessments(visits=visits),
        sponsor=Sponsor(name="Acme", sponsor_class="INDUSTRY"),
        geographies=["US"],
        therapeutic_area=therapeutic_area,
        design_date=date(2023, 1, 1),
        provenance={},
    )


def _make_cohort(amended_fraction: float, support: int) -> ComparatorCohort:
    members: list[ComparatorTrial] = []
    n_amended = round(amended_fraction * support)
    for i in range(support):
        amended = i < n_amended
        events: list[AmendmentEvent] = []
        if amended:
            events.append(
                AmendmentEvent(
                    nct_id=f"NCT9{i:07d}",
                    from_version="1",
                    to_version="2",
                    submitted_date=date(2023, 6, 1),
                    changed_fields=["eligibility"],
                    category=ChangeCategory.ELIGIBILITY,
                    is_substantial=True,
                )
            )
        members.append(
            ComparatorTrial(
                nct_id=f"NCT9{i:07d}",
                version="1",
                similarity=0.9,
                amended=amended,
                amendment_events=events,
            )
        )
    return ComparatorCohort(query_fingerprint="fp", members=members, support=support)


def test_placeholder_evidence_has_hash_and_empty_passages() -> None:
    cohort = _make_cohort(0.5, support=4)
    bundle = _placeholder_evidence(cohort)
    assert bundle.cited_passages == []
    assert len(bundle.content_hash) == 64  # sha256 hexdigest
    assert bundle.comparator_nct_versions == [(m.nct_id, m.version) for m in cohort.members]


def test_rule_fires_produces_flag_with_category_and_effect_size() -> None:
    cto = _make_cto()
    cohort = _make_cohort(amended_fraction=0.5, support=4)

    rule = Rule(
        id="always_fire",
        category=RiskCategory.ELIGIBILITY_RESTRICTIVENESS,
        predicate=lambda fv: fv.n_inclusion_criteria() >= 1,
        evidence_basis="test rule",
    )
    engine = RuleEngine(rules=[rule])
    flags = engine.evaluate(cto, lambda category: cohort)

    assert len(flags) == 1
    flag = flags[0]
    assert flag.flag_id == "always_fire"
    assert flag.category is RiskCategory.ELIGIBILITY_RESTRICTIVENESS
    assert flag.rule_or_model_id == "always_fire"
    assert flag.effect_size == 0.5  # cohort amendment rate
    assert flag.calibrated_probability is None
    assert flag.comparators is cohort
    assert flag.evidence.cited_passages == []


def test_rule_does_not_fire_produces_no_flag() -> None:
    cto = _make_cto()
    cohort = _make_cohort(amended_fraction=0.5, support=4)

    rule = Rule(
        id="never_fire",
        category=RiskCategory.ELIGIBILITY_RESTRICTIVENESS,
        predicate=lambda fv: fv.n_inclusion_criteria() > 1000,
        evidence_basis="test rule",
    )
    engine = RuleEngine(rules=[rule])
    flags = engine.evaluate(cto, lambda category: cohort)
    assert flags == []


def test_predicate_receives_feature_view_not_raw_cto() -> None:
    seen: list[object] = []

    def predicate(fv: TrialFeatureView) -> bool:
        seen.append(fv)
        return False

    cto = _make_cto()
    cohort = _make_cohort(0.0, support=2)
    rule = Rule(
        id="r",
        category=RiskCategory.SOA_BURDEN,
        predicate=predicate,
        evidence_basis="x",
    )
    RuleEngine(rules=[rule]).evaluate(cto, lambda category: cohort)
    assert len(seen) == 1
    assert isinstance(seen[0], TrialFeatureView)


def test_effect_size_zero_when_no_amendments() -> None:
    cto = _make_cto()
    cohort = _make_cohort(amended_fraction=0.0, support=3)
    rule = Rule(
        id="r",
        category=RiskCategory.VISIT_WINDOW_AGGRESSIVENESS,
        predicate=lambda fv: True,
        evidence_basis="x",
    )
    flags = RuleEngine(rules=[rule]).evaluate(cto, lambda category: cohort)
    assert flags[0].effect_size == 0.0


def test_effect_size_zero_when_empty_cohort() -> None:
    cto = _make_cto()
    cohort = ComparatorCohort(query_fingerprint="fp", members=[], support=0)
    rule = Rule(
        id="r",
        category=RiskCategory.SOA_BURDEN,
        predicate=lambda fv: True,
        evidence_basis="x",
    )
    flags = RuleEngine(rules=[rule]).evaluate(cto, lambda category: cohort)
    assert flags[0].effect_size == 0.0
