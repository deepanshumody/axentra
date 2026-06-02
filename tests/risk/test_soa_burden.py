from __future__ import annotations

from datetime import date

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
from axentra.risk.rules.engine import content_hash_for
from axentra.risk.soa_burden import SoaBurdenScorer
from axentra.types import (
    AmendmentEvent,
    ChangeCategory,
    ComparatorCohort,
    ComparatorTrial,
    Phase,
    RiskCategory,
)

_WEIGHTS: dict[str, float] = {
    "ecg": 1.0,
    "biopsy": 5.0,
    "pk": 2.0,
    "labs": 0.5,
}


def _soa(visits: list[Visit]) -> ScheduleOfAssessments:
    return ScheduleOfAssessments(visits=visits)


def _cto(soa: ScheduleOfAssessments) -> CanonicalTrialObject:
    return CanonicalTrialObject(
        nct_id="NCT00000003",
        phase=Phase.PHASE_2,
        indication=Indication(text="ind", mesh_id=None),
        biomarkers=[],
        design=StudyDesign(randomized=True, blinding="double", n_arms=2, planned_enrollment=100),
        arms=[Arm(name="a", arm_type="experimental")],
        endpoints=[Endpoint(name="OS", kind="survival", is_primary=True)],
        eligibility=[EligibilityCriterion(text="inc", is_inclusion=True, structured=None)],
        soa=soa,
        sponsor=Sponsor(name="S", sponsor_class="INDUSTRY"),
        geographies=["US"],
        therapeutic_area="oncology",
        design_date=date(2023, 1, 1),
        provenance={},
    )


def _cohort(amended_fraction: float, support: int) -> ComparatorCohort:
    members: list[ComparatorTrial] = []
    n_amended = round(amended_fraction * support)
    for i in range(support):
        amended = i < n_amended
        events: list[AmendmentEvent] = []
        if amended:
            events.append(
                AmendmentEvent(
                    nct_id=f"NCT8{i:07d}",
                    from_version="1",
                    to_version="2",
                    submitted_date=date(2023, 5, 1),
                    changed_fields=["soa"],
                    category=ChangeCategory.SOA,
                    is_substantial=True,
                )
            )
        members.append(
            ComparatorTrial(
                nct_id=f"NCT8{i:07d}",
                version="1",
                similarity=0.8,
                amended=amended,
                amendment_events=events,
            )
        )
    return ComparatorCohort(query_fingerprint="fp", members=members, support=support)


def test_score_low_burden() -> None:
    scorer = SoaBurdenScorer(weights=_WEIGHTS)
    soa = _soa(
        [
            Visit(name="v1", day=0, window_days=7, procedures=["labs"]),
            Visit(name="v2", day=28, window_days=7, procedures=["labs", "ecg"]),
        ]
    )
    # weighted procedures = labs(0.5) + labs(0.5) + ecg(1.0) = 2.0
    # density = total procedures (3) / n_visits (2) = 1.5
    # score = 2.0 * 1.5 = 3.0
    assert scorer.score(soa) == 3.0


def test_score_high_burden() -> None:
    scorer = SoaBurdenScorer(weights=_WEIGHTS)
    soa = _soa(
        [
            Visit(name="v1", day=0, window_days=3, procedures=["biopsy", "pk", "ecg"]),
            Visit(name="v2", day=14, window_days=3, procedures=["biopsy", "labs"]),
        ]
    )
    # weighted = biopsy(5) + pk(2) + ecg(1) + biopsy(5) + labs(0.5) = 13.5
    # density = 5 procedures / 2 visits = 2.5
    # score = 13.5 * 2.5 = 33.75
    assert scorer.score(soa) == 33.75


def test_score_empty_soa_is_zero() -> None:
    scorer = SoaBurdenScorer(weights=_WEIGHTS)
    assert scorer.score(_soa([])) == 0.0


def test_unknown_procedure_uses_default_weight_one() -> None:
    scorer = SoaBurdenScorer(weights={"known": 2.0})
    soa = _soa([Visit(name="v", day=0, window_days=7, procedures=["unknown"])])
    # weighted = 1.0 (default) ; density = 1/1 = 1 ; score = 1.0
    assert scorer.score(soa) == 1.0


def test_as_flag_returns_none_below_threshold() -> None:
    scorer = SoaBurdenScorer(weights=_WEIGHTS, threshold=100.0)
    soa = _soa([Visit(name="v", day=0, window_days=7, procedures=["labs"])])
    cto = _cto(soa)
    cohort = _cohort(0.5, support=4)
    assert scorer.as_flag(cto, cohort) is None


def test_as_flag_returns_flag_above_threshold() -> None:
    scorer = SoaBurdenScorer(weights=_WEIGHTS, threshold=1.0)
    soa = _soa(
        [
            Visit(name="v1", day=0, window_days=3, procedures=["biopsy", "pk"]),
            Visit(name="v2", day=14, window_days=3, procedures=["biopsy"]),
        ]
    )
    cto = _cto(soa)
    cohort = _cohort(amended_fraction=0.75, support=4)
    flag = scorer.as_flag(cto, cohort)
    assert flag is not None
    assert flag.category is RiskCategory.SOA_BURDEN
    assert flag.flag_id == "soa_burden"
    assert flag.rule_or_model_id == "soa_burden"
    assert flag.effect_size == 0.75  # cohort amendment rate
    assert flag.calibrated_probability is None
    assert flag.comparators is cohort
    assert flag.evidence.cited_passages == []
    assert len(flag.evidence.content_hash) == 64


def test_as_flag_cost_mapping_populated() -> None:
    """cost_mapping must carry per-procedure burden contributions (appendix seam #6)."""
    scorer = SoaBurdenScorer(weights=_WEIGHTS, threshold=1.0)
    soa = _soa(
        [
            Visit(name="v1", day=0, window_days=3, procedures=["biopsy", "pk"]),
            Visit(name="v2", day=14, window_days=3, procedures=["biopsy"]),
        ]
    )
    cto = _cto(soa)
    cohort = _cohort(amended_fraction=0.75, support=4)
    flag = scorer.as_flag(cto, cohort)
    assert flag is not None
    # biopsy appears in v1 + v2 → 5.0 + 5.0 = 10.0; pk appears once → 2.0
    assert flag.evidence.cost_mapping == {"biopsy": 10.0, "pk": 2.0}
    # content_hash must be recomputed over the FULL final bundle (not the placeholder hash)
    expected_hash = content_hash_for(
        flag.evidence.comparator_nct_versions,
        flag.evidence.cited_passages,
        flag.evidence.cost_mapping,
    )
    assert flag.evidence.content_hash == expected_hash
