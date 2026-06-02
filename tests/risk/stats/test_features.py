from __future__ import annotations

from datetime import date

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
from axentra.risk.stats.features import build_features
from axentra.types import (
    AmendmentEvent,
    ChangeCategory,
    ComparatorCohort,
    ComparatorTrial,
    Phase,
)


def _cto() -> CanonicalTrialObject:
    eligibility = [
        EligibilityCriterion(text="inc1", is_inclusion=True, structured=None),
        EligibilityCriterion(text="inc2", is_inclusion=True, structured=None),
        EligibilityCriterion(text="exc1", is_inclusion=False, structured=None),
    ]
    visits = [
        Visit(name="v1", day=0, window_days=7, procedures=["labs", "ecg"]),
        Visit(name="v2", day=21, window_days=14, procedures=["pk"]),
    ]
    return CanonicalTrialObject(
        nct_id="NCT00000004",
        phase=Phase.PHASE_2,
        indication=Indication(text="NSCLC", mesh_id="D002289"),
        biomarkers=[Biomarker(symbol="EGFR", hgnc_id="HGNC:3236")],
        design=StudyDesign(randomized=True, blinding="double", n_arms=2, planned_enrollment=150),
        arms=[Arm(name="a", arm_type="experimental")],
        endpoints=[
            Endpoint(name="ORR", kind="response", is_primary=True),
            Endpoint(name="OS", kind="survival", is_primary=False),
        ],
        eligibility=eligibility,
        soa=ScheduleOfAssessments(visits=visits),
        sponsor=Sponsor(name="S", sponsor_class="INDUSTRY"),
        geographies=["US"],
        therapeutic_area="oncology",
        design_date=date(2023, 1, 1),
        provenance={},
    )


def _comparator(nct_id: str, amended: bool, submitted: date | None) -> ComparatorTrial:
    events: list[AmendmentEvent] = []
    if submitted is not None:
        events.append(
            AmendmentEvent(
                nct_id=nct_id,
                from_version="1",
                to_version="2",
                submitted_date=submitted,
                changed_fields=["eligibility"],
                category=ChangeCategory.ELIGIBILITY,
                is_substantial=True,
            )
        )
    return ComparatorTrial(
        nct_id=nct_id,
        version="1",
        similarity=0.9,
        amended=amended,
        amendment_events=events,
    )


def test_build_features_returns_expected_keys_and_types() -> None:
    cto = _cto()
    cohort = ComparatorCohort(
        query_fingerprint="fp",
        members=[
            _comparator("NCT70000001", amended=True, submitted=date(2023, 3, 1)),
            _comparator("NCT70000002", amended=False, submitted=None),
        ],
        support=2,
    )
    feats = build_features(cto, cohort, as_of=date(2023, 12, 31))
    for key in (
        "n_inclusion_criteria",
        "n_exclusion_criteria",
        "min_visit_window_days",
        "max_visit_density",
        "has_biomarker",
        "n_primary_endpoints",
        "planned_enrollment",
        "cohort_support",
        "cohort_amendment_rate",
    ):
        assert key in feats
        assert isinstance(feats[key], float)
    assert feats["n_inclusion_criteria"] == 2.0
    assert feats["n_exclusion_criteria"] == 1.0
    assert feats["min_visit_window_days"] == 7.0
    assert feats["has_biomarker"] == 1.0
    assert feats["n_primary_endpoints"] == 1.0
    assert feats["planned_enrollment"] == 150.0


def test_build_features_excludes_comparators_dated_after_as_of() -> None:
    cto = _cto()
    # one in-window amendment, one FUTURE-dated amendment that must be excluded
    # from the amendment rate but the member is RETAINED in support as unamended-as-of
    cohort = ComparatorCohort(
        query_fingerprint="fp",
        members=[
            _comparator("NCT70000001", amended=True, submitted=date(2023, 3, 1)),
            _comparator("NCT70000099", amended=True, submitted=date(2099, 1, 1)),
        ],
        support=2,
    )
    feats = build_features(cto, cohort, as_of=date(2023, 12, 31))
    # Both members are retained in support (future-only member counted as unamended-as-of)
    assert feats["cohort_support"] == 2.0
    # amendment rate: only NCT70000001 is amended-as-of (1 / 2)
    assert feats["cohort_amendment_rate"] == 0.5


def test_build_features_excludes_future_amendment_but_keeps_unamended_member() -> None:
    cto = _cto()
    # member with ONLY a future amendment is treated as not-yet-amended-as-of,
    # but still a valid (unamended) comparator at as_of.
    cohort = ComparatorCohort(
        query_fingerprint="fp",
        members=[
            _comparator("NCT70000001", amended=True, submitted=date(2023, 3, 1)),
            _comparator("NCT70000100", amended=True, submitted=date(2099, 6, 1)),
            _comparator("NCT70000200", amended=False, submitted=None),
        ],
        support=3,
    )
    feats = build_features(cto, cohort, as_of=date(2024, 1, 1))
    # in-window members: NCT...001 (amended) + NCT...200 (unamended) +
    # NCT...100 retained as unamended-as-of -> support 3, 1 amended / 3
    assert feats["cohort_support"] == 3.0
    assert feats["cohort_amendment_rate"] == 1.0 / 3.0
