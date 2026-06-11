"""serde round-trip tests for graph state (Stage-2 Task 8) — TDD: tests first.

The checkpoint stores Pydantic objects as ``model_dump()`` dicts; the frozen
models must reconstruct byte-identically at the Phase-1 call boundaries.
"""

from __future__ import annotations

from datetime import date

from axentra.cto.schema import (
    CanonicalTrialObject,
    EligibilityCriterion,
    Indication,
    ScheduleOfAssessments,
    Sponsor,
    StudyDesign,
    Visit,
)
from axentra.graph.state import (
    abstention_from_state,
    abstention_to_state,
    cto_from_state,
    cto_to_state,
    flag_from_state,
    flag_to_state,
)
from axentra.types import (
    Abstention,
    ApprovalStatus,
    CitedPassage,
    ComparatorCohort,
    ComparatorTrial,
    EvidenceBundle,
    FlagCandidate,
    Phase,
    ProvenanceRef,
    RiskCategory,
)


def _ref() -> ProvenanceRef:
    return ProvenanceRef(
        source_system="user_paste",
        source_doc_id="paste-001",
        source_version=None,
        passage_locator="0:5",
        extractor="bedrock_extractor",
        extractor_version="0.1.0",
        confidence=0.9,
        approval_status=ApprovalStatus.UNREVIEWED,
    )


def _cto() -> CanonicalTrialObject:
    return CanonicalTrialObject(
        nct_id=None,
        phase=Phase.PHASE_2,
        indication=Indication(text="NSCLC", mesh_id="D002289"),
        biomarkers=[],
        design=StudyDesign(randomized=True, blinding="DOUBLE", n_arms=2, planned_enrollment=120),
        arms=[],
        endpoints=[],
        eligibility=[EligibilityCriterion(text="ECOG 0-1", is_inclusion=True, structured=None)],
        soa=ScheduleOfAssessments(
            visits=[Visit(name="Screening", day=0, window_days=3, procedures=["ECG"])]
        ),
        sponsor=Sponsor(name="Acme", sponsor_class="INDUSTRY"),
        geographies=["US"],
        therapeutic_area="oncology",
        design_date=date(2021, 5, 1),
        provenance={"indication.text": _ref()},
    )


def _flag() -> FlagCandidate:
    cohort = ComparatorCohort(
        query_fingerprint="fp",
        members=[
            ComparatorTrial(
                nct_id="NCT00000001",
                version="3",
                similarity=0.9,
                amended=True,
                amendment_events=[],
            )
        ],
    )
    return FlagCandidate(
        flag_id="elg_001",
        category=RiskCategory.ELIGIBILITY_RESTRICTIVENESS,
        rule_or_model_id="elg_restrict_v1",
        comparators=cohort,
        effect_size=0.62,
        calibrated_probability=0.78,
        time_to_amendment_days=180.0,
        evidence=EvidenceBundle(
            comparator_nct_versions=[("NCT00000001", "3")],
            cited_passages=[
                CitedPassage(
                    source_system="ctgov",
                    source_doc_id="NCT00000001",
                    passage_locator="NCT00000001:3",
                    text="62% of comparable trials were amended.",
                )
            ],
            cost_mapping={"ECG": 250.0},
            content_hash="deadbeef" * 8,
        ),
    )


def test_cto_round_trips_through_state() -> None:
    cto = _cto()
    restored = cto_from_state(cto_to_state(cto))
    assert restored == cto
    # The reconstructed object is genuinely frozen.
    assert restored.model_config.get("frozen") is True


def test_flag_round_trips_through_state() -> None:
    flag = _flag()
    restored = flag_from_state(flag_to_state(flag))
    assert restored == flag


def test_abstention_round_trips_through_state() -> None:
    abstention = Abstention(
        category=RiskCategory.SOA_BURDEN, reason="insufficient support", support=4
    )
    restored = abstention_from_state(abstention_to_state(abstention))
    assert restored == abstention
