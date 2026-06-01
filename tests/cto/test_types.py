from datetime import date

import pytest
from pydantic import ValidationError

from axentra.cto.schema import CanonicalTrialObject
from axentra.types import (
    AmendmentEvent,
    ApprovalStatus,
    ChangeCategory,
    CitedPassage,
    ComparatorCohort,
    ComparatorTrial,
    EvidenceBundle,
    FlagCandidate,
    Phase,
    ProvenanceRef,
    RiskCategory,
)


def test_strenum_value_equality() -> None:
    # StrEnum members compare equal to their string value.
    assert Phase.PHASE_1 == "PHASE_1"
    assert RiskCategory.SOA_BURDEN == "SOA_BURDEN"
    assert ChangeCategory.ELIGIBILITY == "ELIGIBILITY"
    assert ApprovalStatus.UNREVIEWED == "UNREVIEWED"
    assert Phase("NA") is Phase.NA


def test_amendment_event_labels_not_dates() -> None:
    event = AmendmentEvent(
        nct_id="NCT00000001",
        from_version="1",
        to_version="2",
        submitted_date=date(2021, 6, 1),
        changed_fields=["eligibility"],
        category=ChangeCategory.ELIGIBILITY,
        is_substantial=True,
    )
    assert event.from_version == "1"
    assert event.to_version == "2"
    assert event.submitted_date == date(2021, 6, 1)


def test_comparator_cohort_support_matches_members() -> None:
    member = ComparatorTrial(
        nct_id="NCT00000002",
        version="1",
        similarity=0.91,
        amended=False,
        amendment_events=[],
    )
    cohort = ComparatorCohort(query_fingerprint="abc", members=[member], support=1)
    assert cohort.support == len(cohort.members)


def test_provenance_ref_confidence_validation() -> None:
    ref = ProvenanceRef(
        source_system="ctgov",
        source_doc_id="NCT00000001",
        source_version="1",
        passage_locator="protocolSection/eligibility/0",
        extractor="ctgov_v2",
        extractor_version="0.1.0",
        confidence=0.8,
        approval_status=ApprovalStatus.UNREVIEWED,
    )
    assert 0.0 <= ref.confidence <= 1.0
    with pytest.raises(ValidationError):
        ProvenanceRef(
            source_system="ctgov",
            source_doc_id="NCT00000001",
            source_version=None,
            passage_locator=None,
            extractor="ctgov_v2",
            extractor_version="0.1.0",
            confidence=1.5,
            approval_status=ApprovalStatus.UNREVIEWED,
        )


def test_flag_candidate_and_evidence_bundle() -> None:
    cohort = ComparatorCohort(query_fingerprint="fp", members=[], support=0)
    bundle = EvidenceBundle(
        comparator_nct_versions=[("NCT00000003", "2")],
        cited_passages=[
            CitedPassage(
                source_system="ctgov",
                source_doc_id="NCT00000003",
                passage_locator="loc",
                text="Some passage",
            )
        ],
        cost_mapping={"mri": 1200.0},
        content_hash="deadbeef",
    )
    flag = FlagCandidate(
        flag_id="f1",
        category=RiskCategory.ELIGIBILITY_RESTRICTIVENESS,
        rule_or_model_id="ONC_ELIG_1",
        comparators=cohort,
        effect_size=0.3,
        calibrated_probability=None,
        time_to_amendment_days=None,
        evidence=bundle,
    )
    assert flag.evidence.cost_mapping["mri"] == 1200.0
    assert flag.calibrated_probability is None


def test_cto_imported_from_schema_not_types() -> None:
    # R14: CanonicalTrialObject is always imported from axentra.cto.schema.
    import axentra.types as t

    assert not hasattr(t, "CanonicalTrialObject")
    assert CanonicalTrialObject.__module__ == "axentra.cto.schema"
