"""Tests for Gate-1 logic: FieldReview, build_gate1_review, apply_corrections.

All hermetic (no AWS, no DB).

TDD order
---------
1. build_gate1_review surfaces low-confidence / required-missing / unlocatable.
2. build_gate1_review excludes high-confidence locatable fields.
3. apply_corrections rebuilds a NEW frozen CTO with the corrected scalar value.
4. apply_corrections flips the touched field's ProvenanceRef -> CORRECTED.
5. apply_corrections flips shown-untouched fields -> CONFIRMED.
6. apply_corrections never mutates the original (frozen) CTO.
7. apply_corrections supports a nested list-item path (eligibility.0.text).
"""

from __future__ import annotations

import pytest

from axentra.cto.schema import (
    CanonicalTrialObject,
    EligibilityCriterion,
    Indication,
    ScheduleOfAssessments,
    Sponsor,
    StudyDesign,
)
from axentra.types import ApprovalStatus, Phase, ProvenanceRef


def _ref(status: ApprovalStatus = ApprovalStatus.UNREVIEWED) -> ProvenanceRef:
    return ProvenanceRef(
        source_system="user_paste",
        source_doc_id="paste-001",
        source_version=None,
        passage_locator="0:5",
        extractor="bedrock_extractor",
        extractor_version="0.1.0",
        confidence=0.9,
        approval_status=status,
    )


def _sample_cto() -> CanonicalTrialObject:
    return CanonicalTrialObject(
        nct_id=None,
        phase=Phase.PHASE_2,
        indication=Indication(text="NSCLC", mesh_id=None),
        biomarkers=[],
        design=StudyDesign(randomized=True, blinding="DOUBLE", n_arms=2, planned_enrollment=120),
        arms=[],
        endpoints=[],
        eligibility=[
            EligibilityCriterion(text="ECOG 0-1", is_inclusion=True, structured=None),
        ],
        soa=ScheduleOfAssessments(visits=[]),
        sponsor=Sponsor(name="Acme", sponsor_class="INDUSTRY"),
        geographies=[],
        therapeutic_area="oncology",
        design_date=None,
        provenance={
            "indication.text": _ref(),
            "design.n_arms": _ref(),
            "eligibility.0.text": _ref(),
        },
    )


# ---------------------------------------------------------------------------
# build_gate1_review
# ---------------------------------------------------------------------------


def test_build_gate1_review_surfaces_problem_fields() -> None:
    from axentra.extract.gate1 import FieldReview, ReviewReason, build_gate1_review

    reviews = [
        FieldReview(
            path="indication.text",
            value="NSCLC",
            evidence_quote="NSCLC",
            span=(0, 5),
            confidence=0.95,
            reason="",  # clean field -> no review reason
        ),
        FieldReview(
            path="design.blinding",
            value="DOUBLE",
            evidence_quote="double-blind",
            span=(10, 22),
            confidence=0.40,
            reason=ReviewReason.LOW_CONFIDENCE,
        ),
        FieldReview(
            path="design.n_arms",
            value=0,
            evidence_quote=None,
            span=None,
            confidence=0.0,
            reason=ReviewReason.REQUIRED_MISSING,
        ),
        FieldReview(
            path="sponsor.name",
            value="Acme",
            evidence_quote="Acme Pharma",  # not locatable
            span=None,
            confidence=0.0,
            reason=ReviewReason.QUOTE_UNLOCATABLE,
        ),
    ]
    surfaced = build_gate1_review(reviews, conf_floor=0.75)
    paths = {r.path for r in surfaced}
    assert paths == {"design.blinding", "design.n_arms", "sponsor.name"}


def test_build_gate1_review_excludes_clean_fields() -> None:
    from axentra.extract.gate1 import FieldReview, build_gate1_review

    clean = FieldReview(
        path="indication.text",
        value="NSCLC",
        evidence_quote="NSCLC",
        span=(0, 5),
        confidence=0.95,
        reason="",
    )
    assert build_gate1_review([clean], conf_floor=0.75) == []


# ---------------------------------------------------------------------------
# apply_corrections
# ---------------------------------------------------------------------------


def test_apply_corrections_rebuilds_frozen_cto_with_new_scalar() -> None:
    from axentra.extract.gate1 import apply_corrections

    cto = _sample_cto()
    corrected = apply_corrections(cto, {"indication.text": "metastatic NSCLC"})

    assert corrected.indication.text == "metastatic NSCLC"
    # New object, original untouched.
    assert corrected is not cto
    assert cto.indication.text == "NSCLC"


def test_apply_corrections_flips_touched_to_corrected() -> None:
    from axentra.extract.gate1 import apply_corrections

    cto = _sample_cto()
    corrected = apply_corrections(cto, {"design.n_arms": 3})

    assert corrected.design.n_arms == 3
    assert corrected.provenance["design.n_arms"].approval_status is ApprovalStatus.CORRECTED


def test_apply_corrections_flips_untouched_to_confirmed() -> None:
    from axentra.extract.gate1 import apply_corrections

    cto = _sample_cto()
    corrected = apply_corrections(cto, {"design.n_arms": 3})

    # Shown-but-untouched fields are confirmed by the reviewer.
    assert corrected.provenance["indication.text"].approval_status is ApprovalStatus.CONFIRMED
    assert corrected.provenance["eligibility.0.text"].approval_status is ApprovalStatus.CONFIRMED


def test_apply_corrections_never_mutates_original() -> None:
    from axentra.extract.gate1 import apply_corrections

    cto = _sample_cto()
    _ = apply_corrections(cto, {"design.n_arms": 9})

    # Original provenance + value unchanged.
    assert cto.design.n_arms == 2
    assert cto.provenance["design.n_arms"].approval_status is ApprovalStatus.UNREVIEWED

    # The CTO is frozen — direct mutation must raise.
    with pytest.raises(Exception):  # noqa: B017,PT011 - pydantic ValidationError on frozen set
        cto.design.n_arms = 5  # type: ignore[misc]


def test_apply_corrections_supports_nested_list_item_path() -> None:
    from axentra.extract.gate1 import apply_corrections

    cto = _sample_cto()
    corrected = apply_corrections(cto, {"eligibility.0.text": "ECOG 0 only"})

    assert corrected.eligibility[0].text == "ECOG 0 only"
    assert corrected.provenance["eligibility.0.text"].approval_status is ApprovalStatus.CORRECTED
    # Untouched original list item preserved.
    assert cto.eligibility[0].text == "ECOG 0-1"
