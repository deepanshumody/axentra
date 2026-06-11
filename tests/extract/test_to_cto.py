"""Tests for envelope_to_cto (Stage-2 Task 4).

Hermetic (no AWS, no DB). A crafted ExtractionEnvelope -> a populated frozen
CanonicalTrialObject plus a list of FieldReview flagging required-missing /
low-confidence / unlocatable fields.
"""

from __future__ import annotations

from axentra.extract.envelope import (
    ExtractedBool,
    ExtractedEligibilityItem,
    ExtractedEndpointItem,
    ExtractedInt,
    ExtractedStr,
    ExtractionEnvelope,
)
from axentra.extract.gate1 import ReviewReason
from axentra.types import ApprovalStatus, Phase

SOURCE = (
    "A randomized, double-blind Phase 2 study in patients with metastatic NSCLC. "
    "Eligible patients must have ECOG performance status 0-1. The primary endpoint "
    "is progression-free survival. Two arms are planned with 120 patients enrolled. "
    "Sponsored by Acme Pharma."
)


def _leaf_str(value: str | None, quote: str | None, conf: float, present: bool) -> ExtractedStr:
    return ExtractedStr(value=value, evidence_quote=quote, confidence=conf, is_present=present)


def _full_envelope() -> ExtractionEnvelope:
    return ExtractionEnvelope(
        nct_id=_leaf_str(None, None, 0.0, False),
        phase=_leaf_str("PHASE_2", "Phase 2 study", 0.97, True),
        indication_text=_leaf_str("metastatic NSCLC", "metastatic NSCLC", 0.95, True),
        indication_mesh_id=_leaf_str(None, None, 0.0, False),
        design_randomized=ExtractedBool(
            value=True, evidence_quote="randomized", confidence=0.96, is_present=True
        ),
        design_blinding=_leaf_str("DOUBLE", "double-blind", 0.9, True),
        design_n_arms=ExtractedInt(
            value=2, evidence_quote="Two arms are planned", confidence=0.93, is_present=True
        ),
        design_planned_enrollment=ExtractedInt(
            value=120,
            evidence_quote="120 patients enrolled",
            confidence=0.92,
            is_present=True,
        ),
        sponsor_name=_leaf_str("Acme Pharma", "Acme Pharma", 0.94, True),
        sponsor_class=_leaf_str("INDUSTRY", None, 0.4, False),
        therapeutic_area=_leaf_str("oncology", None, 0.5, False),
        geographies=_leaf_str(None, None, 0.0, False),
        biomarkers=[],
        arms=[],
        endpoints=[
            ExtractedEndpointItem(
                name="progression-free survival",
                kind="EFFICACY",
                is_primary=True,
                evidence_quote="primary endpoint is progression-free survival",
                confidence=0.95,
            )
        ],
        eligibility=[
            ExtractedEligibilityItem(
                text="ECOG performance status 0-1",
                is_inclusion=True,
                evidence_quote="ECOG performance status 0-1",
                confidence=0.9,
            )
        ],
        visits=[],
    )


def test_envelope_to_cto_populates_frozen_cto() -> None:
    from axentra.extract.to_cto import envelope_to_cto

    cto, reviews = envelope_to_cto(_full_envelope(), SOURCE)

    # Populated.
    assert cto.indication.text == "metastatic NSCLC"
    assert cto.phase is Phase.PHASE_2
    assert cto.design.randomized is True
    assert cto.design.n_arms == 2
    assert cto.design.planned_enrollment == 120
    assert cto.therapeutic_area == "oncology"
    assert len(cto.endpoints) == 1
    assert cto.endpoints[0].is_primary is True
    assert len(cto.eligibility) >= 1
    assert cto.sponsor.name == "Acme Pharma"

    # Frozen.
    import pytest

    with pytest.raises(Exception):  # noqa: B017,PT011
        cto.design.n_arms = 5  # type: ignore[misc]

    # Provenance attached for the key fields, all UNREVIEWED.
    assert "indication.text" in cto.provenance
    assert "design.n_arms" in cto.provenance
    assert all(ref.approval_status is ApprovalStatus.UNREVIEWED for ref in cto.provenance.values())

    # The reviews list is non-empty and is the full per-field set.
    assert isinstance(reviews, list)
    assert any(r.path == "indication.text" for r in reviews)


def test_envelope_to_cto_flags_required_missing_n_arms() -> None:
    from axentra.extract.gate1 import build_gate1_review
    from axentra.extract.to_cto import envelope_to_cto

    env = _full_envelope()
    # n_arms absent -> required-missing.
    env = env.model_copy(
        update={
            "design_n_arms": ExtractedInt(
                value=None, evidence_quote=None, confidence=0.0, is_present=False
            )
        }
    )
    cto, reviews = envelope_to_cto(env, SOURCE)

    # Typed default placed, not a silent guess.
    assert cto.design.n_arms == 0

    n_arms_reviews = [r for r in reviews if r.path == "design.n_arms"]
    assert len(n_arms_reviews) == 1
    assert n_arms_reviews[0].reason == ReviewReason.REQUIRED_MISSING

    # It is surfaced by the Gate-1 filter.
    surfaced = build_gate1_review(reviews)
    assert any(r.path == "design.n_arms" for r in surfaced)


def test_envelope_to_cto_flags_low_confidence_and_unlocatable() -> None:
    from axentra.extract.to_cto import envelope_to_cto

    env = _full_envelope()
    # sponsor_class: present value but low confidence + no quote -> flagged.
    cto, reviews = envelope_to_cto(env, SOURCE)

    by_path = {r.path: r for r in reviews}

    # therapeutic_area was given no quote -> confidence clamped to 0 -> low.
    assert by_path["therapeutic_area"].confidence == 0.0

    # An unlocatable quote field would be clamped + flagged.
    env2 = env.model_copy(
        update={
            "indication_text": ExtractedStr(
                value="EGFR-mutant disease",
                evidence_quote="EGFR exon 19 deletion",  # not in SOURCE
                confidence=0.9,
                is_present=True,
            )
        }
    )
    _, reviews2 = envelope_to_cto(env2, SOURCE)
    ind = {r.path: r for r in reviews2}["indication.text"]
    assert ind.span is None
    assert ind.confidence == 0.0
    assert ind.reason == ReviewReason.QUOTE_UNLOCATABLE


def test_envelope_to_cto_empty_soa_when_no_visits() -> None:
    from axentra.extract.to_cto import envelope_to_cto

    cto, _ = envelope_to_cto(_full_envelope(), SOURCE)
    assert cto.soa.visits == []
