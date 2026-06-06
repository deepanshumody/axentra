"""Tests for BedrockExtractor (Stage-2 Task 4) — hermetic via FakeLlmClient.

No AWS. The fake returns a canned envelope dict keyed by tool name "emit_cto";
the extractor validates it into an ExtractionEnvelope and runs envelope_to_cto.
"""

from __future__ import annotations

from axentra.llm.client import FakeLlmClient
from axentra.types import ApprovalStatus, Phase

SOURCE = (
    "A randomized, double-blind Phase 2 study in patients with metastatic NSCLC. "
    "The primary endpoint is progression-free survival. Two arms are planned. "
    "Sponsored by Acme Pharma."
)


def _canned_envelope() -> dict[str, object]:
    """A minimal but valid ExtractionEnvelope dict the fake LLM will 'emit'."""
    return {
        "nct_id": {"value": None, "evidence_quote": None, "confidence": 0.0, "is_present": False},
        "phase": {
            "value": "PHASE_2",
            "evidence_quote": "Phase 2 study",
            "confidence": 0.97,
            "is_present": True,
        },
        "indication_text": {
            "value": "metastatic NSCLC",
            "evidence_quote": "metastatic NSCLC",
            "confidence": 0.95,
            "is_present": True,
        },
        "indication_mesh_id": {
            "value": None,
            "evidence_quote": None,
            "confidence": 0.0,
            "is_present": False,
        },
        "design_randomized": {
            "value": True,
            "evidence_quote": "randomized",
            "confidence": 0.96,
            "is_present": True,
        },
        "design_blinding": {
            "value": "DOUBLE",
            "evidence_quote": "double-blind",
            "confidence": 0.9,
            "is_present": True,
        },
        "design_n_arms": {
            "value": 2,
            "evidence_quote": "Two arms are planned",
            "confidence": 0.93,
            "is_present": True,
        },
        "design_planned_enrollment": {
            "value": None,
            "evidence_quote": None,
            "confidence": 0.0,
            "is_present": False,
        },
        "sponsor_name": {
            "value": "Acme Pharma",
            "evidence_quote": "Acme Pharma",
            "confidence": 0.94,
            "is_present": True,
        },
        "sponsor_class": {
            "value": None,
            "evidence_quote": None,
            "confidence": 0.0,
            "is_present": False,
        },
        "therapeutic_area": {
            "value": None,
            "evidence_quote": None,
            "confidence": 0.0,
            "is_present": False,
        },
        "geographies": {
            "value": None,
            "evidence_quote": None,
            "confidence": 0.0,
            "is_present": False,
        },
        "biomarkers": [],
        "arms": [],
        "endpoints": [
            {
                "name": "progression-free survival",
                "kind": "EFFICACY",
                "is_primary": True,
                "evidence_quote": "primary endpoint is progression-free survival",
                "confidence": 0.95,
            }
        ],
        "eligibility": [
            {
                "text": "metastatic NSCLC",
                "is_inclusion": True,
                "evidence_quote": "metastatic NSCLC",
                "confidence": 0.9,
            }
        ],
        "visits": [],
    }


def test_extractor_returns_populated_cto() -> None:
    from axentra.extract.agent import BedrockExtractor

    fake = FakeLlmClient(tool_responses={"emit_cto": _canned_envelope()})
    extractor = BedrockExtractor(llm=fake, model_id="anthropic.claude-test")

    cto, reviews = extractor.extract(SOURCE)

    assert cto.phase is Phase.PHASE_2
    assert cto.indication.text == "metastatic NSCLC"
    assert cto.design.n_arms == 2
    assert cto.design.randomized is True
    assert len(cto.endpoints) == 1
    assert len(cto.eligibility) >= 1
    # default therapeutic area for the product.
    assert cto.therapeutic_area == "oncology"
    # Fresh extraction is fully unreviewed.
    assert all(ref.approval_status is ApprovalStatus.UNREVIEWED for ref in cto.provenance.values())
    assert isinstance(reviews, list)


def test_extractor_uses_emit_cto_tool_name() -> None:
    """If no 'emit_cto' canned response is registered, the fake raises KeyError."""
    import pytest

    from axentra.extract.agent import BedrockExtractor

    fake = FakeLlmClient(tool_responses={"wrong_tool": _canned_envelope()})
    extractor = BedrockExtractor(llm=fake, model_id="anthropic.claude-test")

    with pytest.raises(KeyError):
        extractor.extract(SOURCE)
