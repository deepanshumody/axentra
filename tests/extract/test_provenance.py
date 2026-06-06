"""Tests for locate_span and provenance_ref_for (Stage-2 Task 3).

All tests are hermetic (no AWS, no DB).

TDD order
---------
1. locate_span: exact match returns the str.find offsets.
2. locate_span: whitespace-normalized fallback maps back to original offsets.
3. locate_span: not-found returns None.
4. locate_span: quote is None returns None.
5. provenance_ref_for: locatable quote -> real span + given confidence.
6. provenance_ref_for: unlocatable quote -> confidence 0.0 + passage_locator None.
7. provenance_ref_for: None quote -> confidence 0.0 + passage_locator None.
"""

from __future__ import annotations

from axentra.types import ApprovalStatus

# ---------------------------------------------------------------------------
# locate_span
# ---------------------------------------------------------------------------


def test_locate_span_exact_match() -> None:
    from axentra.extract.provenance import locate_span

    source = "Patients with metastatic NSCLC are eligible."
    span = locate_span(source, "metastatic NSCLC")
    assert span == (14, 30)
    assert source[span[0] : span[1]] == "metastatic NSCLC"


def test_locate_span_whitespace_normalized_match() -> None:
    from axentra.extract.provenance import locate_span

    # Source has a newline + double space where the quote has single spaces.
    source = "Patients with metastatic\n  NSCLC are eligible."
    span = locate_span(source, "metastatic NSCLC")
    assert span is not None
    start, end = span
    # The span must map back onto the original (whitespace-rich) substring.
    assert source[start:end] == "metastatic\n  NSCLC"


def test_locate_span_not_found_returns_none() -> None:
    from axentra.extract.provenance import locate_span

    source = "Patients with metastatic NSCLC are eligible."
    assert locate_span(source, "EGFR mutation") is None


def test_locate_span_none_quote_returns_none() -> None:
    from axentra.extract.provenance import locate_span

    assert locate_span("anything", None) is None


# ---------------------------------------------------------------------------
# provenance_ref_for
# ---------------------------------------------------------------------------


def test_provenance_ref_for_locatable() -> None:
    from axentra.extract.provenance import locate_span, provenance_ref_for

    source = "Patients with metastatic NSCLC are eligible."
    ref = provenance_ref_for(
        field_path="indication.text",
        evidence_quote="metastatic NSCLC",
        confidence=0.91,
        source_text=source,
        source_doc_id="paste-001",
    )
    span = locate_span(source, "metastatic NSCLC")
    assert span is not None
    assert ref.passage_locator == f"{span[0]}:{span[1]}"
    assert ref.confidence == 0.91
    assert ref.source_system == "user_paste"
    assert ref.source_doc_id == "paste-001"
    assert ref.extractor == "bedrock_extractor"
    assert ref.approval_status is ApprovalStatus.UNREVIEWED


def test_provenance_ref_for_unlocatable_clamps_confidence() -> None:
    from axentra.extract.provenance import provenance_ref_for

    source = "Patients with metastatic NSCLC are eligible."
    ref = provenance_ref_for(
        field_path="indication.text",
        evidence_quote="EGFR exon 19 deletion",  # not in source
        confidence=0.88,
        source_text=source,
        source_doc_id="paste-001",
    )
    assert ref.passage_locator is None
    assert ref.confidence == 0.0
    assert ref.approval_status is ApprovalStatus.UNREVIEWED


def test_provenance_ref_for_none_quote_clamps_confidence() -> None:
    from axentra.extract.provenance import provenance_ref_for

    ref = provenance_ref_for(
        field_path="design.n_arms",
        evidence_quote=None,
        confidence=0.5,
        source_text="some text",
        source_doc_id="paste-001",
    )
    assert ref.passage_locator is None
    assert ref.confidence == 0.0
