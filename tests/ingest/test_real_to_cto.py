from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from axentra.cto.schema import CanonicalTrialObject
from axentra.ingest.ctgov import CtGovRecord, to_cto
from axentra.ingest.real_to_cto import real_cited_passages, real_to_cto
from axentra.types import ApprovalStatus

_FIXTURE = Path(__file__).resolve().parents[2] / "data" / "fixtures" / "real_ctgov_record.json"


def _load_record() -> CtGovRecord:
    with _FIXTURE.open(encoding="utf-8") as fh:
        raw: dict[str, object] = json.load(fh)
    return CtGovRecord(nct_id="NCT04000001", version="1", raw=raw)


def test_phase1_to_cto_raises_on_real_record() -> None:
    """Documents WHY real_to_cto exists: Phase-1 to_cto cannot read a real record."""
    record = _load_record()
    with pytest.raises(ValueError, match="missing axentraExtensions"):
        to_cto(record)


def test_real_to_cto_returns_populated_frozen_cto() -> None:
    record = _load_record()
    cto = real_to_cto(record, biomarker_family="EGFR_ALK_NSCLC")

    assert isinstance(cto, CanonicalTrialObject)
    assert cto.nct_id == "NCT04000001"
    assert cto.therapeutic_area == "oncology"
    # Indication set from conditionsModule.
    assert cto.indication.text != ""
    assert "lung" in cto.indication.text.lower()
    # design_date set from statusModule.studyFirstSubmitDate.
    assert cto.design_date == date(2019, 8, 12)
    # Eligibility parsed into inclusion + exclusion criteria.
    assert len(cto.eligibility) >= 1
    assert any(c.is_inclusion for c in cto.eligibility)
    assert any(not c.is_inclusion for c in cto.eligibility)
    # Endpoints parsed from primary + secondary outcomes.
    assert len(cto.endpoints) >= 1
    assert any(e.is_primary for e in cto.endpoints)
    assert any("Response" in e.name for e in cto.endpoints)
    # Arms parsed from armGroups.
    assert len(cto.arms) == 1
    assert cto.arms[0].name == "EGFR-TKI Monotherapy"
    # Design parsed from designModule.
    assert cto.design.randomized is False
    assert cto.design.planned_enrollment == 88
    # Sponsor parsed from leadSponsor.
    assert cto.sponsor.name == "Sanitized Oncology Sponsor"
    assert cto.sponsor.sponsor_class == "INDUSTRY"
    # SoA stays EMPTY — CT.gov has no structured schedule-of-assessments.
    assert cto.soa.visits == []
    # Provenance carries the real source system + correct approval status.
    assert cto.provenance["cto"].source_system == "ctgov_real"
    assert cto.provenance["cto"].approval_status is ApprovalStatus.UNREVIEWED


def test_real_to_cto_biomarker_family_populates_biomarkers() -> None:
    record = _load_record()
    cto = real_to_cto(record, biomarker_family="EGFR_ALK_NSCLC")
    # Biomarkers inferred from keywords/conditions (EGFR is a keyword).
    symbols = {b.symbol for b in cto.biomarkers}
    assert "EGFR" in symbols


def test_real_to_cto_is_frozen() -> None:
    record = _load_record()
    cto = real_to_cto(record, biomarker_family=None)
    with pytest.raises(ValidationError):
        cto.therapeutic_area = "cardiology"  # type: ignore[misc]


def test_real_cited_passages_returns_real_text() -> None:
    record = _load_record()
    passages = real_cited_passages(record)

    assert len(passages) >= 2
    assert all(p.source_system == "ctgov" for p in passages)
    assert all(p.source_doc_id == "NCT04000001" for p in passages)
    assert all(p.text.strip() != "" for p in passages)
    # At least one passage from eligibility criteria.
    elig = [p for p in passages if p.passage_locator.startswith("eligibilityModule")]
    assert elig
    assert "EGFR" in elig[0].text or "NSCLC" in elig[0].text
    # At least one passage from an outcome measure description.
    outcome = [p for p in passages if "Outcomes" in p.passage_locator]
    assert outcome
    assert outcome[0].text.strip() != ""
