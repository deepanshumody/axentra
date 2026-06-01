import json
from datetime import date
from pathlib import Path

import httpx
import pytest

from axentra.cto.schema import CanonicalTrialObject
from axentra.ingest.ctgov import CtGovClient, CtGovRecord, to_cto
from axentra.types import ApprovalStatus, Phase

FIXTURE = Path(__file__).parent.parent.parent / "data" / "fixtures" / "ctgov_sample.json"


def _load_fixture() -> dict[str, object]:
    with FIXTURE.open() as fh:
        return json.load(fh)


def test_ctgov_record_is_frozen_and_requires_all_fields() -> None:
    record = CtGovRecord(nct_id="NCT01000001", version="1", raw={"a": 1})
    assert record.nct_id == "NCT01000001"
    assert record.version == "1"
    assert record.raw == {"a": 1}
    with pytest.raises((AttributeError, TypeError)):
        record.nct_id = "NCT99999999"  # type: ignore[misc]


@pytest.mark.asyncio
async def test_fetch_study_parses_record() -> None:
    payload = _load_fixture()

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v2/studies/NCT01000001"
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport, base_url="https://clinicaltrials.gov") as ac:
        client = CtGovClient(transport=ac)
        record = await client.fetch_study("NCT01000001")

    assert isinstance(record, CtGovRecord)
    assert record.nct_id == "NCT01000001"
    assert record.version == "1"
    assert record.raw["protocolSection"]["identificationModule"]["nctId"] == "NCT01000001"


def test_to_cto_maps_record_to_fully_populated_cto() -> None:
    record = CtGovRecord(nct_id="NCT01000001", version="1", raw=_load_fixture())
    cto = to_cto(record)

    assert isinstance(cto, CanonicalTrialObject)
    assert cto.nct_id == "NCT01000001"
    assert cto.phase == Phase.PHASE_2
    assert cto.therapeutic_area == "oncology"
    assert cto.design_date == date(2023, 3, 15)
    assert cto.indication.text == "Non-small cell lung cancer"
    assert cto.indication.mesh_id == "D002289"
    assert cto.design.randomized is True
    assert cto.design.blinding == "DOUBLE"
    assert cto.design.n_arms == 2
    assert cto.design.planned_enrollment == 240
    assert len(cto.arms) == 2
    assert [a.arm_type for a in cto.arms] == ["EXPERIMENTAL", "PLACEBO_COMPARATOR"]
    assert len(cto.endpoints) == 3
    assert cto.endpoints[0].is_primary is True
    assert len(cto.eligibility) == 4
    assert sum(1 for e in cto.eligibility if e.is_inclusion) == 3
    assert cto.eligibility[0].structured == {"stage": "IIIB-IV"}
    assert len(cto.soa.visits) == 3
    assert cto.soa.visits[0].window_days == 14
    assert [b.symbol for b in cto.biomarkers] == ["PD-L1", "EGFR"]
    assert cto.sponsor.name == "Oncovera Therapeutics"
    assert cto.sponsor.sponsor_class == "INDUSTRY"
    assert cto.geographies == ["US", "DE", "JP"]


def test_to_cto_attaches_provenance_with_version_and_extractor() -> None:
    record = CtGovRecord(nct_id="NCT01000001", version="1", raw=_load_fixture())
    cto = to_cto(record)

    assert "cto" in cto.provenance
    prov = cto.provenance["cto"]
    assert prov.source_system == "ctgov_v2"
    assert prov.source_doc_id == "NCT01000001"
    assert prov.source_version == "1"
    assert prov.extractor == "to_cto"
    assert 0.0 <= prov.confidence <= 1.0
    assert prov.approval_status == ApprovalStatus.UNREVIEWED
