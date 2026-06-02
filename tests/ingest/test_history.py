import json
from pathlib import Path

import httpx
import pytest

from axentra.cto.schema import CanonicalTrialObject
from axentra.ingest.ctgov import CtGovRecord, to_cto
from axentra.ingest.history import HistoryClient

FIXTURE = Path(__file__).parent.parent.parent / "data" / "fixtures" / "ctgov_history_sample.json"


def _load_fixture() -> dict[str, object]:
    with FIXTURE.open() as fh:
        data: dict[str, object] = json.load(fh)
        return data


@pytest.mark.asyncio
async def test_fetch_versions_ordered_oldest_to_newest() -> None:
    payload = _load_fixture()

    def handler(request: httpx.Request) -> httpx.Response:
        assert "NCT01000001" in request.url.path
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport, base_url="https://clinicaltrials.gov") as ac:
        client = HistoryClient(transport=ac)
        versions = await client.fetch_versions("NCT01000001")

    assert [r.version for r in versions] == ["1", "2"]
    for record in versions:
        assert isinstance(record, CtGovRecord)
        assert record.nct_id == "NCT01000001"


@pytest.mark.asyncio
async def test_fetch_versions_reconstructs_each_raw_body() -> None:
    payload = _load_fixture()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport, base_url="https://clinicaltrials.gov") as ac:
        client = HistoryClient(transport=ac)
        versions = await client.fetch_versions("NCT01000001")

    v1, v2 = versions
    cto_v1: CanonicalTrialObject = to_cto(v1)
    cto_v2: CanonicalTrialObject = to_cto(v2)

    assert len(cto_v1.eligibility) == 3
    assert len(cto_v2.eligibility) == 4
    assert cto_v1.soa.visits[0].window_days == 14
    assert cto_v2.soa.visits[0].window_days == 7
    assert cto_v1.phase == cto_v2.phase
