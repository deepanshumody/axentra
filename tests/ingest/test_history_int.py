import json
from pathlib import Path

import httpx
import pytest

from axentra.ingest.ctgov import CtGovRecord
from axentra.ingest.history_int import InternalHistoryClient

FIXTURE = (
    Path(__file__).parent.parent.parent / "data" / "fixtures" / "internal_history_response.json"
)


def _load_fixture() -> dict[str, object]:
    with FIXTURE.open() as fh:
        data: dict[str, object] = json.load(fh)
        return data


@pytest.mark.asyncio
async def test_fetch_versions_int_hits_internal_path() -> None:
    payload = _load_fixture()
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as ac:
        client = InternalHistoryClient(transport=ac)
        await client.fetch_versions_int("NCT04000001")

    assert seen_paths == ["/api/int/studies/NCT04000001/history"]


@pytest.mark.asyncio
async def test_fetch_versions_int_returns_ordered_records() -> None:
    payload = _load_fixture()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as ac:
        client = InternalHistoryClient(transport=ac)
        versions = await client.fetch_versions_int("NCT04000001")

    assert [r.version for r in versions] == ["1", "2"]
    for record in versions:
        assert isinstance(record, CtGovRecord)
        assert record.nct_id == "NCT04000001"
    # submittedDate is lifted into the raw body by the reused _reconstruct logic.
    assert versions[0].raw["submittedDate"] == "2021-04-12"
    assert versions[1].raw["submittedDate"] == "2022-01-09"


@pytest.mark.asyncio
async def test_fetch_versions_int_honours_base_url() -> None:
    payload = _load_fixture()
    seen_hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_hosts.append(request.url.host)
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as ac:
        client = InternalHistoryClient(transport=ac, base_url="https://example.test")
        await client.fetch_versions_int("NCT04000001")

    assert seen_hosts == ["example.test"]
