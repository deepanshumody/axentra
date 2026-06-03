import json
from pathlib import Path

import httpx
import pytest

from axentra.ingest.cohort import CtGovSearchClient, NctSpec, build_worklist

FIXTURE = Path(__file__).parent.parent.parent / "data" / "fixtures" / "ctgov_search_response.json"


def _load_pages() -> dict[str, dict[str, object]]:
    with FIXTURE.open() as fh:
        data: dict[str, dict[str, object]] = json.load(fh)
        return data


def _make_handler(pages: dict[str, dict[str, object]]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v2/studies"
        assert request.url.params.get("query.term")
        token = request.url.params.get("pageToken", "")
        body = pages.get(token)
        if body is None:
            return httpx.Response(404, json={"error": f"bad token {token!r}"})
        return httpx.Response(200, json=body)

    return httpx.MockTransport(handler)


def test_nctspec_is_frozen_and_requires_both_fields() -> None:
    spec = NctSpec(nct_id="NCT01000001", biomarker_family="HER2")
    assert spec.nct_id == "NCT01000001"
    assert spec.biomarker_family == "HER2"
    with pytest.raises((AttributeError, TypeError)):
        spec.nct_id = "NCT99999999"  # type: ignore[misc]


@pytest.mark.asyncio
async def test_search_follows_pagination_and_returns_all_nct_ids() -> None:
    pages = _load_pages()
    transport = _make_handler(pages)
    async with httpx.AsyncClient(transport=transport, base_url="https://clinicaltrials.gov") as ac:
        client = CtGovSearchClient(transport=ac)
        nct_ids = await client.search("EGFR AND NSCLC", page_size=2)

    assert nct_ids == ["NCT01000001", "NCT01000002", "NCT01000003"]


@pytest.mark.asyncio
async def test_search_respects_max_pages() -> None:
    pages = _load_pages()
    transport = _make_handler(pages)
    async with httpx.AsyncClient(transport=transport, base_url="https://clinicaltrials.gov") as ac:
        client = CtGovSearchClient(transport=ac)
        nct_ids = await client.search("EGFR AND NSCLC", page_size=2, max_pages=1)

    assert nct_ids == ["NCT01000001", "NCT01000002"]


@pytest.mark.asyncio
async def test_build_worklist_dedupes_first_family_wins() -> None:
    pages = _load_pages()
    transport = _make_handler(pages)
    async with httpx.AsyncClient(transport=transport, base_url="https://clinicaltrials.gov") as ac:
        client = CtGovSearchClient(transport=ac)
        # Both families return the SAME pages (same mock), so all three NCTs
        # are matched by both. First family iterated (EGFR_ALK_NSCLC) must win.
        families: dict[str, list[str]] = {
            "EGFR_ALK_NSCLC": ["EGFR AND NSCLC"],
            "PD_L1_IO": ["PD-L1"],
        }
        worklist = await build_worklist(families, client)

    by_nct = {s.nct_id: s.biomarker_family for s in worklist}
    assert by_nct == {
        "NCT01000001": "EGFR_ALK_NSCLC",
        "NCT01000002": "EGFR_ALK_NSCLC",
        "NCT01000003": "EGFR_ALK_NSCLC",
    }
    # Dedupe: each NCT appears exactly once.
    assert len(worklist) == len(by_nct)
    # Stable order: discovery order preserved.
    assert [s.nct_id for s in worklist] == ["NCT01000001", "NCT01000002", "NCT01000003"]
