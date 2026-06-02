from __future__ import annotations

import json

import httpx
import pytest

from axentra.ingest.enrich.pubmed import PubMedClient
from axentra.types import CitedPassage


def _handler(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    if "esearch.fcgi" in url:
        assert "NCT01234567" in url
        return httpx.Response(
            200,
            json={"esearchresult": {"idlist": ["30000001", "30000002"]}},
        )
    if "esummary.fcgi" in url:
        return httpx.Response(
            200,
            json={
                "result": {
                    "uids": ["30000001", "30000002"],
                    "30000001": {
                        "uid": "30000001",
                        "title": "A randomized trial of drug X in NSCLC",
                        "fulljournalname": "Journal of Oncology",
                    },
                    "30000002": {
                        "uid": "30000002",
                        "title": "Long-term follow-up of drug X",
                        "fulljournalname": "Lancet Oncology",
                    },
                }
            },
        )
    raise AssertionError(f"unexpected url: {url}")


@pytest.mark.asyncio
async def test_link_returns_cited_passages() -> None:
    transport = httpx.MockTransport(_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        pm = PubMedClient(transport=client)
        passages = await pm.link("NCT01234567", "A study of drug X in NSCLC")

    assert len(passages) == 2
    assert all(isinstance(p, CitedPassage) for p in passages)
    first = passages[0]
    assert first.source_system == "pubmed"
    assert first.source_doc_id == "30000001"
    assert first.passage_locator == "pmid:30000001"
    assert "drug X in NSCLC" in first.text
    assert "Journal of Oncology" in first.text


@pytest.mark.asyncio
async def test_link_empty_when_no_hits() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "esearch.fcgi" in str(request.url):
            return httpx.Response(200, json={"esearchresult": {"idlist": []}})
        raise AssertionError("esummary should not be called with no ids")

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        pm = PubMedClient(transport=client)
        passages = await pm.link("NCT09999999", "no results trial")

    assert passages == []


@pytest.mark.asyncio
async def test_link_handles_malformed_summary() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "esearch.fcgi" in str(request.url):
            return httpx.Response(200, json={"esearchresult": {"idlist": ["1"]}})
        return httpx.Response(200, content=json.dumps({"result": {}}).encode())

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        pm = PubMedClient(transport=client)
        passages = await pm.link("NCT00000001", "title")

    assert passages == []
