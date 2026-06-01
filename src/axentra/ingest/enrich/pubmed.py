from __future__ import annotations

import httpx

from axentra.types import CitedPassage

_EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


class PubMedClient:
    """Links an NCT id + title to PubMed records via NCBI E-utilities.

    Hermetic: the caller injects an ``httpx.AsyncClient`` whose transport can be
    an ``httpx.MockTransport`` for unit tests.
    """

    def __init__(self, transport: httpx.AsyncClient) -> None:
        self._http = transport

    async def link(self, nct_id: str, title: str) -> list[CitedPassage]:
        pmids = await self._search(nct_id)
        if not pmids:
            return []
        return await self._summaries(pmids)

    async def _search(self, nct_id: str) -> list[str]:
        resp = await self._http.get(
            f"{_EUTILS_BASE}/esearch.fcgi",
            params={
                "db": "pubmed",
                "term": f"{nct_id}[Secondary Source ID]",
                "retmode": "json",
                "retmax": "20",
            },
        )
        resp.raise_for_status()
        payload: dict[str, object] = resp.json()
        result = payload.get("esearchresult")
        if not isinstance(result, dict):
            return []
        idlist = result.get("idlist")
        if not isinstance(idlist, list):
            return []
        return [str(pmid) for pmid in idlist]

    async def _summaries(self, pmids: list[str]) -> list[CitedPassage]:
        resp = await self._http.get(
            f"{_EUTILS_BASE}/esummary.fcgi",
            params={
                "db": "pubmed",
                "id": ",".join(pmids),
                "retmode": "json",
            },
        )
        resp.raise_for_status()
        payload: dict[str, object] = resp.json()
        result = payload.get("result")
        if not isinstance(result, dict):
            return []

        passages: list[CitedPassage] = []
        for pmid in pmids:
            record = result.get(pmid)
            if not isinstance(record, dict):
                continue
            title = str(record.get("title", "")).strip()
            journal = str(record.get("fulljournalname", "")).strip()
            text = title if not journal else f"{title} ({journal})"
            passages.append(
                CitedPassage(
                    source_system="pubmed",
                    source_doc_id=pmid,
                    passage_locator=f"pmid:{pmid}",
                    text=text,
                )
            )
        return passages
