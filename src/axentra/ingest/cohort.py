"""Biomarker-family cohort discovery over the documented CT.gov v2 search API.

``CtGovSearchClient`` issues ``GET /api/v2/studies?query.term=...`` requests and
follows ``nextPageToken`` pagination to collect every matching NCT id.
``build_worklist`` fans out across the configured ``biomarker_families`` map,
dedupes globally, and applies a deterministic *first-family-wins* policy so a
trial matched by two families is tagged with whichever family is iterated first.
"""

from __future__ import annotations

from dataclasses import dataclass

import httpx


@dataclass(frozen=True)
class NctSpec:
    """One NCT id tagged with the biomarker family that discovered it."""

    nct_id: str
    biomarker_family: str


def _extract_nct_ids(body: dict[str, object]) -> list[str]:
    studies = body.get("studies")
    out: list[str] = []
    if not isinstance(studies, list):
        return out
    for study in studies:
        if not isinstance(study, dict):
            continue
        section = study.get("protocolSection")
        if not isinstance(section, dict):
            continue
        ident = section.get("identificationModule")
        if not isinstance(ident, dict):
            continue
        nct = ident.get("nctId")
        if isinstance(nct, str) and nct:
            out.append(nct)
    return out


class CtGovSearchClient:
    """Async client over the CT.gov v2 ``/api/v2/studies`` search endpoint."""

    def __init__(self, transport: httpx.AsyncClient) -> None:
        self._transport = transport

    async def search(
        self,
        query: str,
        page_size: int = 100,
        max_pages: int | None = None,
    ) -> list[str]:
        """Return all NCT ids matching ``query``, following ``nextPageToken``.

        ``max_pages`` caps the number of pages fetched (``None`` = unbounded).
        """
        nct_ids: list[str] = []
        page_token: str | None = ""
        pages_fetched = 0

        while True:
            if max_pages is not None and pages_fetched >= max_pages:
                break

            params: dict[str, str | int] = {
                "query.term": query,
                "pageSize": page_size,
            }
            if page_token:
                params["pageToken"] = page_token

            resp = await self._transport.get("/api/v2/studies", params=params)
            resp.raise_for_status()
            body: dict[str, object] = resp.json()
            nct_ids.extend(_extract_nct_ids(body))
            pages_fetched += 1

            next_token = body.get("nextPageToken")
            if not isinstance(next_token, str) or not next_token:
                break
            page_token = next_token

        return nct_ids


async def build_worklist(
    families: dict[str, list[str]],
    client: CtGovSearchClient,
) -> list[NctSpec]:
    """Build a deduped, family-tagged worklist over all family search terms.

    Families and terms are iterated in declaration order; the first family to
    discover an NCT id keeps it (*first family wins* on overlap). Discovery
    order of NCT ids is preserved in the returned list.
    """
    seen: dict[str, str] = {}
    order: list[str] = []
    for family, terms in families.items():
        for term in terms:
            for nct_id in await client.search(term):
                if nct_id in seen:
                    continue
                seen[nct_id] = family
                order.append(nct_id)
    return [NctSpec(nct_id=nct_id, biomarker_family=seen[nct_id]) for nct_id in order]
