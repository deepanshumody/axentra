"""Internal History-of-Changes client over ``/api/int/studies/{nct}/history``.

The internal endpoint serves the same ``studyVersions`` envelope as the public
one, so this client REUSES :meth:`HistoryClient._reconstruct` verbatim rather
than reimplementing the parse. The parse lifts each version's ``submittedDate``
into the raw body for downstream diffing/dating.
"""

from __future__ import annotations

import httpx

from axentra.ingest.ctgov import CtGovRecord
from axentra.ingest.history import HistoryClient


class InternalHistoryClient:
    """Async client over the internal CT.gov History-of-Changes endpoint."""

    def __init__(
        self,
        transport: httpx.AsyncClient,
        base_url: str = "https://clinicaltrials.gov",
    ) -> None:
        self._transport = transport
        self._base_url = base_url.rstrip("/")
        # Transport-less HistoryClient: we only call its pure ._reconstruct,
        # which never touches the transport. Reuse, do not reimplement, the parse.
        self._reconstructor = HistoryClient(transport=None)  # type: ignore[arg-type]

    async def fetch_versions_int(self, nct: str) -> list[CtGovRecord]:
        url = f"{self._base_url}/api/int/studies/{nct}/history"
        resp = await self._transport.get(url)
        resp.raise_for_status()
        body: dict[str, object] = resp.json()
        return self._reconstructor._reconstruct(nct, body)
