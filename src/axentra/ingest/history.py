"""History-of-Changes client: reconstruct every version's raw body.

Returns :class:`CtGovRecord` objects ordered oldest->newest, each ``.version`` a
sequential label ("1", "2", ...). The submitted date for each version lives in
the History-of-Changes archive and is carried into the raw body so downstream
diffing (Task 6) can read it.
"""

from __future__ import annotations

import httpx

from axentra.ingest.ctgov import CtGovRecord


class HistoryClient:
    """Async client over the CT.gov History-of-Changes archive."""

    def __init__(self, transport: httpx.AsyncClient) -> None:
        self._transport = transport

    async def fetch_versions(self, nct_id: str) -> list[CtGovRecord]:
        resp = await self._transport.get(f"/api/v2/studies/{nct_id}/history")
        resp.raise_for_status()
        body: dict[str, object] = resp.json()
        return self._reconstruct(nct_id, body)

    def _reconstruct(self, nct_id: str, body: dict[str, object]) -> list[CtGovRecord]:
        raw_versions = body.get("studyVersions")
        if not isinstance(raw_versions, list):
            return []

        ordered = sorted(
            (v for v in raw_versions if isinstance(v, dict)),
            key=lambda v: int(str(v.get("version", "0"))),
        )

        records: list[CtGovRecord] = []
        for entry in ordered:
            version_label = str(entry.get("version", ""))
            study = entry.get("study")
            if not isinstance(study, dict):
                continue
            raw: dict[str, object] = dict(study)
            submitted = entry.get("submittedDate")
            if submitted is not None:
                raw["submittedDate"] = submitted
            records.append(CtGovRecord(nct_id=nct_id, version=version_label, raw=raw))
        return records
