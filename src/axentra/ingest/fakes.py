"""Single-owner in-memory fakes for the CT.gov + History clients.

These fakes are the SINGLE OWNER of ``FakeCtGovClient`` / ``FakeHistoryClient``
(integration seam #2). They are shared by Task 9's corpus-build tests and Task
18's CLI, so the constructor contract is unified here: each is built from
pre-loaded raw CT.gov v2 bodies and exposes the same async method surface as the
real :class:`~axentra.ingest.ctgov.CtGovClient` /
:class:`~axentra.ingest.history.HistoryClient`.

Each fake constructs ``CtGovRecord(nct_id=..., version=..., raw=...)`` WITH the
``version`` argument, reading the version label from the raw record's top-level
snake_case transport envelope (``version``) — distinct from the nested camelCase
``protocolSection`` body that ``to_cto`` consumes.
"""

from __future__ import annotations

from axentra.ingest.ctgov import CtGovRecord


class FakeCtGovClient:
    """In-memory fake exposing the latest version of each trial.

    Matches :meth:`CtGovClient.fetch_study` (async, by ``nct_id``).
    """

    def __init__(self, latest: dict[str, dict[str, object]]) -> None:
        self._latest = latest

    async def fetch_study(self, nct_id: str) -> CtGovRecord:
        if nct_id not in self._latest:
            raise KeyError(f"nct_id {nct_id!r} not in fake data")
        raw = self._latest[nct_id]
        return CtGovRecord(nct_id=nct_id, version=str(raw["version"]), raw=raw)


class FakeHistoryClient:
    """In-memory fake yielding ordered version history (oldest -> newest).

    Matches :meth:`HistoryClient.fetch_versions` (async, by ``nct_id``).
    """

    def __init__(self, history: dict[str, list[dict[str, object]]]) -> None:
        self._history = history

    async def fetch_versions(self, nct_id: str) -> list[CtGovRecord]:
        if nct_id not in self._history:
            raise KeyError(f"nct_id {nct_id!r} not in fake data")
        return [
            CtGovRecord(nct_id=nct_id, version=str(raw["version"]), raw=raw)
            for raw in self._history[nct_id]
        ]
