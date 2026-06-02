from __future__ import annotations

import math
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from sqlalchemy.orm import Session


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class VectorStore(Protocol):
    def add(
        self,
        nct_id: str,
        version: str,
        vector: list[float],
        payload: dict[str, object],
    ) -> None: ...

    def query(
        self, vector: list[float], k: int
    ) -> list[tuple[str, str, float, dict[str, object]]]: ...


class InMemoryVectorStore:
    """Exact cosine-similarity vector store for unit tests and CLI defaults."""

    def __init__(self) -> None:
        self._items: list[tuple[str, str, list[float], dict[str, object]]] = []

    def add(
        self,
        nct_id: str,
        version: str,
        vector: list[float],
        payload: dict[str, object],
    ) -> None:
        self._items.append((nct_id, version, list(vector), dict(payload)))

    def query(self, vector: list[float], k: int) -> list[tuple[str, str, float, dict[str, object]]]:
        scored: list[tuple[str, str, float, dict[str, object]]] = [
            (nct_id, version, _cosine(vector, vec), payload)
            for nct_id, version, vec, payload in self._items
        ]
        scored.sort(key=lambda row: row[2], reverse=True)
        return scored[:k]


class PgVectorStore:
    """pgvector-backed store reading/writing the ``comparator_vectors`` table.

    The table (with a ``vector(16)`` column + tenant_id/consent_flag) is created
    by Task 3's 0001 migration. Exercised only under @pytest.mark.integration.
    """

    def __init__(self, session: Session) -> None:
        self._session = session

    def add(
        self,
        nct_id: str,
        version: str,
        vector: list[float],
        payload: dict[str, object],
    ) -> None:
        from sqlalchemy import text

        self._session.execute(
            text(
                "INSERT INTO comparator_vectors "
                "(nct_id, version, embedding, payload, tenant_id, consent_flag) "
                "VALUES (:nct_id, :version, CAST(:embedding AS vector), "
                "CAST(:payload AS JSONB), :tenant_id, :consent_flag)"
            ),
            {
                "nct_id": nct_id,
                "version": version,
                "embedding": "[" + ",".join(str(x) for x in vector) + "]",
                "payload": _json_dumps(payload),
                "tenant_id": "public",
                "consent_flag": False,
            },
        )
        # The caller owns transaction boundaries; flush so the row is visible
        # within the same session/transaction without committing.
        self._session.flush()

    def query(self, vector: list[float], k: int) -> list[tuple[str, str, float, dict[str, object]]]:
        from sqlalchemy import text

        literal = "[" + ",".join(str(x) for x in vector) + "]"
        rows = self._session.execute(
            text(
                "SELECT nct_id, version, "
                "1 - (embedding <=> CAST(:vec AS vector)) AS score, payload "
                "FROM comparator_vectors "
                "ORDER BY score DESC "
                "LIMIT :k"
            ),
            {"vec": literal, "k": k},
        ).all()
        out: list[tuple[str, str, float, dict[str, object]]] = []
        for row in rows:
            payload: dict[str, object] = row.payload if isinstance(row.payload, dict) else {}
            out.append((str(row.nct_id), str(row.version), float(row.score), payload))
        return out


def _json_dumps(payload: dict[str, object]) -> str:
    import json

    return json.dumps(payload)
