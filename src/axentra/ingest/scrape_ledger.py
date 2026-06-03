"""Idempotent-resume ledger for the Stage-1 scrape, backed by stdlib sqlite3.

Records one row per NCT id (``pending`` / ``done`` / ``failed``) with the
snapshot path or error string. ``pending(worklist)`` returns the specs not yet
``done`` so an interrupted scrape resumes without re-fetching completed trials.
"""

from __future__ import annotations

import sqlite3

from axentra.ingest.cohort import NctSpec

_SCHEMA = """
CREATE TABLE IF NOT EXISTS scrape_ledger (
    nct_id        TEXT PRIMARY KEY,
    status        TEXT NOT NULL,
    snapshot_path TEXT,
    error         TEXT
)
"""


class ScrapeLedger:
    """sqlite-backed per-NCT scrape status with idempotent upserts."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        with self._connect() as conn:
            conn.execute(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path)

    def _upsert(
        self,
        nct: str,
        status: str,
        snapshot_path: str | None,
        error: str | None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO scrape_ledger (nct_id, status, snapshot_path, error)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(nct_id) DO UPDATE SET
                    status = excluded.status,
                    snapshot_path = excluded.snapshot_path,
                    error = excluded.error
                """,
                (nct, status, snapshot_path, error),
            )

    def mark_pending(self, nct: str) -> None:
        self._upsert(nct, "pending", None, None)

    def mark_done(self, nct: str, snapshot_path: str) -> None:
        self._upsert(nct, "done", snapshot_path, None)

    def mark_failed(self, nct: str, err: str) -> None:
        self._upsert(nct, "failed", None, err)

    def is_done(self, nct: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM scrape_ledger WHERE nct_id = ? AND status = 'done'",
                (nct,),
            ).fetchone()
        return row is not None

    def pending(self, worklist: list[NctSpec]) -> list[NctSpec]:
        """Return specs whose NCT is not yet ``done`` (idempotent resume)."""
        with self._connect() as conn:
            done_rows = conn.execute(
                "SELECT nct_id FROM scrape_ledger WHERE status = 'done'"
            ).fetchall()
        done = {row[0] for row in done_rows}
        return [spec for spec in worklist if spec.nct_id not in done]
