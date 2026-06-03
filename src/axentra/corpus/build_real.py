"""Build a REAL corpus snapshot from already-scraped raw history snapshots.

The REAL-data twin of :func:`axentra.corpus.build.build_corpus`. Rather than
hitting the network it reads each NCT's raw history snapshot from
``{snapshot_dir}/{nct}.json`` (a ``{"studyVersions": [...]}`` body, exactly the
shape :meth:`HistoryClient._reconstruct` parses), reconstructs ordered
``CtGovRecord`` versions via that SAME logic (reused, not reimplemented),
maps each version with :func:`real_to_cto`, diffs consecutive versions,
classifies each amendment, and idempotently upserts via the Phase-1 ORM helpers
— additionally tagging ``Study.biomarker_family`` from the worklist.

Idempotent and deterministic: re-running over the same snapshots returns the
same ``corpus_snapshot_id`` and creates no duplicate rows. NCTs without a
snapshot file are skipped (logged), never fabricated.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import date
from pathlib import Path

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from axentra.corpus.build import _get_or_create_study, _persist_amendment, _persist_version
from axentra.cto.schema import CanonicalTrialObject
from axentra.db.models import Study
from axentra.ingest.cohort import NctSpec
from axentra.ingest.ctgov import CtGovRecord
from axentra.ingest.history import HistoryClient
from axentra.ingest.real_to_cto import real_to_cto

_LOGGER = logging.getLogger(__name__)


def _load_snapshot(snapshot_dir: str, nct_id: str) -> dict[str, object] | None:
    path = Path(snapshot_dir) / f"{nct_id}.json"
    if not path.exists():
        _LOGGER.warning("no snapshot for %s at %s — skipping", nct_id, path)
        return None
    with path.open(encoding="utf-8") as fh:
        body: dict[str, object] = json.load(fh)
    return body


def _reconstruct_records(nct_id: str, body: dict[str, object]) -> list[CtGovRecord]:
    # R2: HistoryClient._reconstruct(self, nct_id, body) — two args.
    # Transport-less instance reusing the SAME parsing logic (do not reimplement).
    client = HistoryClient(transport=None)  # type: ignore[arg-type]
    return client._reconstruct(nct_id, body)


def _submitted_date_for(record: CtGovRecord) -> date | None:
    """Read the version's submitted date (R8: NO silent sentinel dates).

    Prefer the 'submittedDate' key _reconstruct lifts into ``raw`` (R9);
    fall back to statusModule.lastUpdateSubmitDate; else return None so the
    caller SKIPS-WITH-LOG rather than silently mis-dating the version.
    """
    raw = record.raw
    value = raw.get("submittedDate")
    if isinstance(value, str) and value.strip():
        return date.fromisoformat(value)
    section = raw.get("protocolSection")
    if isinstance(section, dict):
        status = section.get("statusModule")
        if isinstance(status, dict):
            last = status.get("lastUpdateSubmitDate")
            if isinstance(last, str) and last.strip():
                return date.fromisoformat(last)
    return None


def _tag_biomarker_family(session: Session, study: Study, family: str) -> None:
    # Study.biomarker_family is added by the 0002 migration (Task 11); since
    # the column is not yet in the ORM mapping, use a raw SQL UPDATE so it is
    # actually persisted to the DB (write-once: only sets when currently NULL).
    session.execute(
        text(
            "UPDATE study SET biomarker_family = :fam WHERE id = :id AND biomarker_family IS NULL"
        ),
        {"fam": family, "id": study.id},
    )
    session.flush()


def build_real_corpus(
    worklist: list[NctSpec],
    session: Session,
    snapshot_dir: str,
) -> str:
    """Persist a REAL corpus from raw snapshots; return a deterministic id.

    For each :class:`NctSpec` with a snapshot file: reconstruct ordered
    version records, map each via :func:`real_to_cto`, persist versions and
    consecutive-version amendments via the Phase-1 idempotent ORM helpers, and
    tag ``Study.biomarker_family``. Skips (with a log) any NCT missing a
    snapshot or a version that cannot be dated.
    """
    digest = hashlib.sha256()

    for spec in sorted(worklist, key=lambda s: s.nct_id):
        body = _load_snapshot(snapshot_dir, spec.nct_id)
        if body is None:
            continue

        records = _reconstruct_records(spec.nct_id, body)
        if not records:
            _LOGGER.warning("no versions reconstructed for %s — skipping", spec.nct_id)
            continue

        # Map each version; carry its dated record alongside.
        dated: list[tuple[CtGovRecord, CanonicalTrialObject, date]] = []
        for record in records:
            submitted = _submitted_date_for(record)
            if submitted is None:
                _LOGGER.warning(
                    "no submittedDate for %s v%s — skipping version",
                    spec.nct_id,
                    record.version,
                )
                continue
            cto = real_to_cto(record, biomarker_family=spec.biomarker_family)
            dated.append((record, cto, submitted))

        if not dated:
            continue

        study = _get_or_create_study(session, spec.nct_id, dated[0][1])
        _tag_biomarker_family(session, study, spec.biomarker_family)

        for record, cto, _submitted in dated:
            _persist_version(session, study, record, cto)
            digest.update(f"{spec.nct_id}:{record.version}".encode())

        for (prev_record, prev_cto, _prev_dt), (curr_record, curr_cto, curr_dt) in zip(
            dated, dated[1:], strict=False
        ):
            _persist_amendment(
                session,
                study,
                spec.nct_id,
                prev_cto,
                curr_cto,
                prev_record.version,
                curr_record.version,
                curr_dt,
            )

    # Persist all changes.
    _ = session.execute(select(Study)).scalars().all()
    session.commit()
    return f"corpus-{digest.hexdigest()[:16]}"
