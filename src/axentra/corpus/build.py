"""Corpus build flow: ingest -> diff -> classify -> UPSERT to the ORM.

A PLAIN function (NO Prefect ``@flow``/``@task`` — orchestration is deferred to
Phase 3; a live ``Session`` is not a serializable Prefect param, R3). For each
NCT id it fetches the latest study and the full version history, maps each
version to a :class:`CanonicalTrialObject`, diffs consecutive versions into
amendments, classifies each amendment, and idempotently upserts Studies,
StudyVersions (with bitemporal open rows), StudyAmendments, and the clinical
rows (eligibility/endpoint/visit) — each carrying a ProvenanceRecord.

Re-running with the same inputs is a no-op: rows are keyed on natural keys
(``nct_id`` for Study; ``study_id``+``version_label`` for StudyVersion;
``study_id``+``from_version``+``to_version`` for StudyAmendment) and the returned
``corpus_snapshot_id`` is deterministic.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Coroutine
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING

from sqlalchemy import select
from sqlalchemy.orm import Session

from axentra.cto.schema import CanonicalTrialObject
from axentra.db.models import (
    EligibilityRow,
    EndpointRow,
    ProvenanceRecord,
    Study,
    StudyAmendment,
    StudyVersion,
    VisitRow,
)
from axentra.ingest.change_type import classify_change
from axentra.ingest.ctgov import CtGovRecord, to_cto
from axentra.ingest.diff import diff_versions

if TYPE_CHECKING:
    from axentra.ingest.ctgov import CtGovClient
    from axentra.ingest.history import HistoryClient


def _run_sync[T](coro: Coroutine[object, object, T]) -> T:
    """Drive an async coroutine to completion at the top level.

    The CT.gov / History clients (and their fakes) expose ``async`` methods;
    this is the single place the corpus build steps into the event loop.
    """
    return asyncio.run(coro)


def _utc_now_naive() -> datetime:
    """A naive UTC timestamp for the naive ``DateTime`` columns (appendix #12)."""
    return datetime.now(UTC).replace(tzinfo=None)


def _new_provenance(version: str) -> ProvenanceRecord:
    return ProvenanceRecord(
        tenant_id="public",
        consent_flag=False,
        source_system="ctgov",
        source_doc_id=version,
        source_version=version,
        passage_locator=None,
        extractor="ctgov.to_cto",
        extractor_version="1.0.0",
        confidence=1.0,
        approval_status="UNREVIEWED",
    )


def _cto_to_json(cto: CanonicalTrialObject) -> dict[str, object]:
    return cto.model_dump(mode="json")


def _submitted_date(raw: dict[str, object]) -> date:
    # Prefer camelCase key injected by the real HistoryClient; fall back to
    # snake_case key used by fakes / legacy fixtures.
    value = raw.get("submittedDate")
    if value is None:
        value = raw.get("submitted_date")
    if isinstance(value, str):
        return date.fromisoformat(value)
    raise ValueError(f"missing submittedDate/submitted_date in raw record: {raw.get('nct_id')!r}")


def _persist_version(
    session: Session,
    study: Study,
    record: CtGovRecord,
    cto: CanonicalTrialObject,
) -> StudyVersion:
    """Idempotently upsert a StudyVersion plus its clinical rows."""
    existing = session.execute(
        select(StudyVersion).where(
            StudyVersion.study_id == study.id,
            StudyVersion.version_label == record.version,
        )
    ).scalar_one_or_none()
    if existing is not None:
        return existing

    prov = _new_provenance(record.version)
    session.add(prov)
    session.flush()

    # Bitemporal "open" row: valid from the design date (fall back to the
    # submitted date) and the system time it entered the store; both upper
    # bounds left open (None).
    valid_from = cto.design_date or _submitted_date(record.raw)
    version = StudyVersion(
        tenant_id="public",
        consent_flag=False,
        study_id=study.id,
        version_label=record.version,
        phase=cto.phase.value,
        design_date=cto.design_date,
        cto_json=_cto_to_json(cto),
        provenance_id=prov.id,
        valid_from=valid_from,
        valid_to=None,
        system_from=_utc_now_naive(),
        system_to=None,
    )
    session.add(version)
    session.flush()

    for crit in cto.eligibility:
        session.add(
            EligibilityRow(
                tenant_id="public",
                consent_flag=False,
                study_version_id=version.id,
                text=crit.text,
                is_inclusion=crit.is_inclusion,
                structured=crit.structured,
                provenance_id=prov.id,
            )
        )
    for ep in cto.endpoints:
        session.add(
            EndpointRow(
                tenant_id="public",
                consent_flag=False,
                study_version_id=version.id,
                name=ep.name,
                kind=ep.kind,
                is_primary=ep.is_primary,
                provenance_id=prov.id,
            )
        )
    for visit in cto.soa.visits:
        session.add(
            VisitRow(
                tenant_id="public",
                consent_flag=False,
                study_version_id=version.id,
                name=visit.name,
                day=visit.day,
                window_days=visit.window_days,
                provenance_id=prov.id,
            )
        )
    session.flush()
    return version


def _persist_amendment(
    session: Session,
    study: Study,
    nct_id: str,
    prev_cto: CanonicalTrialObject,
    curr_cto: CanonicalTrialObject,
    prev_version: str,
    curr_version: str,
    submitted: date,
) -> None:
    existing = session.execute(
        select(StudyAmendment).where(
            StudyAmendment.study_id == study.id,
            StudyAmendment.from_version == prev_version,
            StudyAmendment.to_version == curr_version,
        )
    ).scalar_one_or_none()
    if existing is not None:
        return

    event = diff_versions(prev_cto, curr_cto, prev_version, curr_version, submitted)
    category, is_substantial = classify_change(event)

    prov = _new_provenance(curr_version)
    session.add(prov)
    session.flush()

    session.add(
        StudyAmendment(
            tenant_id="public",
            consent_flag=False,
            study_id=study.id,
            nct_id=nct_id,
            from_version=event.from_version,
            to_version=event.to_version,
            submitted_date=event.submitted_date,
            changed_fields=list(event.changed_fields),
            category=category.value,
            is_substantial=is_substantial,
            provenance_id=prov.id,
        )
    )
    session.flush()


def _get_or_create_study(
    session: Session,
    nct_id: str,
    cto: CanonicalTrialObject,
) -> Study:
    existing = session.execute(select(Study).where(Study.nct_id == nct_id)).scalar_one_or_none()
    if existing is not None:
        # Study-level fields (sponsor/indication/therapeutic_area) are write-once:
        # they are NOT updated on re-ingest — idempotent by design.
        return existing

    study = Study(
        tenant_id="public",
        consent_flag=False,
        nct_id=nct_id,
        sponsor_name=cto.sponsor.name,
        sponsor_class=cto.sponsor.sponsor_class,
        indication_text=cto.indication.text,
        indication_mesh_id=cto.indication.mesh_id,
        therapeutic_area=cto.therapeutic_area,
    )
    session.add(study)
    session.flush()
    return study


def build_corpus(
    nct_ids: list[str],
    session: Session,
    ctgov: CtGovClient,
    history: HistoryClient,
) -> str:
    """Build a corpus snapshot, upserting Studies, versions, amendments, rows.

    Idempotent: re-running with the same inputs returns the same deterministic
    ``corpus_snapshot_id`` and creates no duplicate rows.
    """
    digest = hashlib.sha256()
    for nct_id in sorted(nct_ids):
        latest_record = _run_sync(ctgov.fetch_study(nct_id))
        if not isinstance(latest_record, CtGovRecord):
            raise TypeError(f"expected CtGovRecord, got {type(latest_record)!r}")
        latest_cto = to_cto(latest_record)

        study = _get_or_create_study(session, nct_id, latest_cto)

        version_records = _run_sync(history.fetch_versions(nct_id))
        if not isinstance(version_records, list):
            raise TypeError(f"expected list of CtGovRecord, got {type(version_records)!r}")

        ctos: list[tuple[CtGovRecord, CanonicalTrialObject]] = []
        for record in version_records:
            if not isinstance(record, CtGovRecord):
                raise TypeError(f"expected CtGovRecord, got {type(record)!r}")
            cto = to_cto(record)
            _persist_version(session, study, record, cto)
            ctos.append((record, cto))
            digest.update(f"{nct_id}:{record.version}".encode())

        for (prev_record, prev_cto), (curr_record, curr_cto) in zip(ctos, ctos[1:], strict=False):
            submitted = _submitted_date(curr_record.raw)
            _persist_amendment(
                session,
                study,
                nct_id,
                prev_cto,
                curr_cto,
                prev_record.version,
                curr_record.version,
                submitted,
            )

    session.commit()
    return f"corpus-{digest.hexdigest()[:16]}"
