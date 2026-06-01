from __future__ import annotations

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from axentra.corpus.build import build_corpus
from axentra.db.models import (
    EligibilityRow,
    EndpointRow,
    ProvenanceRecord,
    Study,
    StudyAmendment,
    StudyVersion,
    VisitRow,
)
from axentra.ingest.fakes import FakeCtGovClient, FakeHistoryClient


@pytest.mark.integration
def test_build_corpus_populates_all_tables(
    session: Session,
    fake_ctgov: FakeCtGovClient,
    fake_history: FakeHistoryClient,
) -> None:
    snapshot_id = build_corpus(
        ["NCT08000001", "NCT08000002"],
        session,
        fake_ctgov,  # type: ignore[arg-type]
        fake_history,  # type: ignore[arg-type]
    )
    assert isinstance(snapshot_id, str)
    assert snapshot_id

    studies = session.execute(select(Study)).scalars().all()
    assert {s.nct_id for s in studies} == {"NCT08000001", "NCT08000002"}

    onco = session.execute(select(Study).where(Study.nct_id == "NCT08000001")).scalar_one()
    assert onco.therapeutic_area == "oncology"

    versions = (
        session.execute(select(StudyVersion).where(StudyVersion.study_id == onco.id))
        .scalars()
        .all()
    )
    assert {v.version_label for v in versions} == {"1", "2"}
    for v in versions:
        assert v.provenance_id is not None
        assert isinstance(v.cto_json, dict)
        # Bitemporal "open" row must be well-defined.
        assert v.valid_from is not None
        assert v.system_from is not None
        assert v.valid_to is None
        assert v.system_to is None

    elig = session.execute(select(EligibilityRow)).scalars().all()
    assert len(elig) >= 6
    assert all(row.provenance_id is not None for row in elig)

    eps = session.execute(select(EndpointRow)).scalars().all()
    assert all(row.provenance_id is not None for row in eps)

    visits = session.execute(select(VisitRow)).scalars().all()
    assert all(row.provenance_id is not None for row in visits)

    provs = session.execute(select(ProvenanceRecord)).scalars().all()
    assert len(provs) >= 1
    assert all(p.tenant_id == "public" for p in provs)


@pytest.mark.integration
def test_amendment_uses_version_labels(
    session: Session,
    fake_ctgov: FakeCtGovClient,
    fake_history: FakeHistoryClient,
) -> None:
    build_corpus(
        ["NCT08000001"],
        session,
        fake_ctgov,  # type: ignore[arg-type]
        fake_history,  # type: ignore[arg-type]
    )
    amendments = session.execute(select(StudyAmendment)).scalars().all()
    assert len(amendments) == 1
    amd = amendments[0]
    assert amd.from_version == "1"
    assert amd.to_version == "2"
    assert amd.nct_id == "NCT08000001"
    assert amd.provenance_id is not None
    assert isinstance(amd.changed_fields, list)
    assert amd.category in {
        "ELIGIBILITY",
        "ENDPOINT",
        "SOA",
        "ARMS",
        "STATS",
        "ADMINISTRATIVE",
        "OTHER",
    }


@pytest.mark.integration
def test_build_corpus_is_idempotent(
    session: Session,
    fake_ctgov: FakeCtGovClient,
    fake_history: FakeHistoryClient,
) -> None:
    snap1 = build_corpus(
        ["NCT08000001", "NCT08000002"],
        session,
        fake_ctgov,  # type: ignore[arg-type]
        fake_history,  # type: ignore[arg-type]
    )
    studies_after_first = session.execute(select(Study)).scalars().all()
    versions_after_first = session.execute(select(StudyVersion)).scalars().all()
    amendments_after_first = session.execute(select(StudyAmendment)).scalars().all()
    elig_after_first = session.execute(select(EligibilityRow)).scalars().all()
    provs_after_first = session.execute(select(ProvenanceRecord)).scalars().all()

    snap2 = build_corpus(
        ["NCT08000001", "NCT08000002"],
        session,
        fake_ctgov,  # type: ignore[arg-type]
        fake_history,  # type: ignore[arg-type]
    )

    assert snap1 == snap2
    assert len(session.execute(select(Study)).scalars().all()) == len(studies_after_first)
    assert len(session.execute(select(StudyVersion)).scalars().all()) == len(versions_after_first)
    assert len(session.execute(select(StudyAmendment)).scalars().all()) == len(
        amendments_after_first
    )
    assert len(session.execute(select(EligibilityRow)).scalars().all()) == len(elig_after_first)
    assert len(session.execute(select(ProvenanceRecord)).scalars().all()) == len(provs_after_first)


@pytest.mark.integration
def test_both_slices_present(
    session: Session,
    fake_ctgov: FakeCtGovClient,
    fake_history: FakeHistoryClient,
) -> None:
    build_corpus(
        ["NCT08000001", "NCT08000002"],
        session,
        fake_ctgov,  # type: ignore[arg-type]
        fake_history,  # type: ignore[arg-type]
    )
    areas = {s.therapeutic_area for s in session.execute(select(Study)).scalars().all()}
    assert areas == {"oncology", "immunology"}
