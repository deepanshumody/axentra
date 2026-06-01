from datetime import date, datetime

import pytest
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from axentra.db.models import (
    EligibilityRow,
    ProvenanceRecord,
    Study,
    StudyVersion,
)


def _make_provenance(session: Session) -> ProvenanceRecord:
    prov = ProvenanceRecord(
        source_system="ctgov",
        source_doc_id="NCT00000001",
        source_version="1",
        passage_locator="protocolSection/eligibility/0",
        extractor="ctgov_v2",
        extractor_version="0.1.0",
        confidence=0.9,
        approval_status="UNREVIEWED",
    )
    session.add(prov)
    session.flush()
    return prov


@pytest.mark.integration
def test_provenance_id_not_null_enforced(session: Session) -> None:
    study = Study(
        nct_id="NCT00000010",
        sponsor_name="Acme",
        sponsor_class="INDUSTRY",
        indication_text="NSCLC",
        indication_mesh_id="D002289",
        therapeutic_area="oncology",
    )
    session.add(study)
    session.flush()
    prov = _make_provenance(session)
    sv = StudyVersion(
        study_id=study.id,
        version_label="1",
        phase="PHASE_2",
        design_date=date(2021, 1, 1),
        cto_json={"nct_id": "NCT00000010"},
        provenance_id=prov.id,
        valid_from=date(2021, 1, 1),
        valid_to=None,
        system_from=datetime(2021, 1, 1, 0, 0, 0),
        system_to=None,
    )
    session.add(sv)
    session.flush()
    # EligibilityRow without provenance_id must violate NOT NULL.
    bad = EligibilityRow(
        study_version_id=sv.id,
        text="Age >= 18",
        is_inclusion=True,
        structured=None,
        provenance_id=None,  # type: ignore[arg-type]
    )
    session.add(bad)
    with pytest.raises(IntegrityError):
        session.flush()
    session.rollback()


@pytest.mark.integration
def test_round_trip_study_version_eligibility(session: Session) -> None:
    study = Study(
        nct_id="NCT00000011",
        sponsor_name="Acme Oncology",
        sponsor_class="INDUSTRY",
        indication_text="Non-small cell lung cancer",
        indication_mesh_id="D002289",
        therapeutic_area="oncology",
    )
    session.add(study)
    session.flush()
    prov = _make_provenance(session)
    sv = StudyVersion(
        study_id=study.id,
        version_label="2",
        phase="PHASE_2",
        design_date=date(2021, 6, 1),
        cto_json={"nct_id": "NCT00000011", "therapeutic_area": "oncology"},
        provenance_id=prov.id,
        valid_from=date(2021, 6, 1),
        valid_to=None,
        system_from=datetime(2021, 6, 1, 0, 0, 0),
        system_to=None,
    )
    session.add(sv)
    session.flush()
    elig = EligibilityRow(
        study_version_id=sv.id,
        text="ECOG 0-1",
        is_inclusion=True,
        structured={"ecog_max": 1},
        provenance_id=prov.id,
    )
    session.add(elig)
    session.commit()

    fetched = session.get(Study, study.id)
    assert fetched is not None
    assert fetched.nct_id == "NCT00000011"
    assert fetched.tenant_id == "public"
    assert fetched.consent_flag is False

    fetched_sv = session.get(StudyVersion, sv.id)
    assert fetched_sv is not None
    assert fetched_sv.cto_json["therapeutic_area"] == "oncology"
    assert fetched_sv.version_label == "2"

    fetched_elig = session.get(EligibilityRow, elig.id)
    assert fetched_elig is not None
    assert fetched_elig.structured == {"ecog_max": 1}
    assert fetched_elig.provenance_id == prov.id


@pytest.mark.integration
def test_evidence_table_is_singular(session: Session) -> None:
    # R15: the evidence table is 'evidence_row' (singular) everywhere.
    insp = inspect(session.get_bind())
    tables = set(insp.get_table_names())
    assert "evidence_row" in tables
    # Raw SQL referencing the singular name must work.
    session.execute(text("SELECT count(*) FROM evidence_row"))


@pytest.mark.integration
def test_alembic_autogenerate_empty_diff(postgresql: object) -> None:
    """The 0001 migration must match the ORM (autogenerate yields no ops).

    Uses the noproc postgresql fixture for a fresh test db.
    """
    from alembic import command
    from alembic.autogenerate import compare_metadata
    from alembic.config import Config
    from alembic.migration import MigrationContext
    from sqlalchemy import create_engine

    from axentra.db.models import Base

    info = postgresql.info  # type: ignore[union-attr]
    db_url = (
        f"postgresql+psycopg://{info.user}:{info.password}@{info.host}:{info.port}/{info.dbname}"
    )

    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", db_url)

    engine = create_engine(db_url)
    with engine.begin() as conn:
        conn.exec_driver_sql("CREATE EXTENSION IF NOT EXISTS vector")
        cfg.attributes["connection"] = conn
        command.upgrade(cfg, "head")
        mc = MigrationContext.configure(
            conn,
            opts={"compare_type": True, "include_object": _include_object},
        )
        diff = compare_metadata(mc, Base.metadata)
    engine.dispose()
    assert diff == [], f"Non-empty autogenerate diff: {diff}"


def _include_object(
    obj: object, name: str | None, type_: str, reflected: bool, compare_to: object
) -> bool:
    # The pgvector 'vector' column type is hand-written in the migration; exclude
    # the comparator_vectors table from autogenerate comparison.
    if type_ == "table" and name == "comparator_vectors":
        return False
    return True
