from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from axentra.corpus.build_real import build_real_corpus
from axentra.db.models import Study, StudyAmendment, StudyVersion
from axentra.ingest.cohort import NctSpec

# Two REAL-shape history snapshots: each is a {"studyVersions": [...]} body
# exactly as the internal history endpoint returns and as
# HistoryClient._reconstruct parses it. Two versions per NCT so a diff exists.
# R9: the per-version date key is "submittedDate".


def _version(version: str, submitted: str, conditions: list[str], elig: str) -> dict[str, object]:
    return {
        "version": version,
        "submittedDate": submitted,
        "study": {
            "protocolSection": {
                "identificationModule": {"nctId": "PLACEHOLDER", "briefTitle": "T"},
                "statusModule": {"studyFirstSubmitDate": submitted},
                "sponsorCollaboratorsModule": {"leadSponsor": {"name": "S", "class": "INDUSTRY"}},
                "conditionsModule": {"conditions": conditions, "keywords": conditions},
                "designModule": {
                    "phases": ["PHASE2"],
                    "designInfo": {"allocation": "NON_RANDOMIZED"},
                    "enrollmentInfo": {"count": 50},
                },
                "armsInterventionsModule": {
                    "armGroups": [{"label": "Arm A", "type": "EXPERIMENTAL"}]
                },
                "outcomesModule": {
                    "primaryOutcomes": [{"measure": "ORR", "description": "Response rate."}]
                },
                "eligibilityModule": {"eligibilityCriteria": elig},
            }
        },
    }


def _write_snapshot(snapshot_dir: Path, nct: str, body: dict[str, object]) -> None:
    # Stamp the real nctId into the identification module of every version.
    versions = body["studyVersions"]
    assert isinstance(versions, list)
    for v in versions:
        v["study"]["protocolSection"]["identificationModule"]["nctId"] = nct
    (snapshot_dir / f"{nct}.json").write_text(json.dumps(body), encoding="utf-8")


def _seed_snapshots(snapshot_dir: Path) -> list[NctSpec]:
    egfr = {
        "studyVersions": [
            _version("1", "2020-01-10", ["EGFR NSCLC"], "Inclusion Criteria:\n* Age >= 18"),
            _version(
                "2",
                "2020-09-01",
                ["EGFR NSCLC"],
                "Inclusion Criteria:\n* Age >= 18\n* ECOG 0-1",
            ),
        ]
    }
    her2 = {
        "studyVersions": [
            _version("1", "2021-02-15", ["HER2 Breast Cancer"], "Inclusion Criteria:\n* Female"),
            _version(
                "2",
                "2021-11-20",
                ["HER2 Breast Cancer"],
                "Inclusion Criteria:\n* Female\nExclusion Criteria:\n* Pregnancy",
            ),
        ]
    }
    _write_snapshot(snapshot_dir, "NCT04000010", egfr)
    _write_snapshot(snapshot_dir, "NCT04000020", her2)
    return [
        NctSpec(nct_id="NCT04000010", biomarker_family="EGFR_ALK_NSCLC"),
        NctSpec(nct_id="NCT04000020", biomarker_family="HER2"),
    ]


def _add_biomarker_family_column(session: Session) -> None:
    # Task 11's migration adds this column; create it in-test so this test is
    # self-contained and order-independent.
    session.execute(
        text("ALTER TABLE study ADD COLUMN IF NOT EXISTS biomarker_family VARCHAR NULL")
    )
    session.commit()


@pytest.mark.integration
def test_build_real_corpus_persists_and_tags_family(session: Session, tmp_path: Path) -> None:
    _add_biomarker_family_column(session)
    worklist = _seed_snapshots(tmp_path)

    snapshot_id = build_real_corpus(worklist, session, str(tmp_path))
    assert isinstance(snapshot_id, str)
    assert snapshot_id.startswith("corpus-")

    studies = session.execute(select(Study)).scalars().all()
    assert {s.nct_id for s in studies} == {"NCT04000010", "NCT04000020"}
    assert all(s.therapeutic_area == "oncology" for s in studies)

    # biomarker_family tagged per the worklist.
    fam = dict(session.execute(text("SELECT nct_id, biomarker_family FROM study")).all())
    assert fam["NCT04000010"] == "EGFR_ALK_NSCLC"
    assert fam["NCT04000020"] == "HER2"

    # Two versions per study.
    versions = session.execute(select(StudyVersion)).scalars().all()
    assert len(versions) == 4

    # One amendment per study (v1 -> v2), with version labels.
    amendments = session.execute(select(StudyAmendment)).scalars().all()
    assert len(amendments) == 2
    for amd in amendments:
        assert amd.from_version == "1"
        assert amd.to_version == "2"
        assert "eligibility" in amd.changed_fields
        assert amd.category in {"ELIGIBILITY", "ENDPOINT", "SOA", "ARMS", "STATS", "OTHER"}


@pytest.mark.integration
def test_build_real_corpus_is_idempotent(session: Session, tmp_path: Path) -> None:
    _add_biomarker_family_column(session)
    worklist = _seed_snapshots(tmp_path)

    snap1 = build_real_corpus(worklist, session, str(tmp_path))
    n_studies_1 = len(session.execute(select(Study)).scalars().all())
    n_versions_1 = len(session.execute(select(StudyVersion)).scalars().all())
    n_amend_1 = len(session.execute(select(StudyAmendment)).scalars().all())

    snap2 = build_real_corpus(worklist, session, str(tmp_path))

    assert snap1 == snap2
    assert len(session.execute(select(Study)).scalars().all()) == n_studies_1
    assert len(session.execute(select(StudyVersion)).scalars().all()) == n_versions_1
    assert len(session.execute(select(StudyAmendment)).scalars().all()) == n_amend_1


@pytest.mark.integration
def test_build_real_corpus_skips_missing_snapshot(session: Session, tmp_path: Path) -> None:
    _add_biomarker_family_column(session)
    worklist = _seed_snapshots(tmp_path)
    worklist.append(NctSpec(nct_id="NCT09999998", biomarker_family="HER2"))  # no snapshot file

    snapshot_id = build_real_corpus(worklist, session, str(tmp_path))
    assert snapshot_id.startswith("corpus-")
    # The NCT without a snapshot is skipped, not persisted, not crashing.
    studies = {s.nct_id for s in session.execute(select(Study)).scalars().all()}
    assert "NCT09999998" not in studies
    assert studies == {"NCT04000010", "NCT04000020"}
