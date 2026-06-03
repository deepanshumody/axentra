"""CLI tests for the Phase-2 commands (Typer CliRunner; exit-0 + STDOUT JSON).

The probe/corpus CLIs normally rebuild the worklist from the live CT.gov search
API; these hermetic tests monkeypatch ``cli._resolve_worklist`` (no network) and
``cli.make_sessionmaker`` (bind to the throwaway test DB) so the command bodies
-- JSON serialization, persistence, report writing, the R11 persisted-count, and
the error-JSON contract -- are exercised offline against fake snapshots.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy.orm import Session, sessionmaker
from typer.testing import CliRunner

from axentra import cli
from axentra.comparator.embeddings import FakeEmbedder
from axentra.ingest.cohort import NctSpec

runner = CliRunner()


def _two_version_snapshot(nct_id: str, condition: str) -> dict[str, object]:
    """Minimal REAL-shaped CT.gov history body: 2 dated versions, eligibility diff."""

    def _version(version_label: str, submitted: str, eligibility: str) -> dict[str, object]:
        return {
            "version": version_label,
            "submittedDate": submitted,
            "study": {
                "protocolSection": {
                    "identificationModule": {"nctId": nct_id},
                    "statusModule": {
                        "studyFirstSubmitDate": "2022-01-15",
                        "lastUpdateSubmitDate": submitted,
                    },
                    "conditionsModule": {"conditions": [condition]},
                    "designModule": {"phases": ["PHASE3"]},
                    "sponsorCollaboratorsModule": {
                        "leadSponsor": {"name": "Acme Onc", "class": "INDUSTRY"}
                    },
                    "eligibilityModule": {"eligibilityCriteria": eligibility},
                    "outcomesModule": {
                        "primaryOutcomes": [
                            {"measure": "Overall Survival", "description": "OS at 24 months"}
                        ]
                    },
                    "armsInterventionsModule": {
                        "armGroups": [{"label": "Experimental", "type": "EXPERIMENTAL"}]
                    },
                }
            },
        }

    v1 = f"Inclusion Criteria:\n* Histologically confirmed {condition}\n* ECOG <= 1\n"
    v2 = (
        f"Inclusion Criteria:\n* Histologically confirmed {condition}\n"
        "* ECOG <= 2\n* Adequate organ function\n"
    )
    return {
        "studyVersions": [
            _version("1", "2022-01-15", v1),
            _version("2", "2023-06-01", v2),
        ]
    }


def _write_snapshots(snapshot_dir: Path) -> list[NctSpec]:
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    worklist = [
        NctSpec(nct_id="NCT00000001", biomarker_family="EGFR_ALK_NSCLC"),
        NctSpec(nct_id="NCT00000002", biomarker_family="HER2"),
    ]
    (snapshot_dir / "NCT00000001.json").write_text(
        json.dumps(_two_version_snapshot("NCT00000001", "EGFR-mutant non-small cell lung cancer")),
        encoding="utf-8",
    )
    (snapshot_dir / "NCT00000002.json").write_text(
        json.dumps(_two_version_snapshot("NCT00000002", "HER2-positive breast cancer")),
        encoding="utf-8",
    )
    return worklist


# ---------------------------------------------------------------------------
# Error-JSON contract (no DB, no network): missing-dir / failed worklist build.
# ---------------------------------------------------------------------------


def test_build_real_corpus_cli_error_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failure in worklist resolution surfaces as STDOUT JSON, exit 0 (never stderr)."""

    def _boom(_snapshot_dir: str) -> list[NctSpec]:
        raise RuntimeError("network unavailable")

    monkeypatch.setattr(cli, "_resolve_worklist", _boom)
    result = runner.invoke(cli.app, ["build-real-corpus", "--snapshot-dir", "/no/such/dir"])
    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["status"] == "error"
    assert "network unavailable" in payload["error"]


def test_phase2_probe_cli_error_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """phase2-probe surfaces resolution failures as STDOUT JSON, exit 0."""

    def _boom(_snapshot_dir: str) -> list[NctSpec]:
        raise RuntimeError("worklist build failed")

    monkeypatch.setattr(cli, "_resolve_worklist", _boom)
    result = runner.invoke(
        cli.app,
        ["phase2-probe", "--as-of", "2023-02-01", "--snapshot-dir", "/no/such/dir"],
    )
    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["status"] == "error"
    assert "worklist build failed" in payload["error"]


def test_scrape_cli_error_contract(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """scrape surfaces a worklist-build failure as STDOUT JSON, exit 0 (R3 path)."""

    async def _boom(*_args: object, **_kwargs: object) -> list[NctSpec]:
        raise RuntimeError("search api down")

    monkeypatch.setattr("axentra.ingest.cohort.build_worklist", _boom)
    result = runner.invoke(
        cli.app, ["scrape", "--snapshot-dir", str(tmp_path / "raw"), "--max-rpm", "10"]
    )
    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["status"] == "error"
    assert "search api down" in payload["error"]


# ---------------------------------------------------------------------------
# Happy path against fake snapshots (integration: real throwaway test DB).
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_build_real_corpus_cli_persists_studies(
    session: Session, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot_dir = tmp_path / "raw"
    worklist = _write_snapshots(snapshot_dir)

    monkeypatch.setattr(cli, "_resolve_worklist", lambda _d: worklist)
    monkeypatch.setattr(
        cli, "make_sessionmaker", lambda _s=None: sessionmaker(bind=session.get_bind())
    )

    result = runner.invoke(cli.app, ["build-real-corpus", "--snapshot-dir", str(snapshot_dir)])
    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["status"] == "ok"
    assert payload["corpus_snapshot_id"].startswith("corpus-")
    # R11: n_studies is the count of Study rows ACTUALLY persisted (2 snapshots).
    assert payload["n_studies"] == 2


@pytest.mark.integration
def test_phase2_probe_cli_writes_report_and_json(
    session: Session, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot_dir = tmp_path / "raw"
    worklist = _write_snapshots(snapshot_dir)

    monkeypatch.setattr(cli, "_resolve_worklist", lambda _d: worklist)
    monkeypatch.setattr(
        cli, "make_sessionmaker", lambda _s=None: sessionmaker(bind=session.get_bind())
    )
    # OFFLINE embedder (R10): keep the probe hermetic -- no Bedrock. The command
    # imports select_embedder lazily, so patch it at its source module.
    monkeypatch.setattr("axentra.comparator.embeddings.select_embedder", lambda _s: FakeEmbedder())
    # Run from a temp CWD so docs/phase2/GONOGO_REPORT.md lands under tmp_path.
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(
        cli.app,
        [
            "phase2-probe",
            "--as-of",
            "2023-02-01",
            "--snapshot-dir",
            str(snapshot_dir),
            "--label-kappa",
            "0.72",
        ],
    )
    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["status"] == "ok"
    assert "k_shown" in payload
    assert "m_total" in payload
    assert isinstance(payload["rows"], list)
    # The committed report artifact is written under docs/phase2/.
    written = Path("docs/phase2/GONOGO_REPORT.md")
    assert written.exists()
    md = written.read_text(encoding="utf-8")
    assert "# Phase 2 GO/NO-GO Report" in md
