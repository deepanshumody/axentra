"""Integration test: run_gonogo over 2 fake snapshots across 2 biomarker families.

OFFLINE path (R10): a FakeEmbedder is injected; we assert STRUCTURE (per-family
rows are produced + the markdown has the required sections), NOT a precision
value.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from axentra.comparator.embeddings import FakeEmbedder
from axentra.ingest.cohort import NctSpec
from axentra.phase2_probe import render_gonogo_md, run_gonogo


def _two_version_snapshot(nct_id: str, condition: str) -> dict[str, object]:
    """A minimal REAL-shaped CT.gov history body: 2 versions with submittedDate (R9).

    The two versions differ in eligibility criteria so ``diff_versions`` emits a
    substantial amendment that falls inside the test window.
    """

    def _version(
        version_label: str,
        submitted: str,
        eligibility: str,
    ) -> dict[str, object]:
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

    v1_elig = f"Inclusion Criteria:\n* Histologically confirmed {condition}\n* ECOG <= 1\n"
    # Version 2 tightens eligibility -> a substantial diff inside the test window.
    v2_elig = (
        f"Inclusion Criteria:\n* Histologically confirmed {condition}\n"
        "* ECOG <= 2\n* Adequate organ function\n"
    )

    return {
        "studyVersions": [
            _version("1", "2022-01-15", v1_elig),
            _version("2", "2023-06-01", v2_elig),
        ]
    }


@pytest.mark.integration
def test_run_gonogo_produces_per_family_rows(session: Session, tmp_path: Path) -> None:
    snapshot_dir = tmp_path / "raw"
    snapshot_dir.mkdir()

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

    summary = run_gonogo(
        session,
        str(snapshot_dir),
        worklist,
        train_cutoff=date(2023, 2, 1),
        test_window=(date(2023, 1, 1), date(2024, 1, 1)),
        label_kappa=0.72,
        embedder=FakeEmbedder(),  # OFFLINE: structure-only assertions (R10).
    )

    # STRUCTURE assertions (R10): both per-family slices are EVALUATED; no
    # precision assertion. ``rows`` carries only KILL-passing cells, so with a
    # tiny FakeEmbedder corpus a family typically surfaces in ``abstained`` --
    # assert over the union of evaluated cells, which is the honest structural
    # invariant (per-(category, family) rows were produced).
    evaluated_families = {row.slice for row in summary.rows} | {
        family for _category, family in summary.abstained
    }
    assert "EGFR_ALK_NSCLC" in evaluated_families
    assert "HER2" in evaluated_families
    # m_total is every evaluated (category, family) cell = passing rows + abstained.
    assert summary.m_total == len(summary.rows) + len(summary.abstained)
    assert summary.m_total > 0
    assert summary.label_kappa == 0.72

    md = render_gonogo_md(summary)
    assert "# Phase 2 GO/NO-GO Report" in md
    assert "## Per-family backtest" in md
    # Both families appear in the rendered report (per-family table or abstained).
    assert "EGFR_ALK_NSCLC" in md
    assert "HER2" in md
