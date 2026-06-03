"""Unit tests for the Stage-0 internal-history probe summarizer.

Hermetic: drives ``parse_probe`` against the committed fixture only. The live
HTTP probe (``probe_nct``/``main``) is exercised by the runbook step, not here.
"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.probe_history import parse_probe

_FIXTURE = Path("data/fixtures/internal_history_response.json")


def _load() -> dict[str, object]:
    payload: dict[str, object] = json.loads(_FIXTURE.read_text())
    return payload


def test_parse_probe_detects_study_versions_array() -> None:
    summary = parse_probe(_load())
    assert summary["has_study_versions"] is True
    assert summary["n_versions"] == 2


def test_parse_probe_reports_first_version_keys_and_date() -> None:
    summary = parse_probe(_load())
    assert summary["first_version_label"] == "1"
    assert summary["first_submitted_date"] == "2021-04-12"
    # The keys of the first version's protocolSection, sorted for stability.
    assert summary["first_version_section_keys"] == [
        "identificationModule",
        "statusModule",
    ]


def test_parse_probe_reports_reconstruct_compatibility() -> None:
    # The probe must confirm the SAME shape HistoryClient._reconstruct parses:
    # a list under "studyVersions", each entry a dict carrying "version",
    # "submittedDate", and a "study" dict.
    summary = parse_probe(_load())
    assert summary["reconstruct_compatible"] is True
    assert summary["n_reconstructed"] == 2


def test_parse_probe_handles_missing_study_versions() -> None:
    summary = parse_probe({"foo": "bar"})
    assert summary["has_study_versions"] is False
    assert summary["n_versions"] == 0
    assert summary["reconstruct_compatible"] is False
    assert summary["n_reconstructed"] == 0
    assert summary["first_version_label"] is None
