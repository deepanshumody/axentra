from __future__ import annotations

import json
from pathlib import Path

import pytest

from axentra.ingest.fakes import FakeCtGovClient, FakeHistoryClient

_FIXTURE_DIR = Path(__file__).resolve().parents[2] / "data" / "fixtures"


def _load(name: str) -> dict[str, object]:
    with (_FIXTURE_DIR / name).open(encoding="utf-8") as fh:
        data: dict[str, object] = json.load(fh)
    return data


@pytest.fixture
def corpus_raw() -> dict[str, list[dict[str, object]]]:
    return {
        "NCT08000001": [
            _load("corpus_oncology_v1.json"),
            _load("corpus_oncology_v2.json"),
        ],
        "NCT08000002": [
            _load("corpus_immunology_v1.json"),
            _load("corpus_immunology_v2.json"),
        ],
    }


@pytest.fixture
def fake_ctgov(corpus_raw: dict[str, list[dict[str, object]]]) -> FakeCtGovClient:
    return FakeCtGovClient({nct: versions[-1] for nct, versions in corpus_raw.items()})


@pytest.fixture
def fake_history(corpus_raw: dict[str, list[dict[str, object]]]) -> FakeHistoryClient:
    return FakeHistoryClient(corpus_raw)
