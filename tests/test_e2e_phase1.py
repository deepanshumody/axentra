from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
from typer.testing import CliRunner

from axentra.cli import app, build_engine_from_corpus, load_cto_from_synopsis
from axentra.cto.schema import CanonicalTrialObject
from axentra.eval.backtest import temporal_backtest
from axentra.eval.kill_threshold import apply_kill_threshold
from axentra.ingest.fakes import FakeCtGovClient, FakeHistoryClient
from axentra.types import (
    Abstention,
    AmendmentEvent,
    BacktestResult,
    ChangeCategory,
    FlagCandidate,
)

FIXTURES = Path(__file__).parent.parent / "data" / "fixtures"
CORPUS_FILES = [
    FIXTURES / "corpus_oncology_v1.json",
    FIXTURES / "corpus_oncology_v2.json",
    FIXTURES / "corpus_immunology_v1.json",
    FIXTURES / "corpus_immunology_v2.json",
]
DRAFT = FIXTURES / "draft_synopsis.json"

runner = CliRunner()


def _load_raw(path: Path) -> dict[str, object]:
    with path.open(encoding="utf-8") as fh:
        data: dict[str, object] = json.load(fh)
    return data


def test_draft_synopsis_parses_to_populated_cto() -> None:
    cto = load_cto_from_synopsis(DRAFT)
    # Real assertions (R6), never hasattr guards.
    assert isinstance(cto, CanonicalTrialObject)
    assert cto.design.n_arms == 2
    assert cto.therapeutic_area == "oncology"
    assert len(cto.eligibility) >= 3
    assert cto.indication.text == "Advanced Non-Small Cell Lung Cancer"
    assert cto.indication.mesh_id == "D002289"


def test_corpus_fixtures_exist() -> None:
    for path in CORPUS_FILES:
        assert path.exists(), f"missing corpus fixture {path}"


def test_assess_cli_returns_json_status() -> None:
    result = runner.invoke(app, ["assess", str(DRAFT)])
    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["status"] in {"ok", "abstained"}
    assert payload["nct_id"] == "NCT-DRAFT-0001"
    # Outcomes is a list of dicts each tagged flag or abstention.
    assert isinstance(payload["outcomes"], list)
    for outcome in payload["outcomes"]:
        assert outcome["kind"] in {"flag", "abstention"}
        assert outcome["category"] in {
            "ELIGIBILITY_RESTRICTIVENESS",
            "VISIT_WINDOW_AGGRESSIVENESS",
            "ENDPOINT_BIOMARKER_MISMATCH",
            "SOA_BURDEN",
            "UNDERPOWERED_ASSUMPTION",
        }
    # Every flag outcome must carry at least one cited passage (no black-box summaries).
    for outcome in payload["outcomes"]:
        if outcome["kind"] == "flag":
            assert outcome["n_cited_passages"] > 0, (
                f"flag {outcome.get('flag_id')} shipped with zero cited passages"
            )


def test_backtest_cli_returns_json_status() -> None:
    result = runner.invoke(app, ["backtest"])
    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["status"] == "ok"
    assert isinstance(payload["results"], list)
    assert isinstance(payload["passing"], list)
    assert isinstance(payload["disabled"], list)
    # Both slices must appear in the results.
    assert len(payload["results"]) > 0
    result_slices = {r["slice"] for r in payload["results"]}
    assert result_slices >= {"oncology", "immunology"}


@pytest.mark.integration
def test_build_corpus_cli_exits_ok() -> None:
    """build-corpus CLI exits 0 and returns JSON with expected keys."""
    result = runner.invoke(app, ["build-corpus"])
    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["status"] == "ok", f"expected status ok, got: {payload}"
    assert "corpus_snapshot_id" in payload, "missing corpus_snapshot_id"
    assert "n_studies" in payload, "missing n_studies"
    assert "statmodel_path" in payload, "missing statmodel_path"


def test_assess_engine_produces_cited_flags() -> None:
    # The engine must produce a list of FlagCandidate/Abstention, and EVERY
    # FlagCandidate must ship NON-EMPTY cited_passages ("no black-box summaries").
    cto = load_cto_from_synopsis(DRAFT)
    engine = build_engine_from_corpus(CORPUS_FILES, min_support=1)
    outcomes = engine.assess(cto)
    assert isinstance(outcomes, list)
    for outcome in outcomes:
        assert isinstance(outcome, FlagCandidate | Abstention)
    flags = [o for o in outcomes if isinstance(o, FlagCandidate)]
    assert flags, "expected at least one cited FlagCandidate for the oncology draft"
    for flag in flags:
        assert flag.evidence.cited_passages, "a flag must never ship empty cited_passages"


@pytest.mark.integration
def test_e2e_build_corpus_to_assess(session: object) -> None:
    # Build the small fixture corpus into the DB via build_corpus, then assess.
    from axentra.corpus.build import build_corpus

    corpus_raw: dict[str, list[dict[str, object]]] = {
        "NCT08000001": [
            _load_raw(FIXTURES / "corpus_oncology_v1.json"),
            _load_raw(FIXTURES / "corpus_oncology_v2.json"),
        ],
        "NCT08000002": [
            _load_raw(FIXTURES / "corpus_immunology_v1.json"),
            _load_raw(FIXTURES / "corpus_immunology_v2.json"),
        ],
    }
    ctgov = FakeCtGovClient({nct: versions[-1] for nct, versions in corpus_raw.items()})
    history = FakeHistoryClient(corpus_raw)
    snapshot_id = build_corpus(list(corpus_raw), session, ctgov, history)  # type: ignore[arg-type]
    assert snapshot_id.startswith("corpus-")

    cto = load_cto_from_synopsis(DRAFT)
    engine = build_engine_from_corpus(CORPUS_FILES, min_support=1)
    outcomes = engine.assess(cto)
    assert isinstance(outcomes, list)
    for outcome in outcomes:
        assert isinstance(outcome, FlagCandidate | Abstention)
        if isinstance(outcome, FlagCandidate):
            assert outcome.evidence.cited_passages


def test_temporal_backtest_reports_both_slices_e2e() -> None:
    engine = build_engine_from_corpus(CORPUS_FILES, min_support=1)
    onc = load_cto_from_synopsis(FIXTURES / "corpus_oncology_v1.json")
    imm = load_cto_from_synopsis(FIXTURES / "corpus_immunology_v1.json")
    assert onc.therapeutic_area == "oncology"
    assert imm.therapeutic_area == "immunology"

    ground_truth: dict[str, list[AmendmentEvent]] = {
        onc.nct_id or "ONC": [
            AmendmentEvent(
                nct_id=onc.nct_id or "ONC",
                from_version="1",
                to_version="2",
                submitted_date=date(2023, 6, 1),
                changed_fields=["eligibility"],
                category=ChangeCategory.ELIGIBILITY,
                is_substantial=True,
            )
        ],
        imm.nct_id or "IMM": [
            AmendmentEvent(
                nct_id=imm.nct_id or "IMM",
                from_version="1",
                to_version="2",
                submitted_date=date(2023, 6, 1),
                changed_fields=["soa"],
                category=ChangeCategory.SOA,
                is_substantial=True,
            )
        ],
    }
    # train_cutoff >= both v1 design dates (2023-01-15 / 2022-05-10) so neither
    # trial is dropped by the forward-chaining split; the window spans amendments.
    results = temporal_backtest(
        engine,
        [onc, imm],
        ground_truth,
        train_cutoff=date(2023, 2, 1),
        test_window=(date(2023, 1, 1), date(2024, 1, 1)),
    )
    assert all(isinstance(r, BacktestResult) for r in results)
    slices = {r.slice for r in results}
    assert "oncology" in slices
    assert "immunology" in slices
    passing, disabled = apply_kill_threshold(results)
    assert len(passing) + len(disabled) == len(results)
