from pathlib import Path

from axentra.ingest.cohort import NctSpec
from axentra.ingest.scrape_ledger import ScrapeLedger


def _worklist() -> list[NctSpec]:
    return [
        NctSpec(nct_id="NCT00000001", biomarker_family="HER2"),
        NctSpec(nct_id="NCT00000002", biomarker_family="HER2"),
        NctSpec(nct_id="NCT00000003", biomarker_family="PD_L1_IO"),
    ]


def test_mark_done_sets_is_done(tmp_path: Path) -> None:
    ledger = ScrapeLedger(str(tmp_path / "ledger.sqlite"))
    assert ledger.is_done("NCT00000001") is False
    ledger.mark_pending("NCT00000001")
    assert ledger.is_done("NCT00000001") is False
    ledger.mark_done("NCT00000001", str(tmp_path / "NCT00000001.json"))
    assert ledger.is_done("NCT00000001") is True


def test_mark_failed_does_not_count_as_done(tmp_path: Path) -> None:
    ledger = ScrapeLedger(str(tmp_path / "ledger.sqlite"))
    ledger.mark_failed("NCT00000002", "429 after retries")
    assert ledger.is_done("NCT00000002") is False


def test_pending_skips_done_for_idempotent_resume(tmp_path: Path) -> None:
    db_path = str(tmp_path / "ledger.sqlite")
    ledger = ScrapeLedger(db_path)
    worklist = _worklist()

    # Nothing done yet -> all pending.
    assert [s.nct_id for s in ledger.pending(worklist)] == [
        "NCT00000001",
        "NCT00000002",
        "NCT00000003",
    ]

    ledger.mark_done("NCT00000001", str(tmp_path / "NCT00000001.json"))
    ledger.mark_failed("NCT00000003", "boom")

    # Done is skipped; failed is retried (still pending).
    assert [s.nct_id for s in ledger.pending(worklist)] == [
        "NCT00000002",
        "NCT00000003",
    ]


def test_ledger_persists_across_reopen(tmp_path: Path) -> None:
    db_path = str(tmp_path / "ledger.sqlite")
    ScrapeLedger(db_path).mark_done("NCT00000001", str(tmp_path / "NCT00000001.json"))

    # Reopen the same file: state survives.
    reopened = ScrapeLedger(db_path)
    assert reopened.is_done("NCT00000001") is True
    assert [s.nct_id for s in reopened.pending(_worklist())] == [
        "NCT00000002",
        "NCT00000003",
    ]


def test_mark_done_is_idempotent_upsert(tmp_path: Path) -> None:
    db_path = str(tmp_path / "ledger.sqlite")
    ledger = ScrapeLedger(db_path)
    ledger.mark_pending("NCT00000001")
    ledger.mark_done("NCT00000001", "/snap/a.json")
    ledger.mark_done("NCT00000001", "/snap/b.json")  # re-mark must not raise
    assert ledger.is_done("NCT00000001") is True
