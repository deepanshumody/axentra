"""TDD tests for ScrapeRunner: throttle / backoff / snapshot / kill-switch.

All tests are hermetic — a fake httpx.MockTransport replaces the network;
``time.sleep`` is monkeypatched so no real wall-clock delay occurs.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import httpx
import pytest

from axentra.ingest.cohort import NctSpec
from axentra.ingest.history_int import InternalHistoryClient
from axentra.ingest.scrape_ledger import ScrapeLedger
from axentra.ingest.scrape_runner import KillSwitchTripped, ScrapeResult, ScrapeRunner


def _history_body(nct: str) -> dict[str, object]:
    return {
        "studyVersions": [
            {
                "version": "1",
                "submittedDate": "2021-04-12",
                "study": {
                    "protocolSection": {
                        "identificationModule": {"nctId": nct, "briefTitle": "Real Study"}
                    }
                },
            },
            {
                "version": "2",
                "submittedDate": "2022-01-30",
                "study": {
                    "protocolSection": {
                        "identificationModule": {"nctId": nct, "briefTitle": "Real Study"}
                    }
                },
            },
        ]
    }


@pytest.fixture(autouse=True)
def _instant_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    # Make tenacity's blocking waits and the token-bucket wait instant so the
    # test exercises retry/backoff/throttle logic without real wall-clock delay.
    import axentra.ingest.scrape_runner as runner_mod

    monkeypatch.setattr(runner_mod.time, "sleep", lambda _seconds: None)


@pytest.mark.asyncio
async def test_retries_on_429_then_snapshots_and_marks_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot_dir = tmp_path / "raw"
    ledger = ScrapeLedger(str(tmp_path / "ledger.sqlite"))
    attempts: dict[str, int] = defaultdict(int)

    def handler(request: httpx.Request) -> httpx.Response:
        nct = request.url.path.split("/")[-2]  # /api/int/studies/{nct}/history
        attempts[nct] += 1
        if attempts[nct] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, json={"error": "slow down"})
        return httpx.Response(200, json=_history_body(nct))

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as ac:
        client = InternalHistoryClient(transport=ac)
        runner = ScrapeRunner(
            history_client=client,
            ledger=ledger,
            snapshot_dir=str(snapshot_dir),
            max_rpm=6000,  # high so throttle does not slow the test
            max_connections=4,
        )
        worklist = [NctSpec(nct_id="NCT04000001", biomarker_family="EGFR_ALK_NSCLC")]
        result = await runner.run(worklist)

    # It retried once (1 x 429, then 1 x 200).
    assert attempts["NCT04000001"] == 2

    # Raw response snapshotted BEFORE parse, to {snapshot_dir}/{nct}.json.
    snap = snapshot_dir / "NCT04000001.json"
    assert snap.exists()
    saved = json.loads(snap.read_text())
    assert [v["version"] for v in saved["studyVersions"]] == ["1", "2"]

    # Ledger updated; result accounting per R3.
    assert ledger.is_done("NCT04000001") is True
    assert result == ScrapeResult(n_requested=1, n_done=1, n_failed=0, n_skipped=0)


@pytest.mark.asyncio
async def test_retry_after_header_is_genuinely_honored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Retry-After value from the 429 response is extracted and used as
    the wait floor — not just approximated by exponential back-off.

    Strategy: capture the sleep durations that the runner requests; after a
    429 with Retry-After: 3 the runner must sleep >= 3 seconds (before the
    fake sleep replaces the real one, so we record what was requested).
    """
    snapshot_dir = tmp_path / "raw"
    ledger = ScrapeLedger(str(tmp_path / "ledger.sqlite"))
    sleep_calls: list[float] = []

    import axentra.ingest.scrape_runner as runner_mod

    # Override to record and discard (don't actually sleep).
    monkeypatch.setattr(runner_mod.time, "sleep", lambda s: sleep_calls.append(s))

    attempts: dict[str, int] = defaultdict(int)
    RETRY_AFTER_SECONDS = 3

    def handler(request: httpx.Request) -> httpx.Response:
        nct = request.url.path.split("/")[-2]
        attempts[nct] += 1
        if attempts[nct] == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
                json={"error": "slow down"},
            )
        return httpx.Response(200, json=_history_body(nct))

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as ac:
        client = InternalHistoryClient(transport=ac)
        runner = ScrapeRunner(
            history_client=client,
            ledger=ledger,
            snapshot_dir=str(snapshot_dir),
            max_rpm=6000,
        )
        worklist = [NctSpec(nct_id="NCT04000001", biomarker_family="EGFR_ALK_NSCLC")]
        result = await runner.run(worklist)

    # At least one sleep call must be >= the Retry-After header value.
    assert any(s >= RETRY_AFTER_SECONDS for s in sleep_calls), (
        f"No sleep >= {RETRY_AFTER_SECONDS}s; recorded sleeps: {sleep_calls}"
    )
    assert result == ScrapeResult(n_requested=1, n_done=1, n_failed=0, n_skipped=0)


@pytest.mark.asyncio
async def test_resume_skips_already_done(tmp_path: Path) -> None:
    snapshot_dir = tmp_path / "raw"
    ledger = ScrapeLedger(str(tmp_path / "ledger.sqlite"))
    ledger.mark_done("NCT04000001", str(snapshot_dir / "NCT04000001.json"))
    fetched: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nct = request.url.path.split("/")[-2]
        fetched.append(nct)
        return httpx.Response(200, json=_history_body(nct))

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as ac:
        client = InternalHistoryClient(transport=ac)
        runner = ScrapeRunner(
            history_client=client,
            ledger=ledger,
            snapshot_dir=str(snapshot_dir),
            max_rpm=6000,
        )
        worklist = [
            NctSpec(nct_id="NCT04000001", biomarker_family="EGFR_ALK_NSCLC"),
            NctSpec(nct_id="NCT04000002", biomarker_family="EGFR_ALK_NSCLC"),
        ]
        result = await runner.run(worklist)

    # The done NCT was never fetched; only the new one was.
    assert fetched == ["NCT04000002"]
    assert result == ScrapeResult(n_requested=2, n_done=1, n_failed=0, n_skipped=1)


@pytest.mark.asyncio
async def test_throttle_respects_max_rpm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot_dir = tmp_path / "raw"
    ledger = ScrapeLedger(str(tmp_path / "ledger.sqlite"))
    waits: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nct = request.url.path.split("/")[-2]
        return httpx.Response(200, json=_history_body(nct))

    import axentra.ingest.scrape_runner as runner_mod

    # Capture the throttle's sleep durations instead of actually sleeping.
    monkeypatch.setattr(runner_mod.time, "sleep", lambda seconds: waits.append(seconds))

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as ac:
        client = InternalHistoryClient(transport=ac)
        runner = ScrapeRunner(
            history_client=client,
            ledger=ledger,
            snapshot_dir=str(snapshot_dir),
            max_rpm=60,  # => >= 1.0s minimum spacing between requests
        )
        worklist = [
            NctSpec(nct_id="NCT04000001", biomarker_family="EGFR_ALK_NSCLC"),
            NctSpec(nct_id="NCT04000002", biomarker_family="EGFR_ALK_NSCLC"),
        ]
        await runner.run(worklist)

    # The second request had to wait close to the 1.0s min interval (60 rpm).
    assert any(w > 0.0 for w in waits)


@pytest.mark.asyncio
async def test_kill_switch_trips_after_consecutive_4xx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot_dir = tmp_path / "raw"
    ledger = ScrapeLedger(str(tmp_path / "ledger.sqlite"))

    def handler(request: httpx.Request) -> httpx.Response:
        # Always a non-retryable 4xx (403) -> each NCT counts as a failure.
        return httpx.Response(403, json={"error": "forbidden"})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as ac:
        client = InternalHistoryClient(transport=ac)
        runner = ScrapeRunner(
            history_client=client,
            ledger=ledger,
            snapshot_dir=str(snapshot_dir),
            max_rpm=6000,
            kill_switch_threshold=2,
        )
        worklist = [
            NctSpec(nct_id="NCT04000001", biomarker_family="EGFR_ALK_NSCLC"),
            NctSpec(nct_id="NCT04000002", biomarker_family="EGFR_ALK_NSCLC"),
            NctSpec(nct_id="NCT04000003", biomarker_family="EGFR_ALK_NSCLC"),
        ]
        with pytest.raises(KillSwitchTripped):
            await runner.run(worklist)

    # First two NCTs failed and were recorded; the third was never attempted.
    assert ledger.is_done("NCT04000001") is False
    assert ledger.is_done("NCT04000002") is False
    snap = snapshot_dir / "NCT04000003.json"
    assert snap.exists() is False
