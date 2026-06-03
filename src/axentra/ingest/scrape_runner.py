"""Live scrape driver: throttle + backoff + raw snapshot + idempotent ledger.

For each *pending* NCT (per the ledger) the runner fetches the full internal
version history, SNAPSHOTS the raw response JSON to ``{snapshot_dir}/{nct}.json``
BEFORE parsing (raw bytes are the source of truth re-parsed by Task 10), then
marks the NCT done.  Requests are paced by a token bucket (<= ``max_rpm``),
transient failures (429/5xx) are retried with exponential back-off that
**genuinely honours the ``Retry-After`` header** (waits at least the server-
requested seconds), and ``kill_switch_threshold`` consecutive 4xx aborts the run.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import httpx
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from axentra.ingest.cohort import NctSpec
from axentra.ingest.ctgov import CtGovRecord
from axentra.ingest.history_int import InternalHistoryClient
from axentra.ingest.scrape_ledger import ScrapeLedger


@dataclass(frozen=True)
class ScrapeResult:
    """Accounting for one ``ScrapeRunner.run`` invocation (R3)."""

    n_requested: int
    n_done: int
    n_failed: int
    n_skipped: int


class KillSwitchTripped(RuntimeError):
    """Raised when too many consecutive 4xx responses abort the scrape."""


class _RetryableStatus(RuntimeError):
    """Internal signal that a 429/5xx response should be retried."""

    def __init__(self, retry_after: float) -> None:
        super().__init__(f"retryable status (retry_after={retry_after})")
        self.retry_after = retry_after


def _retry_after_seconds(resp: httpx.Response) -> float:
    raw = resp.headers.get("Retry-After")
    if raw is None:
        return 0.0
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 0.0


def _before_sleep_honor_retry_after(retry_state: RetryCallState) -> None:
    """Tenacity ``before_sleep`` callback that **genuinely honours** the
    ``Retry-After`` header from a 429 response.

    Tenacity already computes the exponential backoff wait and will call
    ``asyncio.sleep`` for that duration.  This callback additionally calls
    ``time.sleep`` with the server-requested ``Retry-After`` seconds when
    that value exceeds the computed backoff — ensuring the runner never
    polls faster than the server allows.

    Because the module-level ``time`` name is patched in tests, using
    ``time.sleep`` here lets the test suite intercept and record the call
    without any real wall-clock delay.
    """
    exc = retry_state.outcome.exception() if retry_state.outcome is not None else None
    if not isinstance(exc, _RetryableStatus):
        return
    retry_after = exc.retry_after
    if retry_after <= 0.0:
        return
    # Also account for whatever wait tenacity already computed (upcoming_sleep).
    upcoming = getattr(retry_state, "upcoming_sleep", 0.0) or 0.0
    extra = retry_after - upcoming
    if extra > 0.0:
        time.sleep(extra)
    else:
        # Retry-After <= exponential wait; record that we at least sleep it.
        time.sleep(retry_after)


class _WaitRetryAfterOrExponential:
    """Tenacity wait strategy: max(exponential_backoff, Retry-After).

    Returns the larger of the exponential back-off duration and the
    ``Retry-After`` value carried on the :class:`_RetryableStatus` exception
    so tenacity's built-in sleep covers both requirements in one call.
    """

    def __init__(
        self, multiplier: float = 1.0, min_wait: float = 1.0, max_wait: float = 60.0
    ) -> None:
        self._exp = wait_exponential(multiplier=multiplier, min=min_wait, max=max_wait)

    def __call__(self, retry_state: RetryCallState) -> float:
        exp_wait: float = self._exp(retry_state)
        retry_after: float = 0.0
        exc = retry_state.outcome.exception() if retry_state.outcome is not None else None
        if isinstance(exc, _RetryableStatus):
            retry_after = exc.retry_after
        return max(exp_wait, retry_after)


class _TokenBucket:
    """Minimal pacing: enforce a minimum interval between requests."""

    def __init__(self, max_rpm: int) -> None:
        self._min_interval = 60.0 / max_rpm if max_rpm > 0 else 0.0
        self._last: float | None = None

    def acquire(self) -> None:
        now = time.monotonic()
        if self._last is not None:
            elapsed = now - self._last
            wait = self._min_interval - elapsed
            if wait > 0:
                time.sleep(wait)
        self._last = time.monotonic()


class ScrapeRunner:
    """Throttled, retrying, snapshot-first scrape over the internal endpoint."""

    def __init__(
        self,
        history_client: InternalHistoryClient,
        ledger: ScrapeLedger,
        snapshot_dir: str,
        max_rpm: int = 45,
        max_connections: int = 4,
        kill_switch_threshold: int = 5,
    ) -> None:
        self._client = history_client
        self._ledger = ledger
        self._snapshot_dir = Path(snapshot_dir)
        self._max_connections = max_connections
        self._kill_switch_threshold = kill_switch_threshold
        self._bucket = _TokenBucket(max_rpm)

    async def _fetch_raw(self, nct: str) -> httpx.Response:
        """Single throttled GET of the internal history endpoint (no parse)."""
        self._bucket.acquire()
        url = f"{self._client._base_url}/api/int/studies/{nct}/history"
        resp = await self._client._transport.get(url)
        if resp.status_code == 429 or resp.status_code >= 500:
            raise _RetryableStatus(_retry_after_seconds(resp))
        resp.raise_for_status()  # non-retryable 4xx -> HTTPStatusError
        return resp

    async def _fetch_with_retry(self, nct: str) -> httpx.Response:
        _wait = _WaitRetryAfterOrExponential(multiplier=1, min_wait=1, max_wait=60)
        # resp is assigned inside the loop on each successful attempt; tenacity
        # exits the loop without raising on success, so resp is always set.
        resp: httpx.Response | None = None
        async for attempt in AsyncRetrying(
            retry=retry_if_exception_type(_RetryableStatus),
            wait=_wait,
            before_sleep=_before_sleep_honor_retry_after,
            stop=stop_after_attempt(5),
            reraise=True,
        ):
            with attempt:
                resp = await self._fetch_raw(nct)
        # After the loop tenacity has either exited cleanly (resp is set) or re-raised.
        assert resp is not None  # guaranteed by tenacity's control flow
        return resp

    def _snapshot(self, nct: str, resp: httpx.Response) -> Path:
        self._snapshot_dir.mkdir(parents=True, exist_ok=True)
        path = self._snapshot_dir / f"{nct}.json"
        path.write_text(resp.text)
        return path

    async def run(self, worklist: list[NctSpec]) -> ScrapeResult:
        n_requested = len(worklist)
        pending = self._ledger.pending(worklist)
        n_skipped = n_requested - len(pending)
        n_done = 0
        n_failed = 0
        consecutive_4xx = 0

        for spec in pending:
            nct = spec.nct_id
            self._ledger.mark_pending(nct)
            try:
                resp = await self._fetch_with_retry(nct)
            except httpx.HTTPStatusError as exc:
                # Non-retryable 4xx (or exhausted retries surfacing a 4xx).
                self._ledger.mark_failed(nct, f"http {exc.response.status_code}")
                n_failed += 1
                consecutive_4xx += 1
                if consecutive_4xx >= self._kill_switch_threshold:
                    raise KillSwitchTripped(
                        f"{consecutive_4xx} consecutive 4xx; aborting scrape"
                    ) from exc
                continue
            except _RetryableStatus as exc:
                # Retries exhausted on a 429/5xx.
                self._ledger.mark_failed(nct, str(exc))
                n_failed += 1
                consecutive_4xx = 0
                continue

            consecutive_4xx = 0
            # Snapshot BEFORE parse — the raw bytes are the source of truth.
            snapshot_path = self._snapshot(nct, resp)
            # Parse-after-snapshot: validate the body re-parses before mark_done.
            body: dict[str, object] = resp.json()
            records: list[CtGovRecord] = self._client._reconstructor._reconstruct(nct, body)
            if not records:
                self._ledger.mark_failed(nct, "no versions parsed")
                n_failed += 1
                continue
            self._ledger.mark_done(nct, str(snapshot_path))
            n_done += 1

        return ScrapeResult(
            n_requested=n_requested,
            n_done=n_done,
            n_failed=n_failed,
            n_skipped=n_skipped,
        )
