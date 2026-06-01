from __future__ import annotations

from datetime import date
from typing import Protocol, runtime_checkable

from axentra.cto.schema import CanonicalTrialObject
from axentra.eval.backtest import temporal_backtest
from axentra.eval.kill_threshold import apply_kill_threshold
from axentra.risk.engine import RiskEngine
from axentra.types import AmendmentEvent, BacktestResult


@runtime_checkable
class EvalLogger(Protocol):
    def log(self, result: BacktestResult) -> None: ...


class FakeEvalLogger:
    """Deterministic in-memory EvalLogger double for tests."""

    def __init__(self) -> None:
        self.records: list[BacktestResult] = []

    def log(self, result: BacktestResult) -> None:
        self.records.append(result)


def run_eval(
    engine: RiskEngine,
    trials: list[CanonicalTrialObject],
    ground_truth: dict[str, list[AmendmentEvent]],
    train_cutoff: date,
    test_window: tuple[date, date],
    logger: EvalLogger,
) -> dict[str, object]:
    """Run the temporal backtest, apply the kill-threshold, and emit a report.

    Returns a dict with keys ``results`` (list[BacktestResult]),
    ``passing`` and ``disabled`` (each list[tuple[RiskCategory, str]]).
    Every BacktestResult is also forwarded to ``logger.log``.
    """
    results = temporal_backtest(engine, trials, ground_truth, train_cutoff, test_window)
    for result in results:
        logger.log(result)
    passing, disabled = apply_kill_threshold(results)
    return {
        "results": results,
        "passing": passing,
        "disabled": disabled,
    }
