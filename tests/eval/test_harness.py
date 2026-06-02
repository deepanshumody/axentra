from __future__ import annotations

from datetime import date

import pytest

from axentra.cto.schema import CanonicalTrialObject  # noqa: F401  (R14: schema import)
from axentra.eval.harness import EvalLogger, FakeEvalLogger, run_eval
from axentra.types import BacktestResult, RiskCategory


def test_fake_eval_logger_records_results() -> None:
    logger: EvalLogger = FakeEvalLogger()
    result = BacktestResult(
        category=RiskCategory.SOA_BURDEN,
        slice="oncology",
        precision=0.9,
        fpr=0.1,
        ece=0.02,
        coverage=0.7,
        n=30,
        passed=True,
    )
    logger.log(result)
    assert isinstance(logger, FakeEvalLogger)
    assert logger.records == [result]


def test_run_eval_returns_report(monkeypatch: pytest.MonkeyPatch) -> None:
    # Stub temporal_backtest so the harness test does not rebuild a full engine.
    passing_result = BacktestResult(
        category=RiskCategory.ELIGIBILITY_RESTRICTIVENESS,
        slice="oncology",
        precision=0.85,
        fpr=0.10,
        ece=0.03,
        coverage=0.70,
        n=40,
        passed=True,
    )
    failing_result = BacktestResult(
        category=RiskCategory.ELIGIBILITY_RESTRICTIVENESS,
        slice="immunology",
        precision=0.40,
        fpr=0.10,
        ece=0.03,
        coverage=0.70,
        n=40,
        passed=False,
    )

    def _fake_backtest(*args: object, **kwargs: object) -> list[BacktestResult]:
        return [passing_result, failing_result]

    monkeypatch.setattr("axentra.eval.harness.temporal_backtest", _fake_backtest)

    logger = FakeEvalLogger()
    report = run_eval(
        engine=object(),  # type: ignore[arg-type]
        trials=[],
        ground_truth={},
        train_cutoff=date(2022, 1, 1),
        test_window=(date(2022, 1, 1), date(2023, 1, 1)),
        logger=logger,
    )

    assert report["results"] == [passing_result, failing_result]
    assert report["passing"] == [(RiskCategory.ELIGIBILITY_RESTRICTIVENESS, "oncology")]
    assert report["disabled"] == [(RiskCategory.ELIGIBILITY_RESTRICTIVENESS, "immunology")]
    # Logger saw every result.
    assert logger.records == [passing_result, failing_result]
