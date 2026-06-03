from __future__ import annotations

from datetime import date

from axentra.cto.schema import CanonicalTrialObject
from axentra.eval.kill_threshold import KILL
from axentra.eval.metrics import coverage as coverage_metric
from axentra.eval.metrics import ece as ece_metric
from axentra.eval.metrics import fpr as fpr_metric
from axentra.eval.metrics import precision as precision_metric
from axentra.eval.slice import SliceFn, slice_by_therapeutic_area
from axentra.risk.engine import RiskEngine
from axentra.types import (
    Abstention,
    AmendmentEvent,
    BacktestResult,
    FlagCandidate,
    RiskCategory,
)

# Therapeutic-area slices supported by this backtest.
_SLICES: frozenset[str] = frozenset({"oncology", "immunology"})


def _trial_amended_in_window(
    events: list[AmendmentEvent],
    test_window: tuple[date, date],
) -> bool:
    start, end = test_window
    return any(start <= ev.submitted_date <= end and ev.is_substantial for ev in events)


def temporal_backtest(
    engine: RiskEngine,
    trials: list[CanonicalTrialObject],
    ground_truth: dict[str, list[AmendmentEvent]],
    train_cutoff: date,
    test_window: tuple[date, date],
    slice_of: SliceFn = slice_by_therapeutic_area,
) -> list[BacktestResult]:
    """Forward-chaining temporal backtest, one BacktestResult per (category, slice).

    Only trials whose design_date is on/before ``train_cutoff`` (or undated,
    treated as eligible) are scored, simulating a model that knew nothing of the
    test window at decision time. For each trial the engine emits FlagCandidates
    with ``as_of=train_cutoff``; a flag is a true positive iff the trial was
    substantially amended inside ``test_window``. Results are bucketed by
    RiskCategory and by ``slice_of(cto)``.

    ``slice_of`` defaults to :func:`slice_by_therapeutic_area`, which reproduces
    the Phase-1 behavior exactly: only the ``{"oncology", "immunology"}``
    whitelist is scored. A custom slicer (e.g. by biomarker family) accepts
    every slice value it returns — no therapeutic-area whitelist is applied.
    """
    start, end = test_window

    # Per (category, slice) confusion-matrix accumulators.
    tp: dict[tuple[RiskCategory, str], int] = {}
    fp: dict[tuple[RiskCategory, str], int] = {}
    tn: dict[tuple[RiskCategory, str], int] = {}
    fn: dict[tuple[RiskCategory, str], int] = {}
    n_flagged: dict[tuple[RiskCategory, str], int] = {}
    n_total: dict[tuple[RiskCategory, str], int] = {}
    probs: dict[tuple[RiskCategory, str], list[float]] = {}
    labels: dict[tuple[RiskCategory, str], list[int]] = {}

    def _ensure(key: tuple[RiskCategory, str]) -> None:
        tp.setdefault(key, 0)
        fp.setdefault(key, 0)
        tn.setdefault(key, 0)
        fn.setdefault(key, 0)
        n_flagged.setdefault(key, 0)
        n_total.setdefault(key, 0)
        probs.setdefault(key, [])
        labels.setdefault(key, [])

    for cto in trials:
        # Forward-chaining split: skip trials designed after the train cutoff.
        if cto.design_date is not None and cto.design_date > train_cutoff:
            continue
        slice_name = slice_of(cto)
        # Whitelist filtering is part of Phase-1 therapeutic-area behavior ONLY.
        # A custom slicer (e.g. biomarker family) accepts whatever it returns.
        if slice_of is slice_by_therapeutic_area and slice_name not in _SLICES:
            continue

        # Skip trials with no identifier — we cannot look them up in ground_truth,
        # and counting them would silently corrupt precision/coverage.
        if cto.nct_id is None:
            continue
        events = ground_truth.get(cto.nct_id, [])
        amended = _trial_amended_in_window(events, test_window)

        # Engine is queried as-of the train cutoff (forward-chaining: no leakage).
        outcomes = engine.assess(cto, as_of=train_cutoff)
        flags_by_category: dict[RiskCategory, list[FlagCandidate]] = {}
        for outcome in outcomes:
            if isinstance(outcome, FlagCandidate):
                flags_by_category.setdefault(outcome.category, []).append(outcome)
            elif isinstance(outcome, Abstention):
                # Abstentions are not flags; they neither help nor hurt the matrix.
                continue

        for category in RiskCategory:
            key = (category, slice_name)
            _ensure(key)
            n_total[key] += 1
            flagged = category in flags_by_category
            if flagged:
                n_flagged[key] += 1
                best = max(
                    flags_by_category[category],
                    key=lambda f: (
                        f.calibrated_probability
                        if f.calibrated_probability is not None
                        else f.effect_size
                    ),
                )
                prob = (
                    best.calibrated_probability
                    if best.calibrated_probability is not None
                    else best.effect_size
                )
                probs[key].append(float(prob))
                labels[key].append(1 if amended else 0)
                if amended:
                    tp[key] += 1
                else:
                    fp[key] += 1
            else:
                if amended:
                    fn[key] += 1
                else:
                    tn[key] += 1

    results: list[BacktestResult] = []
    for key in sorted(n_total, key=lambda k: (k[0].value, k[1])):
        if n_total[key] == 0:
            continue
        category, slice_name = key
        prec = precision_metric(tp[key], fp[key])
        false_pos_rate = fpr_metric(fp[key], tn[key])
        cov = coverage_metric(n_flagged[key], n_total[key])
        calibration_error = ece_metric(probs[key], labels[key], bins=10)
        passed = (
            prec >= KILL["min_precision"]
            and false_pos_rate <= KILL["max_fpr"]
            and cov >= KILL["min_coverage"]
            and calibration_error <= KILL["max_ece"]
        )
        result = BacktestResult(
            category=category,
            slice=slice_name,
            precision=prec,
            fpr=false_pos_rate,
            ece=calibration_error,
            coverage=cov,
            n=n_total[key],
            passed=passed,
        )
        results.append(result)
    return results
