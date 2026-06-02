"""Tests for CalibratedAbstentionGate: isotonic calibration + split-conformal abstention.

NOTE: ECE is computed INLINE here (not imported from axentra.eval.metrics, which
does not exist yet — that is Task 17).  The inline ``_ece`` helper is a standard
binned Expected Calibration Error implementation sufficient to verify that
isotonic calibration improves reliability.
"""

from __future__ import annotations

import math
import random

from axentra.risk.stats.calibrate import CalibratedAbstentionGate
from axentra.types import RiskCategory

# ---------------------------------------------------------------------------
# Inline ECE helper (replaces forward-dependency on axentra.eval.metrics)
# ---------------------------------------------------------------------------


def _ece(probs: list[float], labels: list[int], bins: int = 10) -> float:
    """Compute Expected Calibration Error with equal-width bins.

    ECE = sum_b (|B_b| / n) * |avg_conf(B_b) − avg_acc(B_b)|
    """
    n = len(probs)
    if n == 0:
        return 0.0
    bin_conf: list[float] = [0.0] * bins
    bin_acc: list[float] = [0.0] * bins
    bin_cnt: list[int] = [0] * bins
    for p, y in zip(probs, labels, strict=True):
        idx = min(int(math.floor(p * bins)), bins - 1)
        bin_conf[idx] += p
        bin_acc[idx] += float(y)
        bin_cnt[idx] += 1
    ece = 0.0
    for b in range(bins):
        cnt = bin_cnt[b]
        if cnt == 0:
            continue
        avg_conf = bin_conf[b] / cnt
        avg_acc = bin_acc[b] / cnt
        ece += (cnt / n) * abs(avg_conf - avg_acc)
    return ece


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------


def _miscalibrated_set(n: int = 600, seed: int = 7) -> tuple[list[float], list[int]]:
    """Build a synthetic, deliberately MISCALIBRATED probability set.

    True event probability is ``t``, but the model emits an over-confident raw
    score ``t**0.45`` (pushed toward 1).  Isotonic regression should pull the
    reported probabilities back toward the empirical frequencies.
    """
    rng = random.Random(seed)
    probs: list[float] = []
    labels: list[int] = []
    for _ in range(n):
        t = rng.random()
        raw = t**0.45  # over-confident transform
        probs.append(raw)
        labels.append(1 if rng.random() < t else 0)
    return probs, labels


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_fit_reduces_ece_on_miscalibrated_set() -> None:
    probs, labels = _miscalibrated_set()
    gate = CalibratedAbstentionGate(threshold=0.30, min_support=20)
    gate.fit(probs, labels)

    raw_ece = _ece(probs, labels, bins=10)
    calibrated = [gate.calibrate(p) for p in probs]
    cal_ece = _ece(calibrated, labels, bins=10)

    assert cal_ece < raw_ece, f"calibration did not reduce ECE: {cal_ece} !< {raw_ece}"


def test_apply_abstains_when_support_below_min() -> None:
    probs, labels = _miscalibrated_set()
    gate = CalibratedAbstentionGate(threshold=0.10, min_support=20)
    gate.fit(probs, labels)

    calibrated_prob, abstain = gate.apply(
        RiskCategory.VISIT_WINDOW_AGGRESSIVENESS, raw_prob=0.95, support=5
    )
    assert abstain is True
    assert 0.0 <= calibrated_prob <= 1.0


def test_apply_abstains_when_lower_bound_below_threshold() -> None:
    probs, labels = _miscalibrated_set()
    # threshold deliberately high so a mid raw prob's conformal lower bound falls under it
    gate = CalibratedAbstentionGate(threshold=0.90, min_support=20)
    gate.fit(probs, labels)

    _, abstain = gate.apply(RiskCategory.VISIT_WINDOW_AGGRESSIVENESS, raw_prob=0.50, support=50)
    assert abstain is True


def test_apply_passes_on_high_confidence_high_support() -> None:
    probs, labels = _miscalibrated_set()
    gate = CalibratedAbstentionGate(threshold=0.20, min_support=20)
    gate.fit(probs, labels)

    calibrated_prob, abstain = gate.apply(
        RiskCategory.VISIT_WINDOW_AGGRESSIVENESS, raw_prob=0.99, support=80
    )
    assert abstain is False
    assert calibrated_prob >= 0.20


def test_apply_before_fit_uses_identity_calibration() -> None:
    """Unfitted gate must not crash: identity calibration, conformal margin 0."""
    gate = CalibratedAbstentionGate(threshold=0.20, min_support=20)
    calibrated_prob, abstain = gate.apply(RiskCategory.SOA_BURDEN, raw_prob=0.85, support=40)
    assert calibrated_prob == 0.85
    assert abstain is False


def test_calibrate_unfitted_clamps_to_unit_interval() -> None:
    """Unfitted identity path must clamp out-of-range inputs to [0.0, 1.0]."""
    gate = CalibratedAbstentionGate(threshold=0.20, min_support=20)
    assert gate.calibrate(1.5) == 1.0, "value above 1 should be clamped to 1.0"
    assert gate.calibrate(-0.2) == 0.0, "value below 0 should be clamped to 0.0"
    assert gate.calibrate(0.5) == 0.5, "in-range value should be returned unchanged"
