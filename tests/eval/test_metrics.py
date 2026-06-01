from __future__ import annotations

import math

from axentra.eval.metrics import coverage, ece, fpr, precision


def test_precision_known_values() -> None:
    assert precision(tp=8, fp=2) == 0.8
    assert precision(tp=0, fp=0) == 0.0
    assert precision(tp=5, fp=0) == 1.0


def test_fpr_known_values() -> None:
    assert fpr(fp=2, tn=8) == 0.2
    assert fpr(fp=0, tn=0) == 0.0
    assert fpr(fp=3, tn=1) == 0.75


def test_coverage_known_values() -> None:
    assert coverage(n_flagged=6, n_total=10) == 0.6
    assert coverage(n_flagged=0, n_total=0) == 0.0
    assert coverage(n_flagged=10, n_total=10) == 1.0


def test_ece_perfect_calibration_is_zero() -> None:
    # Probabilities that exactly match observed frequencies -> ECE 0.
    probs = [0.0, 0.0, 1.0, 1.0]
    labels = [0, 0, 1, 1]
    assert ece(probs, labels, bins=10) == 0.0


def test_ece_worst_calibration_is_one() -> None:
    # Confident and always wrong -> ECE 1.0.
    probs = [1.0, 1.0, 0.0, 0.0]
    labels = [0, 0, 1, 1]
    assert ece(probs, labels, bins=10) == 1.0


def test_ece_known_intermediate_value() -> None:
    # Two samples in the [0.0,0.1) bin predicting ~0.05 but one is positive:
    # bin confidence 0.05, bin accuracy 0.5, |0.5-0.05|=0.45 weighted by 2/4.
    # Two samples in the [0.9,1.0] bin predicting ~0.95 both positive:
    # bin confidence 0.95, bin accuracy 1.0, |1.0-0.95|=0.05 weighted by 2/4.
    probs = [0.05, 0.05, 0.95, 0.95]
    labels = [0, 1, 1, 1]
    expected = (2 / 4) * abs(0.5 - 0.05) + (2 / 4) * abs(1.0 - 0.95)
    assert math.isclose(ece(probs, labels, bins=10), expected, rel_tol=1e-9)


def test_ece_empty_is_zero() -> None:
    assert ece([], [], bins=10) == 0.0
