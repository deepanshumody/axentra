from __future__ import annotations


def precision(tp: int, fp: int) -> float:
    """Positive predictive value. Returns 0.0 when nothing was flagged."""
    denom = tp + fp
    if denom == 0:
        return 0.0
    return tp / denom


def fpr(fp: int, tn: int) -> float:
    """False-positive rate. Returns 0.0 when there are no negatives (fp + tn == 0)."""
    denom = fp + tn
    if denom == 0:
        return 0.0
    return fp / denom


def coverage(n_flagged: int, n_total: int) -> float:
    """Fraction of evaluable items on which the engine emitted a flag."""
    if n_total == 0:
        return 0.0
    return n_flagged / n_total


def ece(probs: list[float], labels: list[int], bins: int = 10) -> float:
    """Expected Calibration Error over equal-width probability bins.

    Each prediction is assigned to one of ``bins`` equal-width buckets on
    [0, 1]. For each non-empty bucket we take the mean predicted probability
    (confidence) and the observed positive rate (accuracy); ECE is the
    support-weighted mean of |confidence - accuracy| across buckets.
    """
    n = len(probs)
    if n == 0:
        return 0.0
    if len(labels) != n:
        raise ValueError("probs and labels must have equal length")

    bin_conf_sum = [0.0] * bins
    bin_acc_sum = [0.0] * bins
    bin_count = [0] * bins

    for p, y in zip(probs, labels, strict=True):
        # Clamp to [0, 1] then pick the bucket; p == 1.0 lands in the last bin.
        clamped = 0.0 if p < 0.0 else 1.0 if p > 1.0 else p
        idx = int(clamped * bins)
        if idx == bins:
            idx = bins - 1
        bin_conf_sum[idx] += clamped
        bin_acc_sum[idx] += float(y)
        bin_count[idx] += 1

    total = 0.0
    for count, conf_sum, acc_sum in zip(bin_count, bin_conf_sum, bin_acc_sum, strict=True):
        if count == 0:
            continue
        confidence = conf_sum / count
        accuracy = acc_sum / count
        total += (count / n) * abs(confidence - accuracy)
    return total
