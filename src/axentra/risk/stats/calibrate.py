"""Isotonic probability calibration + split-conformal abstention gate.

The gate has two jobs:
  1. Calibrate a raw model probability via isotonic (monotone, non-decreasing)
     regression fit on held-out (prob, label) pairs.
  2. Decide whether to ABSTAIN. We abstain when either
       - support < min_support, or
       - the split-conformal LOWER bound of the calibrated probability falls
         below ``threshold``.

Isotonic regression is delegated to ``sklearn.isotonic.IsotonicRegression``
(sklearn is already a project dependency). The conformal margin is the
90th-percentile absolute residual on a held-out calibration split.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression

from axentra.types import RiskCategory


class CalibratedAbstentionGate:
    """Isotonic calibration plus split-conformal abstention gate.

    Parameters
    ----------
    threshold:
        Minimum acceptable conformal lower bound on the calibrated probability.
        ``apply`` abstains whenever ``calibrated_prob - _conformal_delta < threshold``.
    min_support:
        Minimum number of observations required to *not* abstain on support grounds.
    """

    def __init__(self, threshold: float, min_support: int = 20) -> None:
        self.threshold = threshold
        self.min_support = min_support
        # Isotonic regressor — None until fit() is called.
        self._iso: IsotonicRegression | None = None
        # Conformal delta: subtracted from calibrated_prob to form a lower bound.
        self._conformal_delta: float = 0.0

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, probs: list[float], labels: list[int]) -> None:
        """Fit isotonic calibration and estimate the split-conformal margin.

        The data are sorted by probability and split in half:
        * First half  → fits the ``IsotonicRegression`` map.
        * Second half → estimates the conformal delta as the 90th-percentile
          absolute residual ``|raw_prob − calibrated_prob|`` (i.e. the
          magnitude of the isotonic correction).  This is a Phase-1 heuristic
          for calibration uncertainty — it is **not** a finite-sample-coverage
          conformal interval in the formal sense.

        Parameters
        ----------
        probs:
            Raw model probabilities (floats in [0, 1]).
        labels:
            Binary outcomes (0 or 1) paired with *probs*.
        """
        if not probs:
            self._iso = None
            self._conformal_delta = 0.0
            return

        arr_p = np.asarray(probs, dtype=float)
        arr_l = np.asarray(labels, dtype=float)

        # Sort by probability for a stable split.
        order = np.argsort(arr_p, kind="stable")
        arr_p = arr_p[order]
        arr_l = arr_l[order]

        mid = max(1, len(arr_p) // 2)
        fit_p, fit_l = arr_p[:mid], arr_l[:mid]
        cal_p = arr_p[mid:]

        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(fit_p, fit_l)
        self._iso = iso

        # Split-conformal margin on the held-out calibration half.
        #
        # We use the 90th-percentile of |raw_prob − calibrated_prob| as the
        # nonconformity score.  This measures *how much the isotonic map moved
        # the raw score* — a proxy for calibration uncertainty at each point.
        # When the map makes large corrections the score is large, so the
        # lower-confidence bound widens and we are more likely to abstain.
        # Points the map barely touched (low score) keep a tight lower bound.
        if len(cal_p) > 0:
            cal_preds: np.ndarray = iso.predict(cal_p)
            residuals = np.abs(cal_p - cal_preds)
            self._conformal_delta = float(np.quantile(residuals, 0.90))
        else:
            self._conformal_delta = 0.0

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------

    def calibrate(self, raw_prob: float) -> float:
        """Map a raw probability through the fitted isotonic curve.

        Returns ``raw_prob`` unchanged when the gate has not been fitted.
        """
        if self._iso is None:
            return float(min(1.0, max(0.0, raw_prob)))
        result: np.ndarray = self._iso.predict(np.asarray([raw_prob], dtype=float))
        return float(np.clip(result[0], 0.0, 1.0))

    def apply(
        self,
        category: RiskCategory,  # noqa: ARG002  (kept for API expressiveness)
        raw_prob: float,
        support: int,
    ) -> tuple[float, bool]:
        """Return ``(calibrated_prob, abstain)``.

        Abstains (``abstain=True``) when:
        * ``support < self.min_support``, **or**
        * the conformal lower bound ``calibrated_prob − _conformal_delta``
          falls below ``self.threshold``.

        Parameters
        ----------
        category:
            The ``RiskCategory`` being evaluated (unused internally; retained
            for a consistent, type-safe call signature).
        raw_prob:
            Raw model output probability in [0, 1].
        support:
            Number of observations underpinning the prediction.

        Returns
        -------
        calibrated_prob:
            Probability after isotonic calibration (or identity if unfitted).
        abstain:
            Whether the gate recommends withholding the prediction.
        """
        calibrated_prob = self.calibrate(raw_prob)
        lower_bound = max(0.0, calibrated_prob - self._conformal_delta)
        abstain = (support < self.min_support) or (lower_bound < self.threshold)
        return calibrated_prob, abstain
