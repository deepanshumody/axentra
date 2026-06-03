from __future__ import annotations

from collections.abc import Callable

from axentra.cto.schema import CanonicalTrialObject

# A slice function buckets a CTO into a named evaluation slice (e.g. its
# therapeutic area, or a biomarker family). BacktestResult.slice is the string
# this returns.
SliceFn = Callable[[CanonicalTrialObject], str]

# Bucket label for trials a custom slicer cannot place.
UNKNOWN_SLICE = "UNKNOWN"


def slice_by_therapeutic_area(cto: CanonicalTrialObject) -> str:
    """Default slice axis: the trial's therapeutic area (Phase-1 behavior)."""
    return cto.therapeutic_area


def slice_by_biomarker_family(family_lookup: dict[str, str]) -> SliceFn:
    """Build a SliceFn that maps cto.nct_id -> biomarker family via ``family_lookup``.

    Trials whose nct_id is None or absent from the lookup bucket to
    ``UNKNOWN_SLICE`` rather than raising, so a partial lookup never aborts a
    whole backtest.
    """

    def _slice(cto: CanonicalTrialObject) -> str:
        if cto.nct_id is None:
            return UNKNOWN_SLICE
        return family_lookup.get(cto.nct_id, UNKNOWN_SLICE)

    return _slice
