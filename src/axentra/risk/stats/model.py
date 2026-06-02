from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, TypedDict, cast

import pandas as pd
from lifelines import CoxPHFitter
from sklearn.ensemble import GradientBoostingClassifier


class _ModelState(TypedDict):
    clf: GradientBoostingClassifier | None
    cox: CoxPHFitter | None
    feature_names: list[str]
    cox_features: list[str]
    proba_prior: float
    ttoa_prior: float


class StatModel:
    """Amendment probability + time-to-amendment model.

    All attributes are declared in __init__ so mypy --strict can verify them
    without first-assignment-in-fit issues (R18). Unfitted instances return
    safe priors from predict_proba / predict_ttoa without raising (R1).
    Persistence uses stdlib pickle only — no joblib (R1).
    """

    def __init__(self, proba_prior: float = 0.5, ttoa_prior: float = 180.0) -> None:
        # Declare ALL attributes here for mypy-strict (R18): no attribute may
        # be first-assigned only inside fit()/load().
        self._clf: GradientBoostingClassifier | None = None
        self._cox: CoxPHFitter | None = None
        self._feature_names: list[str] = []
        self._cox_features: list[str] = []
        self._proba_prior: float = proba_prior
        self._ttoa_prior: float = ttoa_prior

    def _row(self, x: dict[str, float], names: list[str]) -> pd.DataFrame:
        data = {name: [float(x.get(name, 0.0))] for name in names}
        return pd.DataFrame(data)

    def fit(
        self,
        X: list[dict[str, float]],
        y: list[int],
        durations: list[float],
    ) -> None:
        """Train the classifier and survival model on labelled feature rows."""
        if not X:
            return
        self._feature_names = sorted({key for row in X for key in row.keys()})
        frame = pd.DataFrame(
            [{name: float(row.get(name, 0.0)) for name in self._feature_names} for row in X]
        )

        clf = GradientBoostingClassifier(random_state=0)
        # GradientBoostingClassifier needs >=2 classes; guard single-class input.
        if len(set(y)) >= 2:
            clf.fit(frame, y)
            self._clf = clf
        else:
            self._clf = None

        # Cox model for time-to-amendment; event indicator from labels.
        self._cox_features = list(self._feature_names)
        cox_frame = frame.copy()
        cox_frame["_duration"] = [float(d) for d in durations]
        cox_frame["_event"] = [int(label) for label in y]
        try:
            cox = CoxPHFitter(penalizer=0.1)
            cox.fit(
                cox_frame,
                duration_col="_duration",
                event_col="_event",
            )
            self._cox = cox
        except Exception:
            # Degenerate inputs (e.g. all-event or collinear) -> fall back to prior.
            self._cox = None

    def predict_proba(self, x: dict[str, float]) -> float:
        """Return the amendment probability; prior (0.5) when unfitted."""
        if self._clf is None:
            return self._proba_prior
        row = self._row(x, self._feature_names)
        proba: Any = self._clf.predict_proba(row)
        return float(proba[0][1])

    def predict_ttoa(self, x: dict[str, float]) -> float:
        """Return the median time-to-amendment; prior (180.0) when unfitted."""
        if self._cox is None:
            return self._ttoa_prior
        row = self._row(x, self._cox_features)
        median: Any = self._cox.predict_median(row)
        # predict_median may return a scalar or a Series depending on lifelines version
        if hasattr(median, "iloc"):
            value = float(median.iloc[0])
        else:
            value = float(median)
        if value != value or value == float("inf"):  # NaN or inf -> prior
            return self._ttoa_prior
        return value

    def save(self, path: Path | str) -> None:
        """Serialise the model to a pickle file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        state: _ModelState = {
            "clf": self._clf,
            "cox": self._cox,
            "feature_names": self._feature_names,
            "cox_features": self._cox_features,
            "proba_prior": self._proba_prior,
            "ttoa_prior": self._ttoa_prior,
        }
        with target.open("wb") as handle:
            pickle.dump(state, handle)

    @classmethod
    def load(cls, path: Path | str) -> StatModel:
        """Deserialise a model from a pickle file."""
        with Path(path).open("rb") as handle:
            state = cast(_ModelState, pickle.load(handle))  # noqa: S301
        model = cls(
            proba_prior=state["proba_prior"],
            ttoa_prior=state["ttoa_prior"],
        )
        model._clf = state["clf"]
        model._cox = state["cox"]
        model._feature_names = state["feature_names"]
        model._cox_features = state["cox_features"]
        return model
