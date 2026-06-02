from __future__ import annotations

from pathlib import Path

from axentra.risk.stats.model import StatModel


def _synthetic_frame() -> tuple[list[dict[str, float]], list[int], list[float]]:
    X: list[dict[str, float]] = []
    y: list[int] = []
    durations: list[float] = []
    # 20 rows: high-exclusion rows amend fast, low-exclusion rows do not
    for i in range(20):
        high_risk = i % 2 == 0
        X.append(
            {
                "n_exclusion_criteria": 12.0 if high_risk else 2.0,
                "min_visit_window_days": 7.0 if high_risk else 30.0,
                "cohort_amendment_rate": 0.8 if high_risk else 0.1,
            }
        )
        y.append(1 if high_risk else 0)
        durations.append(60.0 if high_risk else 400.0)
    return X, y, durations


def test_unfitted_model_returns_priors_and_does_not_raise() -> None:
    model = StatModel()
    x = {
        "n_exclusion_criteria": 5.0,
        "min_visit_window_days": 14.0,
        "cohort_amendment_rate": 0.3,
    }
    assert model.predict_proba(x) == 0.5
    assert model.predict_ttoa(x) == 180.0


def test_predict_proba_in_unit_interval_after_fit() -> None:
    X, y, durations = _synthetic_frame()
    model = StatModel()
    model.fit(X, y, durations)
    for x in X:
        p = model.predict_proba(x)
        assert 0.0 <= p <= 1.0


def test_predict_proba_higher_for_high_risk_row() -> None:
    X, y, durations = _synthetic_frame()
    model = StatModel()
    model.fit(X, y, durations)
    high = {
        "n_exclusion_criteria": 12.0,
        "min_visit_window_days": 7.0,
        "cohort_amendment_rate": 0.8,
    }
    low = {
        "n_exclusion_criteria": 2.0,
        "min_visit_window_days": 30.0,
        "cohort_amendment_rate": 0.1,
    }
    assert model.predict_proba(high) > model.predict_proba(low)


def test_predict_ttoa_positive_after_fit() -> None:
    X, y, durations = _synthetic_frame()
    model = StatModel()
    model.fit(X, y, durations)
    ttoa = model.predict_ttoa(
        {
            "n_exclusion_criteria": 12.0,
            "min_visit_window_days": 7.0,
            "cohort_amendment_rate": 0.8,
        }
    )
    assert ttoa > 0.0


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    X, y, durations = _synthetic_frame()
    model = StatModel()
    model.fit(X, y, durations)
    x = {
        "n_exclusion_criteria": 12.0,
        "min_visit_window_days": 7.0,
        "cohort_amendment_rate": 0.8,
    }
    expected = model.predict_proba(x)

    path = tmp_path / "statmodel.pkl"
    model.save(path)
    assert path.exists()

    loaded = StatModel.load(path)
    assert loaded.predict_proba(x) == expected
