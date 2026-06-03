from __future__ import annotations

from datetime import date

import pytest

from axentra.eval.adjudication import (
    adjudication_report,
    cohen_kappa,
    export_for_labeling,
    load_labels,
    sample_diffs,
)
from axentra.types import AmendmentEvent, ChangeCategory


def _event(nct_id: str, substantial: bool) -> AmendmentEvent:
    return AmendmentEvent(
        nct_id=nct_id,
        from_version="1",
        to_version="2",
        submitted_date=date(2022, 6, 1),
        changed_fields=["eligibility", "soa"],
        category=ChangeCategory.ELIGIBILITY,
        is_substantial=substantial,
    )


def test_cohen_kappa_hand_computed() -> None:
    """Hand-computed Cohen's kappa for a known 2x2 confusion.

    Rater A: [T, T, T, F, F, F, T, F, T, F]
    Rater B: [T, T, F, F, F, T, T, F, F, F]
    Pairs:   TT TT TF FF FF FT TT FF TF FF
    Agreements (both equal): TT, TT, FF, FF, TT, FF, FF = 7 -> po = 0.7

    Marginals (n=10):
      A: T = 5, F = 5  -> p(A=T)=0.5, p(A=F)=0.5
      B: T = 4, F = 6  -> p(B=T)=0.4, p(B=F)=0.6
      pe = 0.5*0.4 + 0.5*0.6 = 0.20 + 0.30 = 0.50
    kappa = (po - pe) / (1 - pe) = (0.7 - 0.5) / 0.5 = 0.4
    """
    a = [True, True, True, False, False, False, True, False, True, False]
    b = [True, True, False, False, False, True, True, False, False, False]
    assert cohen_kappa(a, b) == pytest.approx(0.4)


def test_cohen_kappa_perfect_agreement_is_one() -> None:
    a = [True, False, True, False]
    assert cohen_kappa(a, a) == pytest.approx(1.0)


def test_cohen_kappa_all_agree_one_class_is_one() -> None:
    """When both raters give the same single class on every item, kappa is 1.0.

    po = 1.0 and pe = 1.0 -> 0/0; we define this degenerate case as 1.0.
    """
    a = [True, True, True]
    b = [True, True, True]
    assert cohen_kappa(a, b) == pytest.approx(1.0)


def test_cohen_kappa_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        cohen_kappa([True, False], [True])


def test_sample_diffs_is_seed_reproducible() -> None:
    events = [_event(f"NCT-{i:03d}", i % 2 == 0) for i in range(50)]
    s1 = sample_diffs(events, n=10, seed=7)
    s2 = sample_diffs(events, n=10, seed=7)
    assert len(s1) == 10
    assert [e.nct_id for e in s1] == [e.nct_id for e in s2]
    # A different seed gives a different ordering/selection.
    s3 = sample_diffs(events, n=10, seed=99)
    assert [e.nct_id for e in s1] != [e.nct_id for e in s3]


def test_sample_diffs_n_larger_than_population_returns_all() -> None:
    events = [_event("NCT-1", True), _event("NCT-2", False)]
    sample = sample_diffs(events, n=10, seed=1)
    assert {e.nct_id for e in sample} == {"NCT-1", "NCT-2"}


def test_export_then_load_round_trip(tmp_path: pytest.TempPathFactory) -> None:
    sample = [_event("NCT-001", True), _event("NCT-002", False)]
    path = str(tmp_path / "labels.csv")  # type: ignore[operator]
    export_for_labeling(sample, path)

    text = (tmp_path / "labels.csv").read_text(encoding="utf-8")  # type: ignore[operator]
    header = text.splitlines()[0]
    assert header == (
        "nct_id,from_version,to_version,changed_fields,"
        "classifier_is_substantial,gold_is_substantial"
    )
    # changed_fields are joined with a pipe (CSV-safe, no embedded comma).
    assert "eligibility|soa" in text
    # The gold column is exported blank for the clinician to fill.
    assert text.splitlines()[1].endswith(",True,")
    assert text.splitlines()[2].endswith(",False,")

    # Simulate the clinician filling in gold labels, then load them back.
    filled = (
        "nct_id,from_version,to_version,changed_fields,"
        "classifier_is_substantial,gold_is_substantial\n"
        "NCT-001,1,2,eligibility|soa,True,True\n"
        "NCT-002,1,2,eligibility|soa,False,True\n"
    )
    (tmp_path / "labels.csv").write_text(filled, encoding="utf-8")  # type: ignore[operator]
    labels = load_labels(path)
    assert labels == {"NCT-001": True, "NCT-002": True}


def test_load_labels_skips_blank_gold(tmp_path: pytest.TempPathFactory) -> None:
    content = (
        "nct_id,from_version,to_version,changed_fields,"
        "classifier_is_substantial,gold_is_substantial\n"
        "NCT-001,1,2,eligibility,True,True\n"
        "NCT-002,1,2,soa,False,\n"  # unlabeled by clinician -> skipped
    )
    path = str(tmp_path / "labels.csv")  # type: ignore[operator]
    (tmp_path / "labels.csv").write_text(content, encoding="utf-8")  # type: ignore[operator]
    labels = load_labels(path)
    assert labels == {"NCT-001": True}


def test_adjudication_report_kappa_and_agreement() -> None:
    """Classifier vs gold over 4 amendments.

    classifier (is_substantial): NCT-1 T, NCT-2 T, NCT-3 F, NCT-4 F
    gold:                        NCT-1 T, NCT-2 F, NCT-3 F, NCT-4 F
    agreement = 3/4 = 0.75 ; n = 4
    po = 0.75
    A(classifier): T=2,F=2 -> 0.5/0.5 ; B(gold): T=1,F=3 -> 0.25/0.75
    pe = 0.5*0.25 + 0.5*0.75 = 0.125 + 0.375 = 0.5
    kappa = (0.75 - 0.5)/(1 - 0.5) = 0.5
    """
    events = [
        _event("NCT-1", True),
        _event("NCT-2", True),
        _event("NCT-3", False),
        _event("NCT-4", False),
    ]
    labels = {"NCT-1": True, "NCT-2": False, "NCT-3": False, "NCT-4": False}
    report = adjudication_report(events, labels)
    assert report["n"] == 4
    assert report["agreement"] == pytest.approx(0.75)
    assert report["kappa"] == pytest.approx(0.5)


def test_adjudication_report_only_scores_labeled_events() -> None:
    """Events without a gold label are excluded from n/agreement/kappa."""
    events = [_event("NCT-1", True), _event("NCT-2", False)]
    labels = {"NCT-1": True}  # NCT-2 not yet adjudicated
    report = adjudication_report(events, labels)
    assert report["n"] == 1
    assert report["agreement"] == pytest.approx(1.0)
