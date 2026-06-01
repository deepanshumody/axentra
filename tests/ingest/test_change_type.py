import csv
from datetime import date
from pathlib import Path

from axentra.ingest.change_type import classify_change
from axentra.types import AmendmentEvent, ChangeCategory

FIXTURE = Path(__file__).parent.parent.parent / "data" / "fixtures" / "adjudicated_diffs.csv"


def _make_event(changed_fields: list[str]) -> AmendmentEvent:
    return AmendmentEvent(
        nct_id="NCT00000000",
        from_version="1",
        to_version="2",
        submitted_date=date(2024, 1, 1),
        changed_fields=changed_fields,
        category=ChangeCategory.OTHER,
        is_substantial=False,
    )


def test_classify_empty_is_administrative_and_not_substantial() -> None:
    category, substantial = classify_change(_make_event([]))
    assert category == ChangeCategory.ADMINISTRATIVE
    assert substantial is False


def test_classify_eligibility_is_substantial() -> None:
    category, substantial = classify_change(_make_event(["eligibility"]))
    assert category == ChangeCategory.ELIGIBILITY
    assert substantial is True


def test_classify_endpoint_dominates_soa_in_mixed_change() -> None:
    category, substantial = classify_change(_make_event(["soa", "endpoint"]))
    assert category == ChangeCategory.ENDPOINT
    assert substantial is True


def test_classify_design_or_phase_is_stats() -> None:
    assert classify_change(_make_event(["design"]))[0] == ChangeCategory.STATS
    assert classify_change(_make_event(["phase"]))[0] == ChangeCategory.STATS


def test_classify_biomarkers_is_eligibility_and_substantial() -> None:
    category, substantial = classify_change(_make_event(["biomarkers"]))
    assert category == ChangeCategory.ELIGIBILITY
    assert substantial is True


def test_classify_biomarkers_with_soa_is_eligibility() -> None:
    category, substantial = classify_change(_make_event(["biomarkers", "soa"]))
    assert category == ChangeCategory.ELIGIBILITY
    assert substantial is True


def test_classifier_agreement_on_adjudicated_diffs_at_least_85_percent() -> None:
    rows: list[dict[str, str]] = []
    with FIXTURE.open(newline="") as fh:
        reader = csv.DictReader(fh)
        rows.extend(reader)

    assert len(rows) >= 20

    correct = 0
    for row in rows:
        fields_raw = row["changed_fields"].strip()
        changed_fields = [f for f in fields_raw.split(";") if f] if fields_raw else []
        event = AmendmentEvent(
            nct_id=row["nct_id"],
            from_version=row["from_version"],
            to_version=row["to_version"],
            submitted_date=date.fromisoformat(row["submitted_date"]),
            changed_fields=changed_fields,
            category=ChangeCategory.OTHER,
            is_substantial=False,
        )
        pred_category, pred_substantial = classify_change(event)
        gold_category = ChangeCategory(row["gold_category"])
        gold_substantial = row["gold_is_substantial"].strip().lower() == "true"
        if pred_category == gold_category and pred_substantial == gold_substantial:
            correct += 1

    agreement = correct / len(rows)
    assert agreement >= 0.85, f"agreement {agreement:.3f} below 0.85 threshold"
