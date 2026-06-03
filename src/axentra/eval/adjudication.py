from __future__ import annotations

import csv
import random

from axentra.types import AmendmentEvent

_CSV_HEADER = [
    "nct_id",
    "from_version",
    "to_version",
    "changed_fields",
    "classifier_is_substantial",
    "gold_is_substantial",
]


def sample_diffs(events: list[AmendmentEvent], n: int, seed: int) -> list[AmendmentEvent]:
    """Deterministic seeded sample of up to ``n`` amendment events.

    Events are first sorted by (nct_id, from_version, to_version) so the input
    order cannot affect the draw, then sampled with ``random.Random(seed)``. If
    ``n`` exceeds the population, all events are returned (still seed-shuffled
    for stable ordering).
    """
    ordered = sorted(events, key=lambda e: (e.nct_id, e.from_version, e.to_version))
    rng = random.Random(seed)
    if n >= len(ordered):
        rng.shuffle(ordered)
        return ordered
    return rng.sample(ordered, n)


def export_for_labeling(sample: list[AmendmentEvent], path: str) -> None:
    """Write the sample to a CSV with a blank ``gold_is_substantial`` column.

    ``changed_fields`` is pipe-joined so it stays inside a single CSV cell.
    """
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(_CSV_HEADER)
        for event in sample:
            writer.writerow(
                [
                    event.nct_id,
                    event.from_version,
                    event.to_version,
                    "|".join(event.changed_fields),
                    str(event.is_substantial),
                    "",  # gold left blank for the clinician
                ]
            )


def _parse_bool(value: str) -> bool:
    return value.strip().lower() in {"true", "1", "yes", "y"}


def load_labels(path: str) -> dict[str, bool]:
    """Read a filled labeling CSV, returning {nct_id: gold_is_substantial}.

    Rows whose ``gold_is_substantial`` cell is blank (not yet adjudicated) are
    skipped, so a partially-labeled file loads cleanly.
    """
    labels: dict[str, bool] = {}
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            gold = (row.get("gold_is_substantial") or "").strip()
            if gold == "":
                continue
            labels[row["nct_id"]] = _parse_bool(gold)
    return labels


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    """Cohen's kappa for two binary raters over paired booleans (hand-rolled).

    kappa = (po - pe) / (1 - pe), where po is observed agreement and pe is the
    chance-expected agreement from the raters' marginals. The degenerate case
    where both raters assign the same single class to every item (pe == 1.0,
    1 - pe == 0) is defined as 1.0 when po == 1.0.
    """
    if len(a) != len(b):
        raise ValueError("rater lists must have equal length")
    n = len(a)
    if n == 0:
        return 0.0

    agree = sum(1 for x, y in zip(a, b, strict=True) if x == y)
    po = agree / n

    a_true = sum(1 for x in a if x) / n
    b_true = sum(1 for y in b if y) / n
    pe = a_true * b_true + (1.0 - a_true) * (1.0 - b_true)

    if pe >= 1.0:
        # Both raters degenerate to one class; perfect-by-definition iff po == 1.
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def adjudication_report(
    events: list[AmendmentEvent],
    labels: dict[str, bool],
) -> dict[str, object]:
    """Compare classifier judgements to gold labels over the labeled events.

    Only events whose nct_id appears in ``labels`` are scored. Returns a dict
    with ``kappa`` (Cohen), ``agreement`` (raw fraction equal), and ``n``
    (number of labeled events). With no labeled events, returns zeros.
    """
    classifier: list[bool] = []
    gold: list[bool] = []
    for event in events:
        if event.nct_id in labels:
            classifier.append(event.is_substantial)
            gold.append(labels[event.nct_id])

    n = len(classifier)
    if n == 0:
        return {"kappa": 0.0, "agreement": 0.0, "n": 0}

    agreement = sum(1 for c, g in zip(classifier, gold, strict=True) if c == g) / n
    kappa = cohen_kappa(classifier, gold)
    return {"kappa": kappa, "agreement": agreement, "n": n}
