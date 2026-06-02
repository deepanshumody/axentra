"""Structured version diffing: compare two CTO field projections.

Compares stable per-field projections of two CTO versions and emits an
:class:`AmendmentEvent` whose ``from_version``/``to_version`` are the supplied
VERSION LABELS (not dates). ``category``/``is_substantial`` are left at neutral
defaults here; Task 7 (``classify_change``) refines them from ``changed_fields``.
"""

from __future__ import annotations

from datetime import date

from axentra.cto.schema import CanonicalTrialObject
from axentra.types import AmendmentEvent, ChangeCategory


def _eligibility_projection(
    cto: CanonicalTrialObject,
) -> list[tuple[str, bool, dict[str, object] | None]]:
    return [(e.text, e.is_inclusion, e.structured) for e in cto.eligibility]


def _biomarkers_projection(cto: CanonicalTrialObject) -> list[tuple[str, str | None]]:
    return [(b.symbol, b.hgnc_id) for b in cto.biomarkers]


def _endpoint_projection(cto: CanonicalTrialObject) -> list[tuple[str, str, bool]]:
    return [(e.name, e.kind, e.is_primary) for e in cto.endpoints]


def _soa_projection(cto: CanonicalTrialObject) -> list[tuple[str, int, int, tuple[str, ...]]]:
    return [(v.name, v.day, v.window_days, tuple(v.procedures)) for v in cto.soa.visits]


def _arms_projection(cto: CanonicalTrialObject) -> list[tuple[str, str]]:
    return [(a.name, a.arm_type) for a in cto.arms]


def _design_projection(cto: CanonicalTrialObject) -> tuple[bool, str, int, int | None]:
    d = cto.design
    return (d.randomized, d.blinding, d.n_arms, d.planned_enrollment)


def diff_versions(
    prev: CanonicalTrialObject,
    curr: CanonicalTrialObject,
    prev_version: str,
    curr_version: str,
    submitted_date: date,
) -> AmendmentEvent:
    """Diff two CTO versions into an :class:`AmendmentEvent` with version labels.

    Parameters
    ----------
    prev:
        The earlier CTO version.
    curr:
        The later CTO version.
    prev_version:
        A version label string (e.g. ``"1"``), NOT a date.
    curr_version:
        A version label string (e.g. ``"2"``), NOT a date.
    submitted_date:
        The date the amendment was submitted.

    Returns
    -------
    AmendmentEvent
        An event with ``from_version``/``to_version`` set to the supplied
        labels and ``changed_fields`` listing each CTO field path that differs.
        ``category`` defaults to :attr:`~axentra.types.ChangeCategory.OTHER`
        and ``is_substantial`` defaults to ``False``; Task 7
        (``classify_change``) refines these from ``changed_fields``.
    """
    changed_fields: list[str] = []

    if _eligibility_projection(prev) != _eligibility_projection(curr):
        changed_fields.append("eligibility")
    if _biomarkers_projection(prev) != _biomarkers_projection(curr):
        changed_fields.append("biomarkers")
    if _endpoint_projection(prev) != _endpoint_projection(curr):
        changed_fields.append("endpoint")
    if _soa_projection(prev) != _soa_projection(curr):
        changed_fields.append("soa")
    if _arms_projection(prev) != _arms_projection(curr):
        changed_fields.append("arms")
    if _design_projection(prev) != _design_projection(curr):
        changed_fields.append("design")
    if (prev.indication.text, prev.indication.mesh_id) != (
        curr.indication.text,
        curr.indication.mesh_id,
    ):
        changed_fields.append("indication")
    if prev.phase != curr.phase:
        changed_fields.append("phase")

    return AmendmentEvent(
        nct_id=curr.nct_id or prev.nct_id or "",
        from_version=prev_version,
        to_version=curr_version,
        submitted_date=submitted_date,
        changed_fields=changed_fields,
        category=ChangeCategory.OTHER,
        is_substantial=False,
    )
