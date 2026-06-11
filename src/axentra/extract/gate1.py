"""Gate-1 logic: field reviews + non-mutating correction application.

Gate-1 is the human checkpoint that runs *before* any scoring.  Two pieces:

* :func:`build_gate1_review` filters the per-field reviews down to only those
  that need a human's eyes — anything below the confidence floor, any required
  scalar that was missing, and any field whose evidence quote could not be
  located in the source text.
* :func:`apply_corrections` takes the reviewer's edits and rebuilds a **new**
  frozen :class:`CanonicalTrialObject` via ``model_copy`` — never mutating the
  original.  Touched fields' :class:`ProvenanceRef` flip to ``CORRECTED``; every
  other shown field flips to ``CONFIRMED`` (the reviewer saw and accepted it).

Supported correction paths
---------------------------
``apply_corrections`` accepts a flat ``dict[str, object]`` keyed by dotted path.
The currently supported paths are:

* ``indication.text`` / ``indication.mesh_id``
* ``design.randomized`` / ``design.blinding`` / ``design.n_arms`` /
  ``design.planned_enrollment``
* ``sponsor.name`` / ``sponsor.sponsor_class``
* ``therapeutic_area``
* ``eligibility.<i>.text`` / ``eligibility.<i>.is_inclusion`` (list-item path)

An unsupported path raises ``KeyError`` so a typo can never silently no-op.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from axentra.cto.schema import CanonicalTrialObject
from axentra.types import ApprovalStatus, ProvenanceRef


class ReviewReason(StrEnum):
    """Why a field was surfaced for Gate-1 review."""

    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    REQUIRED_MISSING = "REQUIRED_MISSING"
    QUOTE_UNLOCATABLE = "QUOTE_UNLOCATABLE"


# The set of reasons that always require human attention.
_ATTENTION_REASONS: frozenset[str] = frozenset(
    {
        ReviewReason.LOW_CONFIDENCE,
        ReviewReason.REQUIRED_MISSING,
        ReviewReason.QUOTE_UNLOCATABLE,
    }
)


@dataclass(frozen=True)
class FieldReview:
    """One reviewable field produced by ``envelope_to_cto``.

    Attributes
    ----------
    path:
        Dotted CTO path (e.g. ``"design.n_arms"``).
    value:
        The value placed in the CTO for this field.
    evidence_quote:
        The verbatim source excerpt the model emitted, or ``None``.
    span:
        ``(start, end)`` offsets into the source text, or ``None`` when the
        quote was absent / unlocatable.
    confidence:
        Effective confidence after span-location clamping.
    reason:
        A :class:`ReviewReason` value when the field needs attention, else an
        empty string for clean fields.
    """

    path: str
    value: object
    evidence_quote: str | None
    span: tuple[int, int] | None
    confidence: float
    reason: str


def build_gate1_review(reviews: list[FieldReview], conf_floor: float = 0.75) -> list[FieldReview]:
    """Return the subset of *reviews* that need human attention.

    A field is surfaced when **any** of these hold:

    * its ``reason`` is one of the attention reasons
      (``LOW_CONFIDENCE`` / ``REQUIRED_MISSING`` / ``QUOTE_UNLOCATABLE``), or
    * its ``confidence`` is strictly below *conf_floor*.

    Clean, high-confidence fields are dropped — the reviewer only sees what
    matters.
    """
    surfaced: list[FieldReview] = []
    for review in reviews:
        if review.reason in _ATTENTION_REASONS or review.confidence < conf_floor:
            surfaced.append(review)
    return surfaced


# ---------------------------------------------------------------------------
# apply_corrections — non-mutating rebuild
# ---------------------------------------------------------------------------

# Top-level scalar paths -> the CTO sub-object attribute and its field name.
# (cto_attr, field_name) where the sub-object is itself a frozen model.
_SCALAR_SUBOBJECT_PATHS: dict[str, tuple[str, str]] = {
    "indication.text": ("indication", "text"),
    "indication.mesh_id": ("indication", "mesh_id"),
    "design.randomized": ("design", "randomized"),
    "design.blinding": ("design", "blinding"),
    "design.n_arms": ("design", "n_arms"),
    "design.planned_enrollment": ("design", "planned_enrollment"),
    "sponsor.name": ("sponsor", "name"),
    "sponsor.sponsor_class": ("sponsor", "sponsor_class"),
}

# Top-level scalar paths that live directly on the CTO.
_SCALAR_TOPLEVEL_PATHS: frozenset[str] = frozenset({"therapeutic_area"})

# List-item attribute -> the editable scalar field names on each item.
_LIST_ITEM_FIELDS: dict[str, frozenset[str]] = {
    "eligibility": frozenset({"text", "is_inclusion"}),
}


def apply_corrections(
    cto: CanonicalTrialObject, corrections: dict[str, object]
) -> CanonicalTrialObject:
    """Rebuild a NEW frozen CTO applying *corrections*; never mutate *cto*.

    Each key in *corrections* is a dotted path (see module docstring for the
    supported set).  For every corrected path the field's value is replaced and
    its :class:`ProvenanceRef` is flipped to ``CORRECTED``.  Every *other*
    field that carries a provenance entry is flipped to ``CONFIRMED`` (the
    reviewer saw it at Gate-1 and accepted it as-is).

    Raises
    ------
    KeyError
        If a correction path is not in the supported set.
    """
    touched_paths = set(corrections.keys())
    for path in touched_paths:
        if not _is_supported_path(path):
            raise KeyError(f"Unsupported correction path: {path!r}")

    # 1. Build the per-sub-object value updates from the corrections.
    subobject_updates: dict[str, dict[str, object]] = {}
    toplevel_updates: dict[str, object] = {}
    list_updates: dict[str, dict[int, dict[str, object]]] = {}

    for path, new_value in corrections.items():
        if path in _SCALAR_SUBOBJECT_PATHS:
            attr, field = _SCALAR_SUBOBJECT_PATHS[path]
            subobject_updates.setdefault(attr, {})[field] = new_value
        elif path in _SCALAR_TOPLEVEL_PATHS:
            toplevel_updates[path] = new_value
        else:  # list-item path: "<attr>.<index>.<field>"
            attr, idx_str, field = path.split(".", 2)
            list_updates.setdefault(attr, {}).setdefault(int(idx_str), {})[field] = new_value

    # 2. Rebuild touched sub-objects via nested model_copy.
    cto_updates: dict[str, object] = {}
    for attr, field_updates in subobject_updates.items():
        sub = getattr(cto, attr)
        cto_updates[attr] = sub.model_copy(update=field_updates)

    # 3. Rebuild touched list items via nested model_copy.
    for attr, index_updates in list_updates.items():
        items = list(getattr(cto, attr))
        for idx, field_updates in index_updates.items():
            items[idx] = items[idx].model_copy(update=field_updates)
        cto_updates[attr] = items

    # 4. Top-level scalar updates.
    for path, new_value in toplevel_updates.items():
        cto_updates[path] = new_value

    # 5. Flip provenance approval statuses (rebuild the whole dict, no mutation).
    new_provenance: dict[str, ProvenanceRef] = {}
    for prov_path, ref in cto.provenance.items():
        if prov_path in touched_paths:
            status = ApprovalStatus.CORRECTED
        else:
            status = ApprovalStatus.CONFIRMED
        new_provenance[prov_path] = ref.model_copy(update={"approval_status": status})
    cto_updates["provenance"] = new_provenance

    # 6. One model_copy producing the new frozen CTO.
    return cto.model_copy(update=cto_updates)


def _is_supported_path(path: str) -> bool:
    if path in _SCALAR_SUBOBJECT_PATHS or path in _SCALAR_TOPLEVEL_PATHS:
        return True
    parts = path.split(".")
    if len(parts) == 3:
        attr, idx_str, field = parts
        if attr in _LIST_ITEM_FIELDS and idx_str.isdigit():
            return field in _LIST_ITEM_FIELDS[attr]
    return False
