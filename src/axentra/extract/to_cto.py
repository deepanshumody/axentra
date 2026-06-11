"""``envelope_to_cto`` — flat LLM envelope -> frozen CanonicalTrialObject.

Mirrors :func:`axentra.ingest.ctgov.to_cto`: the CTO and all its nested frozen
sub-models are constructed in a **single** call, never mutated afterwards.

For every field we:

1. Build a :class:`ProvenanceRef` via :func:`provenance_ref_for`, which locates
   the evidence quote and clamps confidence to ``0.0`` when unlocatable.
2. Emit a :class:`FieldReview` recording the value, span, effective confidence,
   and a :class:`ReviewReason` (or ``""`` when clean):
   * ``REQUIRED_MISSING`` — a required scalar the model marked absent; the CTO
     gets a typed default (e.g. ``0`` / ``""`` / ``False``), never a guess.
   * ``QUOTE_UNLOCATABLE`` — a value was given but its quote isn't in the
     source text (confidence clamped to ``0``).
   * ``LOW_CONFIDENCE`` — effective confidence below the floor.

The returned CTO is fully UNREVIEWED; Gate-1 (``build_gate1_review`` +
``apply_corrections``) turns it into a CONFIRMED/CORRECTED object before scoring.
"""

from __future__ import annotations

from axentra.cto.schema import (
    Arm,
    Biomarker,
    CanonicalTrialObject,
    EligibilityCriterion,
    Endpoint,
    Indication,
    ScheduleOfAssessments,
    Sponsor,
    StudyDesign,
    Visit,
)
from axentra.extract.envelope import (
    ExtractedBool,
    ExtractedInt,
    ExtractedStr,
    ExtractionEnvelope,
)
from axentra.extract.gate1 import FieldReview, ReviewReason
from axentra.extract.provenance import provenance_ref_for
from axentra.types import Phase, ProvenanceRef

# Default doc id for a pasted synopsis (no external identifier yet).
_DEFAULT_DOC_ID = "user_paste"

# Confidence floor used to tag LOW_CONFIDENCE reviews. Mirrors the Gate-1 floor.
_CONF_FLOOR = 0.75


def envelope_to_cto(
    envelope: ExtractionEnvelope, source_text: str
) -> tuple[CanonicalTrialObject, list[FieldReview]]:
    """Build a frozen CTO + per-field reviews from a flat extraction envelope.

    Returns ``(cto_unreviewed, reviews)`` where every ProvenanceRef is
    UNREVIEWED and *reviews* is the complete per-field list (Gate-1 filters it).
    """
    reviews: list[FieldReview] = []
    provenance: dict[str, ProvenanceRef] = {}

    def _record(
        path: str,
        value: object,
        quote: str | None,
        confidence: float,
        *,
        required: bool,
        is_present: bool,
    ) -> None:
        """Build the ProvenanceRef + FieldReview for one scalar field."""
        ref = provenance_ref_for(
            field_path=path,
            evidence_quote=quote,
            confidence=confidence,
            source_text=source_text,
            source_doc_id=_DEFAULT_DOC_ID,
        )
        provenance[path] = ref
        span: tuple[int, int] | None = None
        if ref.passage_locator is not None:
            start_s, end_s = ref.passage_locator.split(":")
            span = (int(start_s), int(end_s))

        reason = _reason_for(
            required=required,
            is_present=is_present,
            quote=quote,
            span=span,
            effective_confidence=ref.confidence,
        )
        reviews.append(
            FieldReview(
                path=path,
                value=value,
                evidence_quote=quote,
                span=span,
                confidence=ref.confidence,
                reason=reason,
            )
        )

    # --- phase (required) ---
    phase = _coerce_phase(envelope.phase)
    _record(
        "phase",
        phase.value,
        envelope.phase.evidence_quote,
        envelope.phase.confidence,
        required=True,
        is_present=envelope.phase.is_present,
    )

    # --- indication ---
    indication = Indication(
        text=_str_default(envelope.indication_text),
        mesh_id=envelope.indication_mesh_id.value,
    )
    _record(
        "indication.text",
        indication.text,
        envelope.indication_text.evidence_quote,
        envelope.indication_text.confidence,
        required=True,
        is_present=envelope.indication_text.is_present,
    )
    _record(
        "indication.mesh_id",
        indication.mesh_id,
        envelope.indication_mesh_id.evidence_quote,
        envelope.indication_mesh_id.confidence,
        required=False,
        is_present=envelope.indication_mesh_id.is_present,
    )

    # --- study design ---
    design = StudyDesign(
        randomized=_bool_default(envelope.design_randomized),
        blinding=_str_default(envelope.design_blinding, default="NONE"),
        n_arms=_int_default(envelope.design_n_arms),
        planned_enrollment=envelope.design_planned_enrollment.value,
    )
    _record(
        "design.randomized",
        design.randomized,
        envelope.design_randomized.evidence_quote,
        envelope.design_randomized.confidence,
        required=True,
        is_present=envelope.design_randomized.is_present,
    )
    _record(
        "design.blinding",
        design.blinding,
        envelope.design_blinding.evidence_quote,
        envelope.design_blinding.confidence,
        required=True,
        is_present=envelope.design_blinding.is_present,
    )
    _record(
        "design.n_arms",
        design.n_arms,
        envelope.design_n_arms.evidence_quote,
        envelope.design_n_arms.confidence,
        required=True,
        is_present=envelope.design_n_arms.is_present,
    )
    _record(
        "design.planned_enrollment",
        design.planned_enrollment,
        envelope.design_planned_enrollment.evidence_quote,
        envelope.design_planned_enrollment.confidence,
        required=False,
        is_present=envelope.design_planned_enrollment.is_present,
    )

    # --- sponsor ---
    sponsor = Sponsor(
        name=_str_default(envelope.sponsor_name),
        sponsor_class=_str_default(envelope.sponsor_class),
    )
    _record(
        "sponsor.name",
        sponsor.name,
        envelope.sponsor_name.evidence_quote,
        envelope.sponsor_name.confidence,
        required=False,
        is_present=envelope.sponsor_name.is_present,
    )
    _record(
        "sponsor.sponsor_class",
        sponsor.sponsor_class,
        envelope.sponsor_class.evidence_quote,
        envelope.sponsor_class.confidence,
        required=False,
        is_present=envelope.sponsor_class.is_present,
    )

    # --- therapeutic_area (oncology default for this product) ---
    therapeutic_area = envelope.therapeutic_area.value or "oncology"
    _record(
        "therapeutic_area",
        therapeutic_area,
        envelope.therapeutic_area.evidence_quote,
        envelope.therapeutic_area.confidence,
        required=False,
        is_present=envelope.therapeutic_area.is_present,
    )

    # --- lists ---
    biomarkers: list[Biomarker] = []
    for i, item in enumerate(envelope.biomarkers):
        biomarkers.append(Biomarker(symbol=item.symbol, hgnc_id=item.hgnc_id))
        _record(
            f"biomarkers.{i}.symbol",
            item.symbol,
            item.evidence_quote,
            item.confidence,
            required=False,
            is_present=True,
        )

    arms: list[Arm] = []
    for i, arm in enumerate(envelope.arms):
        arms.append(Arm(name=arm.name, arm_type=arm.arm_type))
        _record(
            f"arms.{i}.name",
            arm.name,
            arm.evidence_quote,
            arm.confidence,
            required=False,
            is_present=True,
        )

    endpoints: list[Endpoint] = []
    for i, ep in enumerate(envelope.endpoints):
        endpoints.append(Endpoint(name=ep.name, kind=ep.kind, is_primary=ep.is_primary))
        _record(
            f"endpoints.{i}.name",
            ep.name,
            ep.evidence_quote,
            ep.confidence,
            required=False,
            is_present=True,
        )

    eligibility: list[EligibilityCriterion] = []
    for i, crit in enumerate(envelope.eligibility):
        eligibility.append(
            EligibilityCriterion(text=crit.text, is_inclusion=crit.is_inclusion, structured=None)
        )
        _record(
            f"eligibility.{i}.text",
            crit.text,
            crit.evidence_quote,
            crit.confidence,
            required=False,
            is_present=True,
        )

    visits: list[Visit] = []
    for i, visit in enumerate(envelope.visits):
        visits.append(
            Visit(
                name=visit.name,
                day=visit.day,
                window_days=visit.window_days,
                procedures=list(visit.procedures),
            )
        )
        _record(
            f"visits.{i}.name",
            visit.name,
            visit.evidence_quote,
            visit.confidence,
            required=False,
            is_present=True,
        )

    geographies = _split_geographies(envelope.geographies.value)
    _record(
        "geographies",
        geographies,
        envelope.geographies.evidence_quote,
        envelope.geographies.confidence,
        required=False,
        is_present=envelope.geographies.is_present,
    )

    cto = CanonicalTrialObject(
        nct_id=envelope.nct_id.value,
        phase=phase,
        indication=indication,
        biomarkers=biomarkers,
        design=design,
        arms=arms,
        endpoints=endpoints,
        eligibility=eligibility,
        soa=ScheduleOfAssessments(visits=visits),
        sponsor=sponsor,
        geographies=geographies,
        therapeutic_area=therapeutic_area,
        design_date=None,
        provenance=provenance,
    )
    return cto, reviews


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _reason_for(
    *,
    required: bool,
    is_present: bool,
    quote: str | None,
    span: tuple[int, int] | None,
    effective_confidence: float,
) -> str:
    """Classify a field into a ReviewReason (or "" when clean)."""
    if required and not is_present:
        return ReviewReason.REQUIRED_MISSING
    # A quote was given but could not be located in the source text.
    if quote is not None and span is None:
        return ReviewReason.QUOTE_UNLOCATABLE
    if effective_confidence < _CONF_FLOOR:
        return ReviewReason.LOW_CONFIDENCE
    return ""


def _coerce_phase(leaf: ExtractedStr) -> Phase:
    """Coerce an ExtractedStr into a Phase, defaulting to NA when invalid."""
    if leaf.value is None:
        return Phase.NA
    try:
        return Phase(leaf.value)
    except ValueError:
        return Phase.NA


def _str_default(leaf: ExtractedStr, default: str = "") -> str:
    return leaf.value if leaf.value is not None else default


def _int_default(leaf: ExtractedInt, default: int = 0) -> int:
    return leaf.value if leaf.value is not None else default


def _bool_default(leaf: ExtractedBool, default: bool = False) -> bool:
    return leaf.value if leaf.value is not None else default


def _split_geographies(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]
