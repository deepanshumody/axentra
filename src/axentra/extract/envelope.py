"""Extraction envelope — LLM-facing contract for structured output.

``ExtractionEnvelope`` is the **flat** Pydantic v2 model the extraction agent
must produce.  Every scalar leaf is wrapped as an ``Extracted*`` model that
carries ``value``, ``evidence_quote``, ``confidence``, and ``is_present``.
Lists are arrays of small flat objects; each list item carries its own
``evidence_quote`` and ``confidence``.

The envelope is the *LLM-facing* contract.  The frozen CTO
(``CanonicalTrialObject``) remains the internal truth; ``envelope_to_cto``
converts one to the other.

``bedrock_safe_schema(model)`` produces a JSON-Schema dict that satisfies
Bedrock's structured-output grammar subset:

* ``$ref`` / ``$defs`` resolved (all definitions inlined).
* Unsupported keywords stripped (``minLength``, ``maxLength``, ``pattern``,
  ``format``, ``minimum``, ``maximum``).
* ``additionalProperties: false`` forced on every object node.
* Result cached by model class name so the per-call overhead is zero.
"""

from __future__ import annotations

import copy
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from axentra.types import Phase

# ---------------------------------------------------------------------------
# Forbidden JSON-Schema keywords for Bedrock's structured-output grammar
# ---------------------------------------------------------------------------

_BEDROCK_FORBIDDEN = frozenset(
    {"minLength", "maxLength", "pattern", "format", "minimum", "maximum"}
)

# ---------------------------------------------------------------------------
# Extracted leaf types  (concrete models; no bare Generic)
# ---------------------------------------------------------------------------


class ExtractedStr(BaseModel):
    """Extracted string leaf.

    Attributes
    ----------
    value:
        The extracted string, or ``None`` when the field is absent.
    evidence_quote:
        Verbatim excerpt from the source text supporting this value.
    confidence:
        Model confidence in [0, 1].
    is_present:
        ``True`` when the field was found in the source text.
    """

    model_config = ConfigDict(frozen=True)

    value: str | None = None
    evidence_quote: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    is_present: bool


class ExtractedInt(BaseModel):
    """Extracted integer leaf."""

    model_config = ConfigDict(frozen=True)

    value: int | None = None
    evidence_quote: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    is_present: bool


class ExtractedBool(BaseModel):
    """Extracted boolean leaf."""

    model_config = ConfigDict(frozen=True)

    value: bool | None = None
    evidence_quote: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    is_present: bool


# ---------------------------------------------------------------------------
# List-item models  (flat; carry their own evidence_quote + confidence)
# ---------------------------------------------------------------------------


class ExtractedBiomarkerItem(BaseModel):
    """One biomarker extracted from the synopsis."""

    model_config = ConfigDict(frozen=True)

    symbol: str
    hgnc_id: str | None = None
    evidence_quote: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)


class ExtractedArmItem(BaseModel):
    """One study arm extracted from the synopsis."""

    model_config = ConfigDict(frozen=True)

    name: str
    arm_type: str
    evidence_quote: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)


class ExtractedEndpointItem(BaseModel):
    """One endpoint extracted from the synopsis."""

    model_config = ConfigDict(frozen=True)

    name: str
    kind: str
    is_primary: bool = False
    evidence_quote: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)


class ExtractedEligibilityItem(BaseModel):
    """One eligibility criterion extracted from the synopsis."""

    model_config = ConfigDict(frozen=True)

    text: str
    is_inclusion: bool = True
    evidence_quote: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)


class ExtractedVisitItem(BaseModel):
    """One schedule-of-assessments visit extracted from the synopsis."""

    model_config = ConfigDict(frozen=True)

    name: str
    day: int
    window_days: int = 0
    procedures: list[str] = Field(default_factory=list)
    evidence_quote: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# ExtractionEnvelope — the LLM-facing flat contract
# ---------------------------------------------------------------------------


class ExtractionEnvelope(BaseModel):
    """Flat extraction envelope returned by the LLM extraction agent.

    Every scalar CTO field is represented here as an ``Extracted*`` leaf.
    List fields (biomarkers, arms, endpoints, eligibility, visits) are arrays
    of small flat objects.

    Design rules
    ------------
    * **Flat** — no recursive nesting that would complicate the Bedrock schema.
    * **No bare generics** — concrete ``ExtractedStr`` / ``ExtractedInt`` /
      ``ExtractedBool`` rather than ``Extracted[T]``.
    * **Bedrock-safe** — after ``bedrock_safe_schema()`` the schema has no
      ``$ref``, no forbidden keywords, and every object has
      ``additionalProperties: false``.
    """

    model_config = ConfigDict(frozen=True)

    # --- identity ---
    nct_id: ExtractedStr

    # --- phase (value is a Phase enum string) ---
    phase: ExtractedStr = Field(
        description=("Study phase; value must be one of: " + ", ".join(p.value for p in Phase))
    )

    # --- indication ---
    indication_text: ExtractedStr
    indication_mesh_id: ExtractedStr

    # --- study design ---
    design_randomized: ExtractedBool
    design_blinding: ExtractedStr
    design_n_arms: ExtractedInt
    design_planned_enrollment: ExtractedInt

    # --- sponsor ---
    sponsor_name: ExtractedStr
    sponsor_class: ExtractedStr

    # --- misc scalars ---
    therapeutic_area: ExtractedStr
    geographies: ExtractedStr  # free-text comma-separated list

    # --- lists ---
    biomarkers: list[ExtractedBiomarkerItem] = Field(default_factory=list)
    arms: list[ExtractedArmItem] = Field(default_factory=list)
    endpoints: list[ExtractedEndpointItem] = Field(default_factory=list)
    eligibility: list[ExtractedEligibilityItem] = Field(default_factory=list)
    visits: list[ExtractedVisitItem] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Schema post-processing helpers
# ---------------------------------------------------------------------------


def _inline_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Resolve all ``$ref`` pointers by inlining ``$defs`` definitions.

    Bedrock's structured-output grammar does not accept ``$ref`` / ``$defs``.
    This function iterates until no ``$ref`` remains.

    Parameters
    ----------
    schema:
        A deep copy of the raw Pydantic JSON-Schema dict (will be mutated
        in-place during recursion).

    Returns
    -------
    dict
        The schema with all ``$ref`` values inlined and ``$defs`` removed.
    """
    defs: dict[str, Any] = schema.pop("$defs", {})

    def _resolve(node: Any) -> Any:  # noqa: ANN401
        if isinstance(node, dict):
            if "$ref" in node:
                ref_path: str = node["$ref"]
                # "#/$defs/ModelName" -> "ModelName"
                def_name = ref_path.split("/")[-1]
                resolved = copy.deepcopy(defs.get(def_name, {}))
                # Merge any sibling keys (e.g. description) into the inlined def
                for k, v in node.items():
                    if k != "$ref":
                        resolved[k] = v
                return _resolve(resolved)
            return {k: _resolve(v) for k, v in node.items()}
        if isinstance(node, list):
            return [_resolve(item) for item in node]
        return node

    resolved: dict[str, Any] = _resolve(schema)

    # If any nested $defs were introduced (e.g. from inlined models that had
    # their own $defs), keep resolving until stable.
    while "$defs" in resolved or _has_ref(resolved):
        nested_defs: dict[str, Any] = resolved.pop("$defs", {})
        defs.update(nested_defs)

        def _resolve2(node: Any) -> Any:  # noqa: ANN401
            if isinstance(node, dict):
                if "$ref" in node:
                    ref_path2: str = node["$ref"]
                    def_name2 = ref_path2.split("/")[-1]
                    resolved2 = copy.deepcopy(defs.get(def_name2, {}))
                    for k, v in node.items():
                        if k != "$ref":
                            resolved2[k] = v
                    return _resolve2(resolved2)
                return {k: _resolve2(v) for k, v in node.items()}
            if isinstance(node, list):
                return [_resolve2(item) for item in node]
            return node

        resolved = _resolve2(resolved)

    return resolved


def _has_ref(node: Any) -> bool:  # noqa: ANN401
    if isinstance(node, dict):
        if "$ref" in node:
            return True
        return any(_has_ref(v) for v in node.values())
    if isinstance(node, list):
        return any(_has_ref(item) for item in node)
    return False


def _strip_forbidden(node: Any) -> Any:  # noqa: ANN401
    """Recursively remove JSON-Schema keywords unsupported by Bedrock."""
    if isinstance(node, dict):
        return {k: _strip_forbidden(v) for k, v in node.items() if k not in _BEDROCK_FORBIDDEN}
    if isinstance(node, list):
        return [_strip_forbidden(item) for item in node]
    return node


def _add_additional_properties_false(node: Any) -> Any:  # noqa: ANN401
    """Recursively set ``additionalProperties: false`` on every object node."""
    if isinstance(node, dict):
        processed = {k: _add_additional_properties_false(v) for k, v in node.items()}
        if processed.get("type") == "object":
            processed["additionalProperties"] = False
        return processed
    if isinstance(node, list):
        return [_add_additional_properties_false(item) for item in node]
    return node


def _inject_phase_enum(schema: dict[str, Any]) -> dict[str, Any]:
    """Inject ``enum`` values for the ``phase.value`` sub-property.

    The ``ExtractionEnvelope.phase`` field is ``ExtractedStr``; its ``value``
    sub-property should be constrained to valid ``Phase`` values so Bedrock's
    grammar enforces the enumeration.

    We annotate the *outer* ``phase`` property's ``value`` sub-field with an
    ``enum`` list.  If the property path doesn't match (e.g. schema structure
    changed) we silently skip — the post-processing pipeline doesn't break.
    """
    phase_values = [p.value for p in Phase]
    try:
        phase_prop = schema["properties"]["phase"]
        if isinstance(phase_prop, dict) and "properties" in phase_prop:
            value_sub = phase_prop["properties"].get("value", {})
            if isinstance(value_sub, dict):
                # Remove anyOf / type and replace with an enum
                value_sub.pop("anyOf", None)
                value_sub.pop("type", None)
                value_sub["enum"] = phase_values
    except (KeyError, TypeError):
        pass
    return schema


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

# Module-level cache: model_name -> processed schema dict
_SCHEMA_CACHE: dict[str, dict[str, Any]] = {}


def bedrock_safe_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Return a Bedrock-safe JSON-Schema dict for *model*.

    Post-processing steps applied to ``model.model_json_schema()``:

    1. Inline all ``$ref`` / resolve ``$defs`` — Bedrock rejects unresolved
       references.
    2. Strip unsupported keywords: ``minLength``, ``maxLength``, ``pattern``,
       ``format``, ``minimum``, ``maximum``.
    3. Force ``additionalProperties: false`` on every ``type: object`` node.
    4. Inject ``enum`` on the ``phase.value`` sub-property.

    The result is cached by model class name, so repeated calls are O(1).

    Parameters
    ----------
    model:
        A Pydantic v2 ``BaseModel`` subclass.

    Returns
    -------
    dict
        A plain dict suitable for ``inputSchema.json`` in a Bedrock tool call.
    """
    key = model.__name__
    if key in _SCHEMA_CACHE:
        return _SCHEMA_CACHE[key]

    raw: dict[str, Any] = copy.deepcopy(model.model_json_schema())

    # 1. Inline $refs / $defs
    schema = _inline_refs(raw)

    # 2. Strip forbidden keywords
    schema = _strip_forbidden(schema)

    # 3. Force additionalProperties:false on all object nodes
    schema = _add_additional_properties_false(schema)

    # 4. Inject phase enum
    schema = _inject_phase_enum(schema)

    _SCHEMA_CACHE[key] = schema
    return schema
