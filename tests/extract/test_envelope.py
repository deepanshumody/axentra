"""Tests for ExtractionEnvelope and bedrock_safe_schema (Task 2).

All tests are hermetic (no AWS, no DB).

TDD order
---------
1. Extracted leaf models validate correctly.
2. ExtractionEnvelope with list items validates.
3. bedrock_safe_schema strips forbidden keywords everywhere in the schema.
4. bedrock_safe_schema forces additionalProperties:false on every object node.
5. bedrock_safe_schema enum on phase leaf.
6. bedrock_safe_schema has no unresolved $ref (all refs inlined / $defs gone).
7. bedrock_safe_schema is cached (same object identity on repeated calls).
"""

from __future__ import annotations

import json

# ---------------------------------------------------------------------------
# Helper: recursively collect all nested dict nodes
# ---------------------------------------------------------------------------


def _all_dicts(obj: object) -> list[dict[str, object]]:
    """Return every dict reachable within *obj* (including obj itself)."""
    result: list[dict[str, object]] = []
    if isinstance(obj, dict):
        result.append(obj)  # type: ignore[arg-type]
        for v in obj.values():
            result.extend(_all_dicts(v))
    elif isinstance(obj, list):
        for item in obj:
            result.extend(_all_dicts(item))
    return result


def _all_keys(obj: object) -> set[str]:
    """Return the set of all dict keys reachable within *obj*."""
    return {k for d in _all_dicts(obj) for k in d}


# ---------------------------------------------------------------------------
# 1. Extracted leaf models
# ---------------------------------------------------------------------------


def test_extracted_str_validates() -> None:
    from axentra.extract.envelope import ExtractedStr

    leaf = ExtractedStr(
        value="NSCLC",
        evidence_quote="patients with NSCLC",
        confidence=0.92,
        is_present=True,
    )
    assert leaf.value == "NSCLC"
    assert leaf.confidence == 0.92
    assert leaf.is_present is True


def test_extracted_int_validates() -> None:
    from axentra.extract.envelope import ExtractedInt

    leaf = ExtractedInt(value=240, evidence_quote="240 patients", confidence=0.85, is_present=True)
    assert leaf.value == 240


def test_extracted_bool_validates() -> None:
    from axentra.extract.envelope import ExtractedBool

    leaf = ExtractedBool(value=True, evidence_quote="randomized", confidence=0.99, is_present=True)
    assert leaf.value is True


def test_extracted_str_absent_value() -> None:
    """value=None is valid when is_present=False."""
    from axentra.extract.envelope import ExtractedStr

    leaf = ExtractedStr(value=None, evidence_quote=None, confidence=0.0, is_present=False)
    assert leaf.value is None
    assert leaf.is_present is False


# ---------------------------------------------------------------------------
# 2. ExtractionEnvelope validates with lists
# ---------------------------------------------------------------------------


def test_extraction_envelope_validates_with_lists() -> None:
    from axentra.extract.envelope import (
        ExtractedArmItem,
        ExtractedBiomarkerItem,
        ExtractedBool,
        ExtractedEligibilityItem,
        ExtractedEndpointItem,
        ExtractedInt,
        ExtractedStr,
        ExtractedVisitItem,
        ExtractionEnvelope,
    )

    env = ExtractionEnvelope(
        nct_id=ExtractedStr(
            value="NCT12345678",
            evidence_quote="NCT12345678",
            confidence=1.0,
            is_present=True,
        ),
        phase=ExtractedStr(
            value="PHASE_2",
            evidence_quote="Phase 2",
            confidence=0.95,
            is_present=True,
        ),
        indication_text=ExtractedStr(
            value="NSCLC",
            evidence_quote="non-small cell lung cancer",
            confidence=0.9,
            is_present=True,
        ),
        indication_mesh_id=ExtractedStr(
            value=None,
            evidence_quote=None,
            confidence=0.0,
            is_present=False,
        ),
        design_randomized=ExtractedBool(
            value=True,
            evidence_quote="randomized controlled trial",
            confidence=0.95,
            is_present=True,
        ),
        design_blinding=ExtractedStr(
            value="DOUBLE_BLIND",
            evidence_quote="double-blind",
            confidence=0.9,
            is_present=True,
        ),
        design_n_arms=ExtractedInt(
            value=2,
            evidence_quote="two treatment arms",
            confidence=0.88,
            is_present=True,
        ),
        design_planned_enrollment=ExtractedInt(
            value=240,
            evidence_quote="240 patients",
            confidence=0.85,
            is_present=True,
        ),
        sponsor_name=ExtractedStr(
            value="Pharma Inc",
            evidence_quote="Pharma Inc",
            confidence=0.97,
            is_present=True,
        ),
        sponsor_class=ExtractedStr(
            value="INDUSTRY",
            evidence_quote="industry sponsor",
            confidence=0.92,
            is_present=True,
        ),
        therapeutic_area=ExtractedStr(
            value="Oncology",
            evidence_quote="oncology",
            confidence=0.99,
            is_present=True,
        ),
        geographies=ExtractedStr(
            value="US, EU",
            evidence_quote="United States and European Union",
            confidence=0.8,
            is_present=True,
        ),
        biomarkers=[
            ExtractedBiomarkerItem(
                symbol="EGFR",
                hgnc_id="3236",
                evidence_quote="EGFR-mutated",
                confidence=0.95,
            ),
        ],
        arms=[
            ExtractedArmItem(
                name="Treatment A",
                arm_type="EXPERIMENTAL",
                evidence_quote="experimental arm",
                confidence=0.9,
            ),
        ],
        endpoints=[
            ExtractedEndpointItem(
                name="PFS",
                kind="EFFICACY",
                is_primary=True,
                evidence_quote="primary endpoint: PFS",
                confidence=0.97,
            ),
        ],
        eligibility=[
            ExtractedEligibilityItem(
                text="ECOG PS 0-1",
                is_inclusion=True,
                evidence_quote="ECOG performance status 0 or 1",
                confidence=0.9,
            ),
        ],
        visits=[
            ExtractedVisitItem(
                name="Baseline",
                day=1,
                window_days=0,
                procedures=["ECG", "CBC"],
                evidence_quote="Baseline visit at Day 1",
                confidence=0.88,
            ),
        ],
    )

    assert env.phase.value == "PHASE_2"
    assert len(env.biomarkers) == 1
    assert env.biomarkers[0].symbol == "EGFR"
    assert len(env.arms) == 1
    assert len(env.endpoints) == 1
    assert env.endpoints[0].is_primary is True
    assert len(env.eligibility) == 1
    assert len(env.visits) == 1
    assert env.visits[0].procedures == ["ECG", "CBC"]


# ---------------------------------------------------------------------------
# 3. bedrock_safe_schema strips forbidden keywords
# ---------------------------------------------------------------------------

_FORBIDDEN_KEYWORDS = {"minLength", "maxLength", "pattern", "format", "minimum", "maximum"}


def test_bedrock_safe_schema_strips_forbidden_keywords() -> None:
    from axentra.extract.envelope import ExtractionEnvelope, bedrock_safe_schema

    schema = bedrock_safe_schema(ExtractionEnvelope)

    # Serialize to JSON and back to catch any nested occurrences
    schema_json = json.dumps(schema)
    for kw in _FORBIDDEN_KEYWORDS:
        assert f'"{kw}"' not in schema_json, (
            f"Forbidden keyword '{kw}' found in Bedrock-safe schema"
        )


# ---------------------------------------------------------------------------
# 4. additionalProperties:false on every object node
# ---------------------------------------------------------------------------


def test_bedrock_safe_schema_additional_properties_false_everywhere() -> None:
    from axentra.extract.envelope import ExtractionEnvelope, bedrock_safe_schema

    schema = bedrock_safe_schema(ExtractionEnvelope)

    for node in _all_dicts(schema):
        if node.get("type") == "object":
            assert node.get("additionalProperties") is False, (
                f"Object node missing additionalProperties:false: {list(node.keys())}"
            )


# ---------------------------------------------------------------------------
# 5. enum on the phase leaf
# ---------------------------------------------------------------------------


def test_bedrock_safe_schema_phase_has_enum() -> None:
    from axentra.extract.envelope import ExtractionEnvelope, bedrock_safe_schema

    schema = bedrock_safe_schema(ExtractionEnvelope)

    # Find the phase property's 'value' sub-schema which should carry enum
    phase_prop = schema.get("properties", {}).get("phase", {})
    assert isinstance(phase_prop, dict), "phase property missing from schema"

    # Recursively find any 'enum' key under phase_prop
    def _find_enum(obj: object) -> list[object] | None:
        if isinstance(obj, dict):
            if "enum" in obj:
                return obj["enum"]  # type: ignore[return-value]
            for v in obj.values():
                found = _find_enum(v)
                if found is not None:
                    return found
        elif isinstance(obj, list):
            for item in obj:
                found = _find_enum(item)
                if found is not None:
                    return found
        return None

    enum_values = _find_enum(phase_prop)
    assert enum_values is not None, "No 'enum' found under the 'phase' property in the schema"
    assert "PHASE_2" in enum_values, f"Expected 'PHASE_2' in phase enum, got {enum_values}"


# ---------------------------------------------------------------------------
# 6. No unresolved $ref
# ---------------------------------------------------------------------------


def test_bedrock_safe_schema_no_dollar_ref() -> None:
    from axentra.extract.envelope import ExtractionEnvelope, bedrock_safe_schema

    schema = bedrock_safe_schema(ExtractionEnvelope)
    schema_json = json.dumps(schema)
    assert '"$ref"' not in schema_json, "Unresolved $ref found in Bedrock-safe schema"


# ---------------------------------------------------------------------------
# 7. Caching: same dict object returned on repeated calls
# ---------------------------------------------------------------------------


def test_bedrock_safe_schema_is_cached() -> None:
    from axentra.extract.envelope import ExtractionEnvelope, bedrock_safe_schema

    first = bedrock_safe_schema(ExtractionEnvelope)
    second = bedrock_safe_schema(ExtractionEnvelope)
    assert first is second, "bedrock_safe_schema should return the same cached object"
