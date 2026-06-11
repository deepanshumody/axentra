"""Tests for the Explanation agent (Stage-2 Task 6) — TDD: tests first.

The agent prompts the LLM to write ONE reader-facing sentence using only
``{slot_id}`` placeholders for numbers; ``validate_template`` is the deterministic
guard that rejects any literal digit/%/$ outside a placeholder, or an unknown
slot id.  All tests are hermetic via a purpose-built fake LlmClient.
"""

from __future__ import annotations

import pytest

from axentra.explain.claims import ClaimSlot
from axentra.types import (
    ComparatorCohort,
    EvidenceBundle,
    FlagCandidate,
    RiskCategory,
)


def _slot(slot_id: str, value: str) -> ClaimSlot:
    return ClaimSlot(slot_id=slot_id, value=value, passage_locator="p::0")


def _flag() -> FlagCandidate:
    return FlagCandidate(
        flag_id="elg_001",
        category=RiskCategory.ELIGIBILITY_RESTRICTIVENESS,
        rule_or_model_id="elg_restrict_v1",
        comparators=ComparatorCohort(query_fingerprint="fp", members=[]),
        effect_size=0.62,
        calibrated_probability=0.78,
        time_to_amendment_days=180.0,
        evidence=EvidenceBundle(
            comparator_nct_versions=[],
            cited_passages=[],
            cost_mapping={},
            content_hash="deadbeef" * 8,
        ),
    )


# A tiny fake that returns a fixed structured tool input for invoke_tool.
class _FixedToolFake:
    def __init__(self, tool_input: dict[str, object]) -> None:
        self._tool_input = tool_input
        self.calls = 0

    def invoke_tool(
        self,
        system: str,
        user: str,
        tool_schema: dict[str, object],
        tool_name: str,
        *,
        model_id: str,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> dict[str, object]:
        self.calls += 1
        return self._tool_input

    def complete(
        self,
        system: str,
        user: str,
        *,
        model_id: str,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> str:  # pragma: no cover - unused
        return ""


# ---------------------------------------------------------------------------
# validate_template
# ---------------------------------------------------------------------------


class TestValidateTemplate:
    def test_accepts_clean_placeholder_template(self) -> None:
        from axentra.explain.agent import validate_template

        slots = [_slot("amendment_rate", "62%")]
        # Should not raise.
        validate_template("Amended in {amendment_rate} of comparable trials.", slots)

    def test_rejects_literal_percentage_outside_placeholder(self) -> None:
        from axentra.explain.agent import TemplateError, validate_template

        slots = [_slot("amendment_rate", "62%")]
        with pytest.raises(TemplateError):
            validate_template("Amended in 62% of comparable trials.", slots)

    def test_rejects_literal_digit_outside_placeholder(self) -> None:
        from axentra.explain.agent import TemplateError, validate_template

        slots = [_slot("support_n", "24 comparable trials")]
        with pytest.raises(TemplateError):
            validate_template("Across 24 comparable trials.", slots)

    def test_rejects_literal_dollar_outside_placeholder(self) -> None:
        from axentra.explain.agent import TemplateError, validate_template

        slots = [_slot("cost_biopsy", "$12,500")]
        with pytest.raises(TemplateError):
            validate_template("Each biopsy costs $200,000.", slots)

    def test_rejects_unknown_slot_id(self) -> None:
        from axentra.explain.agent import TemplateError, validate_template

        slots = [_slot("amendment_rate", "62%")]
        with pytest.raises(TemplateError):
            validate_template("See {mystery_slot} for details.", slots)


# ---------------------------------------------------------------------------
# ExplanationAgent.verbalize
# ---------------------------------------------------------------------------


class TestVerbalize:
    def test_returns_template_and_used_slot_ids(self) -> None:
        from axentra.explain.agent import ExplanationAgent

        slots = [_slot("amendment_rate", "62%"), _slot("support_n", "24 comparable trials")]
        fake = _FixedToolFake(
            {
                "template": "Amended in {amendment_rate} of {support_n}.",
                "used_slot_ids": ["amendment_rate", "support_n"],
            }
        )
        agent = ExplanationAgent(llm=fake, model_id="anthropic.claude-test")

        result = agent.verbalize(_flag(), slots)

        assert result["template"] == "Amended in {amendment_rate} of {support_n}."
        assert result["used_slot_ids"] == ["amendment_rate", "support_n"]

    def test_raises_when_llm_emits_literal_number(self) -> None:
        """A model that ignores the placeholder rule is rejected by validate_template."""
        from axentra.explain.agent import ExplanationAgent, TemplateError

        slots = [_slot("amendment_rate", "62%")]
        fake = _FixedToolFake(
            {"template": "Amended in 62% of trials.", "used_slot_ids": ["amendment_rate"]}
        )
        agent = ExplanationAgent(llm=fake, model_id="anthropic.claude-test")

        with pytest.raises(TemplateError):
            agent.verbalize(_flag(), slots)
