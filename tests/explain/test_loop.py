"""Tests for the gated explanation loop (Stage-2 Task 7) — TDD: tests first.

``explain_with_gate`` ties together: verbalize -> render -> per-claim NLI judge
(drop non-entailed) -> deterministic enforce_grounding (regenerate-once-then-
abstain). A surviving grounded sentence with >=1 numeric slot yields an
ExplainedFlag; otherwise a DroppedExplanation (the flag still ships with its raw
evidence drawer).

All tests are hermetic via purpose-built fake LlmClients.
"""

from __future__ import annotations

from axentra.explain.agent import ExplanationAgent
from axentra.explain.claims import ClaimSlot
from axentra.explain.judge import FaithfulnessJudge
from axentra.types import (
    CitedPassage,
    ComparatorCohort,
    EvidenceBundle,
    FlagCandidate,
    RiskCategory,
)

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class _ScriptedAgentFake:
    """Fake LlmClient for the ExplanationAgent: returns queued templates."""

    def __init__(self, templates: list[dict[str, object]]) -> None:
        self._templates = list(templates)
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
        idx = min(self.calls, len(self._templates) - 1)
        self.calls += 1
        return self._templates[idx]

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


class _ConstantJudgeFake:
    """Fake LlmClient for the FaithfulnessJudge: always the same verdict."""

    def __init__(self, verdict: str) -> None:
        self._verdict = verdict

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
        return {"verdict": self._verdict}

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
# Fixtures
# ---------------------------------------------------------------------------


def _flag() -> FlagCandidate:
    cohort = ComparatorCohort(query_fingerprint="fp", members=[])
    return FlagCandidate(
        flag_id="elg_001",
        category=RiskCategory.ELIGIBILITY_RESTRICTIVENESS,
        rule_or_model_id="elg_restrict_v1",
        comparators=cohort,
        effect_size=0.62,
        calibrated_probability=0.78,
        time_to_amendment_days=180.0,
        evidence=EvidenceBundle(
            comparator_nct_versions=[],
            cited_passages=[
                CitedPassage(
                    source_system="pubmed",
                    source_doc_id="doc_1",
                    passage_locator="p::0",
                    text="62% of comparable trials were amended.",
                )
            ],
            cost_mapping={},
            content_hash="deadbeef" * 8,
        ),
    )


def _slots() -> list[ClaimSlot]:
    return [
        ClaimSlot(slot_id="amendment_rate", value="62%", passage_locator="p::0"),
        ClaimSlot(slot_id="support_n", value="24 comparable trials", passage_locator="p::0"),
    ]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestExplainWithGate:
    def test_happy_path_returns_explained_flag(self) -> None:
        """Clean template + ENTAILED judge -> grounded ExplainedFlag."""
        from axentra.explain.loop import ExplainedFlag, explain_with_gate

        agent_fake = _ScriptedAgentFake(
            [
                {
                    "template": "Amended in {amendment_rate} of {support_n}.",
                    "used_slot_ids": ["amendment_rate", "support_n"],
                }
            ]
        )
        agent = ExplanationAgent(llm=agent_fake, model_id="sonnet")
        judge = FaithfulnessJudge(llm=_ConstantJudgeFake("ENTAILED"), model_id="haiku")

        result = explain_with_gate(_flag(), _slots(), agent, judge)

        assert isinstance(result, ExplainedFlag)
        assert result.sentence == "Amended in 62% of 24 comparable trials."
        assert {s.slot_id for s in result.used_slots} == {"amendment_rate", "support_n"}

    def test_all_not_entailed_drops_explanation(self) -> None:
        """Judge rejects every claim -> no numeric slot survives -> DroppedExplanation."""
        from axentra.explain.loop import DroppedExplanation, explain_with_gate

        agent_fake = _ScriptedAgentFake(
            [
                {
                    "template": "Amended in {amendment_rate} of {support_n}.",
                    "used_slot_ids": ["amendment_rate", "support_n"],
                }
            ]
        )
        agent = ExplanationAgent(llm=agent_fake, model_id="sonnet")
        judge = FaithfulnessJudge(llm=_ConstantJudgeFake("NOT_ENTAILED"), model_id="haiku")

        result = explain_with_gate(_flag(), _slots(), agent, judge)

        assert isinstance(result, DroppedExplanation)
        assert result.flag is not None

    def test_invalid_template_both_attempts_abstains(self) -> None:
        """Agent emits an unknown-slot template twice -> regenerate once -> abstain."""
        from axentra.explain.loop import DroppedExplanation, explain_with_gate

        agent_fake = _ScriptedAgentFake(
            [
                {
                    "template": "Rate is {amendment_rate} and {ghost}.",
                    "used_slot_ids": ["amendment_rate", "ghost"],
                },
                {
                    "template": "Rate is {amendment_rate} and {ghost}.",
                    "used_slot_ids": ["amendment_rate", "ghost"],
                },
            ]
        )
        agent = ExplanationAgent(llm=agent_fake, model_id="sonnet")
        judge = FaithfulnessJudge(llm=_ConstantJudgeFake("ENTAILED"), model_id="haiku")

        result = explain_with_gate(_flag(), _slots(), agent, judge)

        # Unknown slot id -> TemplateError on both attempts -> abstain.
        assert isinstance(result, DroppedExplanation)
        assert agent_fake.calls == 2

    def test_regenerate_recovers_grounded_sentence(self) -> None:
        """First template is invalid (unknown slot); the regenerated one is clean."""
        from axentra.explain.loop import ExplainedFlag, explain_with_gate

        slots = [
            ClaimSlot(slot_id="amendment_rate", value="62%", passage_locator="p::0"),
        ]
        agent_fake = _ScriptedAgentFake(
            [
                # First attempt: references an unknown slot id -> TemplateError.
                {
                    "template": "Rate is {amendment_rate} of {unknown_id}.",
                    "used_slot_ids": ["amendment_rate", "unknown_id"],
                },
                # Second attempt: clean, fully grounded.
                {
                    "template": "Rate is {amendment_rate}.",
                    "used_slot_ids": ["amendment_rate"],
                },
            ]
        )
        agent = ExplanationAgent(llm=agent_fake, model_id="sonnet")
        judge = FaithfulnessJudge(llm=_ConstantJudgeFake("ENTAILED"), model_id="haiku")

        result = explain_with_gate(_flag(), slots, agent, judge)

        assert isinstance(result, ExplainedFlag)
        assert result.sentence == "Rate is 62%."
        assert agent_fake.calls == 2

    def test_dropped_numeric_claim_leaves_no_leftover_and_abstains(self) -> None:
        """One claim NOT_ENTAILED -> its number must not survive -> regen -> abstain."""
        from axentra.explain.loop import DroppedExplanation, explain_with_gate

        # Single numeric slot, judged NOT_ENTAILED on every attempt.
        slots = [
            ClaimSlot(slot_id="amendment_rate", value="62%", passage_locator="p::0"),
        ]
        agent_fake = _ScriptedAgentFake(
            [
                {"template": "Rate is {amendment_rate}.", "used_slot_ids": ["amendment_rate"]},
                {"template": "Rate is {amendment_rate}.", "used_slot_ids": ["amendment_rate"]},
            ]
        )
        agent = ExplanationAgent(llm=agent_fake, model_id="sonnet")
        judge = FaithfulnessJudge(llm=_ConstantJudgeFake("NOT_ENTAILED"), model_id="haiku")

        result = explain_with_gate(_flag(), slots, agent, judge)

        assert isinstance(result, DroppedExplanation)
