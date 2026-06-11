"""Tests for the independent faithfulness judge (Stage-2 Task 7) — TDD: tests first.

``judge_claim`` runs an independent, cheaper judge model k=3 times over only
(claim, premise) and returns the MAJORITY verdict.  All tests are hermetic via a
sequence-returning fake LlmClient.
"""

from __future__ import annotations

import pytest


class _SequenceJudgeFake:
    """A fake LlmClient that returns a queued verdict per invoke_tool call."""

    def __init__(self, verdicts: list[str]) -> None:
        self._verdicts = list(verdicts)
        self.calls = 0
        self.seen_users: list[str] = []
        self.seen_systems: list[str] = []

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
        self.seen_users.append(user)
        self.seen_systems.append(system)
        verdict = self._verdicts[self.calls]
        self.calls += 1
        return {"verdict": verdict}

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


class TestJudgeClaim:
    def test_returns_unanimous_verdict(self) -> None:
        from axentra.explain.judge import FaithfulnessJudge

        fake = _SequenceJudgeFake(["ENTAILED", "ENTAILED", "ENTAILED"])
        judge = FaithfulnessJudge(llm=fake, model_id="anthropic.claude-haiku")

        verdict = judge.judge_claim("Amended in 62% of trials.", "62% of trials were amended.")

        assert verdict == "ENTAILED"
        assert fake.calls == 3

    def test_returns_majority_over_three(self) -> None:
        """2 ENTAILED, 1 NOT_ENTAILED -> ENTAILED."""
        from axentra.explain.judge import FaithfulnessJudge

        fake = _SequenceJudgeFake(["ENTAILED", "NOT_ENTAILED", "ENTAILED"])
        judge = FaithfulnessJudge(llm=fake, model_id="anthropic.claude-haiku")

        verdict = judge.judge_claim("claim", "premise")

        assert verdict == "ENTAILED"

    def test_majority_not_entailed(self) -> None:
        from axentra.explain.judge import FaithfulnessJudge

        fake = _SequenceJudgeFake(["NOT_ENTAILED", "NOT_ENTAILED", "ENTAILED"])
        judge = FaithfulnessJudge(llm=fake, model_id="anthropic.claude-haiku")

        verdict = judge.judge_claim("claim", "premise")

        assert verdict == "NOT_ENTAILED"

    def test_three_way_split_has_no_majority_returns_unsupported(self) -> None:
        """No verdict reaches a strict majority -> fail-safe UNSUPPORTED."""
        from axentra.explain.judge import FaithfulnessJudge

        fake = _SequenceJudgeFake(["ENTAILED", "NOT_ENTAILED", "UNSUPPORTED"])
        judge = FaithfulnessJudge(llm=fake, model_id="anthropic.claude-haiku")

        verdict = judge.judge_claim("claim", "premise")

        assert verdict == "UNSUPPORTED"

    def test_premise_and_claim_are_isolated_in_prompt(self) -> None:
        """The judge sees only (claim, premise) — information isolation."""
        from axentra.explain.judge import FaithfulnessJudge

        fake = _SequenceJudgeFake(["ENTAILED", "ENTAILED", "ENTAILED"])
        judge = FaithfulnessJudge(llm=fake, model_id="anthropic.claude-haiku")

        judge.judge_claim("THE_CLAIM_TOKEN", "THE_PREMISE_TOKEN")

        assert all("THE_CLAIM_TOKEN" in u for u in fake.seen_users)
        assert all("THE_PREMISE_TOKEN" in u for u in fake.seen_users)

    def test_invalid_verdict_raises(self) -> None:
        from axentra.explain.judge import FaithfulnessJudge

        fake = _SequenceJudgeFake(["MAYBE", "ENTAILED", "ENTAILED"])
        judge = FaithfulnessJudge(llm=fake, model_id="anthropic.claude-haiku")

        with pytest.raises(ValueError):
            judge.judge_claim("claim", "premise")
