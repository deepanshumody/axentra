"""Independent faithfulness judge — Stage-2 Task 7.

A SEPARATE, cheaper model (Haiku via the facade) acts as an NLI judge: given
only a (claim, premise) pair — information isolation, no flag context — it
returns ENTAILED / NOT_ENTAILED / UNSUPPORTED.  We sample k=3 and take the
strict majority; a three-way split fails safe to UNSUPPORTED.

Running a different model with isolated inputs prevents the explanation model
from rubber-stamping its own output.
"""

from __future__ import annotations

from collections import Counter

from axentra.llm.client import LlmClient

_TOOL_NAME = "emit_verdict"
_K = 3

VERDICTS = frozenset({"ENTAILED", "NOT_ENTAILED", "UNSUPPORTED"})

_SYSTEM_PROMPT = (
    "You are a strict natural-language-inference judge. You are given a PREMISE "
    "(a cited passage) and a CLAIM (a sentence). Decide whether the premise "
    "entails the claim. Respond by calling emit_verdict with one of: "
    "ENTAILED (the premise clearly supports the claim), NOT_ENTAILED (the "
    "premise contradicts or does not support the claim), or UNSUPPORTED (the "
    "premise lacks the information needed to judge). Judge ONLY the given "
    "premise and claim — use no outside knowledge."
)

_TOOL_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "verdict": {
            "type": "string",
            "enum": sorted(VERDICTS),
            "description": "The NLI verdict for the (premise, claim) pair.",
        },
    },
    "required": ["verdict"],
    "additionalProperties": False,
}


class FaithfulnessJudge:
    """Majority-of-k independent NLI judge over (claim, premise) pairs.

    Parameters
    ----------
    llm:
        An :class:`LlmClient` — in production a SEPARATE facade instance bound
        to the cheaper judge model; a fake in tests.
    model_id:
        The judge model id passed through to ``invoke_tool``.
    """

    def __init__(self, llm: LlmClient, model_id: str) -> None:
        self._llm = llm
        self._model_id = model_id

    def _build_user_prompt(self, claim: str, premise: str) -> str:
        return f"PREMISE:\n{premise}\n\nCLAIM:\n{claim}\n\nDoes the premise entail the claim?"

    def _one_verdict(self, claim: str, premise: str) -> str:
        raw = self._llm.invoke_tool(
            system=_SYSTEM_PROMPT,
            user=self._build_user_prompt(claim, premise),
            tool_schema=_TOOL_SCHEMA,
            tool_name=_TOOL_NAME,
            model_id=self._model_id,
        )
        verdict = raw.get("verdict")
        if not isinstance(verdict, str) or verdict not in VERDICTS:
            raise ValueError(
                f"Judge returned an invalid verdict {verdict!r}; "
                f"expected one of {sorted(VERDICTS)}."
            )
        return verdict

    def judge_claim(self, claim: str, premise: str) -> str:
        """Return the strict-majority verdict over k=3 independent judge calls.

        Args:
            claim: The hypothesis sentence to test.
            premise: The cited-passage text the claim must be entailed by.

        Returns:
            One of ``"ENTAILED"``, ``"NOT_ENTAILED"``, ``"UNSUPPORTED"``.  A
            three-way split (no strict majority) fails safe to ``"UNSUPPORTED"``.

        Raises:
            ValueError: If any judge call returns a verdict outside the enum.
        """
        votes = [self._one_verdict(claim, premise) for _ in range(_K)]
        verdict, count = Counter(votes).most_common(1)[0]
        if count * 2 <= _K:
            # No strict majority (e.g. a three-way split): fail safe.
            return "UNSUPPORTED"
        return verdict
