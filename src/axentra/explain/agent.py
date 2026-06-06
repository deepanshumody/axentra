"""Explanation agent — Stage-2 Task 6.

The LLM (Sonnet via the facade) writes ONE reader-facing sentence using only
``{slot_id}`` placeholders for any number.  It is told to emit NO literal
digit/%/$ outside a placeholder; ``validate_template`` is the deterministic
guard that enforces that contract and rejects unknown slot ids.

The agent never sees raw floats and never emits a value — only wording.  With a
``FakeLlmClient`` the whole path runs offline (no AWS).
"""

from __future__ import annotations

import re

from axentra.explain.claims import ClaimSlot
from axentra.llm.client import LlmClient
from axentra.types import FlagCandidate

_TOOL_NAME = "emit_explanation"

# Any literal digit, percent sign, or dollar sign is forbidden OUTSIDE a
# ``{placeholder}``.  Numbers must travel only through slot values.
_FORBIDDEN_LITERAL_RE = re.compile(r"[0-9%$]")

# Matches a ``{slot_id}`` placeholder (slot ids are identifier-like).
_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")

_SYSTEM_PROMPT = (
    "You are a clinical-trial risk explanation writer. Write EXACTLY ONE short, "
    "reader-facing sentence explaining the flagged amendment risk. You are given "
    "a set of claim slots, each with a slot_id. For EVERY number, percentage, "
    "dollar amount, or trial id you reference, you MUST use a {slot_id} "
    "placeholder taken from the provided slots — never write a literal digit, "
    "'%', or '$'. Call the emit_explanation tool with the template sentence and "
    "the list of slot_ids you used. Use only slot_ids from the provided list."
)

_TOOL_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "template": {
            "type": "string",
            "description": (
                "One reader-facing sentence using {slot_id} placeholders for "
                "every number; no literal digits, %, or $."
            ),
        },
        "used_slot_ids": {
            "type": "array",
            "items": {"type": "string"},
            "description": "The slot_ids referenced by the template.",
        },
    },
    "required": ["template", "used_slot_ids"],
    "additionalProperties": False,
}


class TemplateError(ValueError):
    """Raised when an explanation template violates the placeholder-only rule."""


def validate_template(template: str, slots: list[ClaimSlot]) -> None:
    """Validate that *template* obeys the zero-literal-number contract.

    Rejects (by raising :class:`TemplateError`) a template that:

    - contains a literal digit, ``%``, or ``$`` OUTSIDE a ``{slot_id}``
      placeholder, or
    - references a ``{slot_id}`` that is not present in *slots*.

    Args:
        template: The candidate sentence with ``{slot_id}`` placeholders.
        slots: The ClaimSlots whose ids are the only legal placeholders.

    Raises:
        TemplateError: On any literal number outside a placeholder or any
            unknown slot id.
    """
    known_ids = {s.slot_id for s in slots}
    for referenced in _PLACEHOLDER_RE.findall(template):
        if referenced not in known_ids:
            raise TemplateError(
                f"Template references unknown slot id {referenced!r}. "
                f"Known slot ids: {sorted(known_ids)}."
            )

    # Strip every placeholder, then any literal digit/%/$ left behind is illegal.
    stripped = _PLACEHOLDER_RE.sub("", template)
    match = _FORBIDDEN_LITERAL_RE.search(stripped)
    if match is not None:
        raise TemplateError(
            f"Template contains a literal {match.group()!r} outside a placeholder. "
            "All numbers must use {slot_id} placeholders."
        )


class ExplanationAgent:
    """Verbalize a FlagCandidate into a placeholder-only template via the LLM.

    Parameters
    ----------
    llm:
        Any object satisfying the :class:`LlmClient` protocol
        (``BedrockLlmClient`` in production, a fake in tests).
    model_id:
        The Bedrock model id passed through to ``invoke_tool``.
    """

    def __init__(self, llm: LlmClient, model_id: str) -> None:
        self._llm = llm
        self._model_id = model_id

    def _build_user_prompt(self, flag: FlagCandidate, slots: list[ClaimSlot]) -> str:
        slot_lines = "\n".join(f"- {{{s.slot_id}}} = {s.value}" for s in slots)
        return (
            f"Risk category: {flag.category.value}\n"
            f"Available claim slots (use the {{slot_id}} form, not the value):\n"
            f"{slot_lines}\n\n"
            "Write one sentence explaining the amendment risk using these "
            "placeholders for all numbers."
        )

    def verbalize(self, flag: FlagCandidate, slots: list[ClaimSlot]) -> dict[str, object]:
        """Return ``{"template": str, "used_slot_ids": list[str]}`` for *flag*.

        The returned template is validated by :func:`validate_template`; an
        offending template raises :class:`TemplateError`.

        Args:
            flag: The FlagCandidate being explained.
            slots: The ClaimSlots available as placeholders.

        Returns:
            The structured explanation dict from the LLM tool call.

        Raises:
            TemplateError: If the LLM emits a template with a literal number or
                an unknown slot id.
        """
        raw = self._llm.invoke_tool(
            system=_SYSTEM_PROMPT,
            user=self._build_user_prompt(flag, slots),
            tool_schema=_TOOL_SCHEMA,
            tool_name=_TOOL_NAME,
            model_id=self._model_id,
        )
        template = raw.get("template")
        if not isinstance(template, str):
            raise TemplateError(f"Explanation tool returned a non-string template: {template!r}")
        used_raw = raw.get("used_slot_ids", [])
        if not isinstance(used_raw, list):
            raise TemplateError(f"Explanation tool returned non-list used_slot_ids: {used_raw!r}")
        used_slot_ids = [str(sid) for sid in used_raw]

        validate_template(template, slots)
        return {"template": template, "used_slot_ids": used_slot_ids}
