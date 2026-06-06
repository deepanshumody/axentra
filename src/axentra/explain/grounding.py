"""Deterministic grounding — Stage-2 Task 7 (the hard zero-fabrication guarantee).

No LLM, no network: this is a pure regex check.  After the explanation template
is rendered with slot values, ``enforce_grounding`` extracts *every* on-screen
numeric token (bare digits, decimals, percentages, currency) and every NCT id,
then asserts each one is byte-identical to a numeric token drawn from some
ClaimSlot value.  Any ungrounded numeral or NCT id makes it fail closed.

This means: even if the explanation LLM and the NLI judge are both wrong, a
fabricated number can never reach the screen — it is structurally impossible.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from axentra.explain.claims import ClaimSlot

# An NCT id: literally "NCT" followed by exactly 8 digits.
_NCT_RE = re.compile(r"NCT\d{8}")

# A numeric token: optional leading "$", a run of digits that may contain
# internal grouping commas and a single decimal point, with an optional
# trailing "%".  Examples matched whole: "62%", "0.84", "24", "$12,500",
# "$200,000", "1,234.56%".
_NUMERIC_RE = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?")


def render_template(template: str, slots: list[ClaimSlot]) -> str:
    """Substitute every ``{slot_id}`` placeholder in *template* with its value.

    Args:
        template: A sentence with ``{slot_id}`` placeholders and no literal
            numbers (enforced upstream by ``validate_template``).
        slots: The ClaimSlots whose ``value`` strings replace the placeholders.

    Returns:
        The rendered, reader-facing sentence.
    """
    rendered = template
    for slot in slots:
        rendered = rendered.replace("{" + slot.slot_id + "}", slot.value)
    return rendered


def _numeric_tokens(text: str) -> list[str]:
    """Extract every numeric token and NCT id from *text* (order preserved).

    NCT ids are extracted first so their embedded digits are not double-counted
    by the generic numeric matcher.
    """
    tokens: list[str] = list(_NCT_RE.findall(text))
    # Mask out NCT ids before scanning for generic numerals so "NCT01234567"
    # does not also yield the bare token "01234567".
    masked = _NCT_RE.sub(" ", text)
    tokens.extend(_NUMERIC_RE.findall(masked))
    return tokens


def _allowed_tokens(slots: Iterable[ClaimSlot]) -> set[str]:
    """The set of numeric tokens / NCT ids that any slot value legitimises."""
    allowed: set[str] = set()
    for slot in slots:
        allowed.update(_numeric_tokens(slot.value))
    return allowed


def enforce_grounding(rendered: str, slots: list[ClaimSlot]) -> bool:
    """Return True iff every numeral / NCT id in *rendered* is a slot value token.

    Fail-closed: a single ungrounded numeral, percentage, currency amount, or
    NCT id makes the whole sentence ungrounded and returns False.  A sentence
    with no numeric tokens at all is trivially grounded (returns True).

    Args:
        rendered: The fully substituted, reader-facing sentence.
        slots: The ClaimSlots whose values are the only legitimate numbers.

    Returns:
        True when grounded, False otherwise.
    """
    allowed = _allowed_tokens(slots)
    for token in _numeric_tokens(rendered):
        if token not in allowed:
            return False
    return True
