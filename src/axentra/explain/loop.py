"""Gated explanation loop — Stage-2 Task 7.

Ties the explanation pieces into the trust-critical pipeline:

    verbalize -> render -> per-claim NLI judge (drop non-entailed)
              -> deterministic enforce_grounding (regenerate-once-then-abstain)

A surviving, fully-grounded sentence carrying at least one numeric claim is
returned as an :class:`ExplainedFlag`.  Otherwise we honestly abstain at the
explanation level with a :class:`DroppedExplanation` — the flag itself still
ships with its raw evidence drawer; only the prose is withheld.

Zero fabricated numbers is guaranteed structurally: a number reaches the screen
only if (a) it came from a Python-built ClaimSlot, (b) the independent judge
entailed its claim, and (c) the deterministic ``enforce_grounding`` regex
confirmed it is byte-identical to a slot value.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from axentra.explain.agent import ExplanationAgent, TemplateError
from axentra.explain.claims import ClaimSlot
from axentra.explain.grounding import enforce_grounding, render_template
from axentra.explain.judge import FaithfulnessJudge
from axentra.types import FlagCandidate

# A slot value is "numeric" if it carries a digit (covers %, $, decimals, NCT).
_HAS_DIGIT_RE = re.compile(r"\d")
# Any leftover ``{slot_id}`` placeholder after substitution.
_LEFTOVER_PLACEHOLDER_RE = re.compile(r"\{[A-Za-z_][A-Za-z0-9_]*\}")

_MAX_ATTEMPTS = 2  # initial attempt + one regeneration.


@dataclass(frozen=True)
class ExplainedFlag:
    """A flag with a grounded, faithfulness-checked reader-facing sentence."""

    flag: FlagCandidate
    sentence: str
    used_slots: list[ClaimSlot]


@dataclass(frozen=True)
class DroppedExplanation:
    """An explanation-level abstention; the flag still ships with raw evidence."""

    flag: FlagCandidate
    reason: str


def _is_numeric(slot: ClaimSlot) -> bool:
    return bool(_HAS_DIGIT_RE.search(slot.value))


def _premise_for(slot: ClaimSlot, flag: FlagCandidate) -> str:
    """Return the cited-passage text backing *slot* (premise for the judge)."""
    for passage in flag.evidence.cited_passages:
        if passage.passage_locator == slot.passage_locator:
            return passage.text
    return ""


def _attempt(
    flag: FlagCandidate,
    slots: list[ClaimSlot],
    agent: ExplanationAgent,
    judge: FaithfulnessJudge,
) -> ExplainedFlag | None:
    """Run one verbalize/judge/ground attempt; return an ExplainedFlag or None.

    ``None`` signals "try again" (or abstain if attempts are exhausted): an
    invalid template, an ungrounded sentence, a leftover placeholder, or no
    surviving numeric claim.
    """
    try:
        result = agent.verbalize(flag, slots)
    except TemplateError:
        return None

    template = str(result["template"])
    by_id = {s.slot_id: s for s in slots}

    # Which provided slots does this template actually reference?
    referenced = [m.group(0)[1:-1] for m in _LEFTOVER_PLACEHOLDER_RE.finditer(template)]
    referenced_slots = [by_id[sid] for sid in referenced if sid in by_id]

    # Per-claim NLI judge: keep only ENTAILED numeric slots; non-numeric slots
    # (no judgeable number) pass through unchanged.
    surviving: list[ClaimSlot] = []
    for slot in referenced_slots:
        if not _is_numeric(slot):
            surviving.append(slot)
            continue
        premise = _premise_for(slot, flag)
        if judge.judge_claim(slot.value, premise) == "ENTAILED":
            surviving.append(slot)

    rendered = render_template(template, surviving)

    # A dropped (non-entailed) slot would leave a literal ``{slot_id}`` behind;
    # never ship a half-substituted sentence.
    if _LEFTOVER_PLACEHOLDER_RE.search(rendered) is not None:
        return None

    # The hard guarantee: every on-screen numeral must be a surviving slot value.
    if not enforce_grounding(rendered, surviving):
        return None

    # An explanation must carry at least one surviving numeric claim to be useful.
    if not any(_is_numeric(s) for s in surviving):
        return None

    return ExplainedFlag(flag=flag, sentence=rendered, used_slots=surviving)


def explain_with_gate(
    flag: FlagCandidate,
    slots: list[ClaimSlot],
    agent: ExplanationAgent,
    judge: FaithfulnessJudge,
) -> ExplainedFlag | DroppedExplanation:
    """Produce a grounded explanation for *flag* or abstain.

    Pipeline: verbalize -> render -> per-claim NLI judge (drop non-entailed) ->
    deterministic ``enforce_grounding``.  A failure regenerates once; a second
    failure abstains.

    Args:
        flag: The FlagCandidate to explain (already decided by the risk engine).
        slots: The pre-formatted ClaimSlots — the only legal source of numbers.
        agent: The explanation agent (Sonnet via the facade).
        judge: The independent faithfulness judge (Haiku via a separate facade).

    Returns:
        An :class:`ExplainedFlag` with a grounded sentence and its surviving
        slots, or a :class:`DroppedExplanation` (the flag still ships with its
        raw evidence drawer).
    """
    for _ in range(_MAX_ATTEMPTS):
        explained = _attempt(flag, slots, agent, judge)
        if explained is not None:
            return explained
    return DroppedExplanation(
        flag=flag,
        reason="No grounded, entailed numeric claim survived after regeneration.",
    )
