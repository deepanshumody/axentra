"""ClaimSlot builder — Stage-2 Task 5.

The heart of zero-fabrication: numbers travel exclusively through Python-built
ClaimSlots.  The LLM never sees raw floats; it receives pre-formatted strings
and emits {slot_id} placeholders.  No LLM, no network — pure Python.
"""

from __future__ import annotations

from dataclasses import dataclass

from axentra.risk.rules.engine import _cohort_amendment_rate
from axentra.types import FlagCandidate


@dataclass(frozen=True)
class ClaimSlot:
    """A pre-formatted, provenance-tagged claim value.

    Attributes:
        slot_id: Stable identifier used as ``{slot_id}`` placeholder in LLM templates.
        value:   Display-ready string (e.g. "62%", "0.84", "24 comparable trials").
        passage_locator: Locator of the CitedPassage that supports this value.
                         Falls back to the EvidenceBundle content_hash when no
                         specific passage is available.
    """

    slot_id: str
    value: str
    passage_locator: str


def _fallback_locator(flag: FlagCandidate) -> str:
    """Return the first cited-passage locator, or the content_hash sentinel."""
    if flag.evidence.cited_passages:
        return flag.evidence.cited_passages[0].passage_locator
    return flag.evidence.content_hash


def build_claim_slots(flag: FlagCandidate) -> list[ClaimSlot]:
    """Derive all on-screen facts for *flag* as pre-formatted ClaimSlots.

    Rules:
    - ``calibrated_probability`` slot is OMITTED when the field is None
      (never assert an abstained probability).
    - ``time_to_amendment`` slot is OMITTED when ``time_to_amendment_days`` is None.
    - Cost slots are OMITTED when ``evidence.cost_mapping`` is empty.
    - Every slot carries a non-empty ``passage_locator`` drawn from
      ``flag.evidence.cited_passages`` (first entry) or the content_hash sentinel.

    Args:
        flag: The FlagCandidate whose evidence bundle drives all values.

    Returns:
        An ordered list of unique ClaimSlots ready for LLM template substitution.
    """
    fallback = _fallback_locator(flag)

    slots: list[ClaimSlot] = []

    # --- amendment_rate ---
    rate = _cohort_amendment_rate(flag.comparators)
    rate_pct = round(rate * 100)
    slots.append(
        ClaimSlot(
            slot_id="amendment_rate",
            value=f"{rate_pct}%",
            passage_locator=fallback,
        )
    )

    # --- support_n ---
    n = len(flag.comparators.members)
    slots.append(
        ClaimSlot(
            slot_id="support_n",
            value=f"{n} comparable trials",
            passage_locator=fallback,
        )
    )

    # --- effect_size ---
    slots.append(
        ClaimSlot(
            slot_id="effect_size",
            value=f"{flag.effect_size:.2f}",
            passage_locator=fallback,
        )
    )

    # --- calibrated_probability (omit if None) ---
    if flag.calibrated_probability is not None:
        cp_pct = round(flag.calibrated_probability * 100)
        slots.append(
            ClaimSlot(
                slot_id="calibrated_probability",
                value=f"{cp_pct}%",
                passage_locator=fallback,
            )
        )

    # --- time_to_amendment (omit if None) ---
    if flag.time_to_amendment_days is not None:
        days = round(flag.time_to_amendment_days)
        slots.append(
            ClaimSlot(
                slot_id="time_to_amendment",
                value=f"{days} days",
                passage_locator=fallback,
            )
        )

    # --- cost slots (one per procedure) ---
    cost_mapping = flag.evidence.cost_mapping
    if cost_mapping:
        # Pick the cited passage with the highest index as the cost locator, or fallback.
        cost_locator = (
            flag.evidence.cited_passages[-1].passage_locator
            if flag.evidence.cited_passages
            else flag.evidence.content_hash
        )
        for procedure, amount in sorted(cost_mapping.items()):
            # Format as currency: ~$X,XXX (approximate, no cents shown)
            formatted = f"~${amount:,.0f}"
            slots.append(
                ClaimSlot(
                    slot_id=f"cost_{procedure}",
                    value=formatted,
                    passage_locator=cost_locator,
                )
            )

    return slots
