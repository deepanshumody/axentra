"""Graph state + serde — Stage-2 Task 8.

The LangGraph checkpointer serialises state with msgpack, so the
:class:`CopilotState` TypedDict stores every Pydantic object as a plain
``model_dump()`` dict (JSON/msgpack-safe).  The frozen Pydantic models are
reconstructed *only* at each Phase-1 call boundary via the ``*_from_state``
helpers, and re-dumped via the ``*_to_state`` helpers before being written back
into the state — so no mutable Pydantic instance ever lives in the checkpoint.

This keeps the audit unit (the checkpoint) a pure, serialisable record while the
deterministic Phase-1 brain (``RiskEngine.assess``, ``EvidenceLedger.sign_run``)
always sees genuine frozen objects.
"""

from __future__ import annotations

from typing import TypedDict

from axentra.cto.schema import CanonicalTrialObject
from axentra.types import Abstention, FlagCandidate


class CopilotState(TypedDict, total=False):
    """Per-session graph state (one thread == one session).

    Every Pydantic value is stored as a ``model_dump()`` dict so the LangGraph
    checkpointer can serialise it.  ``total=False`` because nodes populate keys
    incrementally as the run advances through the fixed edges.

    Keys
    ----
    source_text:
        The pasted free-text synopsis (the only input).
    cto:
        The draft / confirmed CanonicalTrialObject as a ``model_dump()`` dict.
    field_reviews:
        The Gate-1 ``FieldReview`` records (as plain dicts) the extractor
        surfaced for human attention.
    corrections:
        The human's Gate-1 edits (dotted-path -> new value), supplied on resume.
    flags:
        The FlagCandidate list (as dicts) — produced ONLY by ``RiskEngine.assess``.
    abstentions:
        The Abstention list (as dicts) from the same assess call (preserved).
    trust_summary:
        The ``slice_mask`` node's TrustSummary (as a dict) over the injected
        backtest, or ``None`` before that node runs.
    explained:
        The per-surviving-flag explanation outcomes (ExplainedFlag /
        DroppedExplanation rendered to dicts).
    accepted_flag_ids:
        The Gate-2 human acceptance decision, supplied on resume.
    run_manifest:
        The signed RunManifest (as a dict) stamped by ``finalize``.
    """

    source_text: str
    cto: dict[str, object] | None
    field_reviews: list[dict[str, object]]
    corrections: dict[str, object]
    flags: list[dict[str, object]]
    abstentions: list[dict[str, object]]
    trust_summary: dict[str, object] | None
    explained: list[dict[str, object]]
    accepted_flag_ids: list[str]
    run_manifest: dict[str, object] | None


# ---------------------------------------------------------------------------
# serde — reconstruct frozen Pydantic at each Phase-1 call boundary
# ---------------------------------------------------------------------------


def cto_to_state(cto: CanonicalTrialObject) -> dict[str, object]:
    """Dump a frozen CTO to a checkpoint-safe dict (JSON/msgpack mode)."""
    return cto.model_dump(mode="json")


def cto_from_state(data: dict[str, object]) -> CanonicalTrialObject:
    """Reconstruct a FROZEN CanonicalTrialObject from its state dict."""
    return CanonicalTrialObject.model_validate(data)


def flag_to_state(flag: FlagCandidate) -> dict[str, object]:
    """Dump a FlagCandidate to a checkpoint-safe dict."""
    return flag.model_dump(mode="json")


def flag_from_state(data: dict[str, object]) -> FlagCandidate:
    """Reconstruct a FlagCandidate from its state dict."""
    return FlagCandidate.model_validate(data)


def abstention_to_state(abstention: Abstention) -> dict[str, object]:
    """Dump an Abstention to a checkpoint-safe dict."""
    return abstention.model_dump(mode="json")


def abstention_from_state(data: dict[str, object]) -> Abstention:
    """Reconstruct an Abstention from its state dict."""
    return Abstention.model_validate(data)
