"""Provenance span location for LLM-extracted fields (Stage-2 Task 3).

The extraction agent returns verbatim ``evidence_quote`` strings.  Python — not
the model — is responsible for locating those quotes in the source text and
turning the resulting character offsets into a :class:`ProvenanceRef`.

Two location strategies, in order:

1. **Exact** — ``str.find`` of the quote in the source text.
2. **Whitespace-normalized fallback** — collapse runs of whitespace in both the
   source and the quote, match in the normalized space, then map the normalized
   offsets back onto the *original* source offsets.  This recovers quotes that
   the model lightly re-spaced (newlines, double spaces) but otherwise copied
   verbatim.

If neither strategy locates the quote the span is ``None``, and
:func:`provenance_ref_for` clamps the field's confidence to ``0.0`` so Gate-1
forces a human review (a fabricated value can never be grounded).
"""

from __future__ import annotations

import re

from axentra.types import ApprovalStatus, ProvenanceRef

# Constants for the user-paste extraction path.
SOURCE_SYSTEM = "user_paste"
EXTRACTOR = "bedrock_extractor"
EXTRACTOR_VERSION = "0.1.0"

_WS_RUN = re.compile(r"\s+")


def locate_span(source_text: str, quote: str | None) -> tuple[int, int] | None:
    """Locate *quote* within *source_text* and return ``(start, end)`` offsets.

    Strategy
    --------
    1. Exact ``str.find``.
    2. Whitespace-normalized fallback: collapse runs of whitespace in both
       strings, match in normalized space, then map the matched normalized span
       back onto the original source offsets.

    Returns
    -------
    tuple[int, int] | None
        Half-open ``[start, end)`` offsets into *source_text* such that the
        located substring corresponds to *quote*, or ``None`` when *quote* is
        ``None``/empty or cannot be located by either strategy.
    """
    if not quote:
        return None

    # 1. Exact match.
    idx = source_text.find(quote)
    if idx != -1:
        return (idx, idx + len(quote))

    # 2. Whitespace-normalized fallback.
    return _locate_span_normalized(source_text, quote)


def _locate_span_normalized(source_text: str, quote: str) -> tuple[int, int] | None:
    """Match *quote* against *source_text* in whitespace-normalized space.

    Builds the normalized source string while recording, for each normalized
    character index, the original source offset it came from.  After locating
    the normalized quote, those recorded offsets map the match back to the
    original (whitespace-rich) source span.
    """
    norm_quote = _WS_RUN.sub(" ", quote).strip()
    if not norm_quote:
        return None

    # Build the normalized source plus a parallel map: for each char in the
    # normalized source, the original index it originated from.
    norm_chars: list[str] = []
    orig_index_of: list[int] = []
    prev_was_space = False
    for i, ch in enumerate(source_text):
        if ch.isspace():
            if prev_was_space:
                continue
            norm_chars.append(" ")
            orig_index_of.append(i)
            prev_was_space = True
        else:
            norm_chars.append(ch)
            orig_index_of.append(i)
            prev_was_space = False

    norm_source = "".join(norm_chars)

    # Search ignoring leading/trailing normalized whitespace boundaries.
    pos = norm_source.find(norm_quote)
    if pos == -1:
        return None

    last_norm = pos + len(norm_quote) - 1
    start_orig = orig_index_of[pos]
    last_orig = orig_index_of[last_norm]
    return (start_orig, last_orig + 1)


def provenance_ref_for(
    field_path: str,
    evidence_quote: str | None,
    confidence: float,
    source_text: str,
    source_doc_id: str,
) -> ProvenanceRef:
    """Build a :class:`ProvenanceRef` for one extracted field.

    The ``passage_locator`` is ``f"{start}:{end}"`` when the quote is locatable,
    otherwise ``None``.  **When the quote cannot be located the confidence is
    clamped to ``0.0``** — an ungrounded value must never carry the model's
    self-reported confidence, and the zero forces Gate-1 review.

    Parameters
    ----------
    field_path:
        Dotted CTO path (e.g. ``"indication.text"``) — used for traceability by
        callers; not stored on the ref itself.
    evidence_quote:
        Verbatim source excerpt the model emitted, or ``None``.
    confidence:
        Model self-reported confidence in ``[0, 1]``.
    source_text:
        Full pasted synopsis the quote should be found in.
    source_doc_id:
        Stable identifier for the pasted document.
    """
    span = locate_span(source_text, evidence_quote)
    if span is None:
        passage_locator: str | None = None
        effective_confidence = 0.0
    else:
        passage_locator = f"{span[0]}:{span[1]}"
        effective_confidence = confidence

    return ProvenanceRef(
        source_system=SOURCE_SYSTEM,
        source_doc_id=source_doc_id,
        source_version=None,
        passage_locator=passage_locator,
        extractor=EXTRACTOR,
        extractor_version=EXTRACTOR_VERSION,
        confidence=effective_confidence,
        approval_status=ApprovalStatus.UNREVIEWED,
    )
