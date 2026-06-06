"""BedrockExtractor — the extraction agent (Stage-2 Task 4).

Thin orchestration over the :class:`~axentra.llm.client.LlmClient` facade:

1. Build the Bedrock-safe tool schema from :class:`ExtractionEnvelope`.
2. Call ``llm.invoke_tool`` with strict tool-use (tool name ``emit_cto``).
3. Validate the returned dict into an :class:`ExtractionEnvelope`.
4. Convert it to a frozen CTO + per-field reviews via ``envelope_to_cto``.

The agent never decides risk or invents numbers — it only structures free text
into the frozen CTO with grounded provenance.  With a ``FakeLlmClient`` the
whole path runs offline (no AWS).
"""

from __future__ import annotations

from axentra.cto.schema import CanonicalTrialObject
from axentra.extract.envelope import ExtractionEnvelope, bedrock_safe_schema
from axentra.extract.gate1 import FieldReview
from axentra.extract.to_cto import envelope_to_cto
from axentra.llm.client import LlmClient

_TOOL_NAME = "emit_cto"

_SYSTEM_PROMPT = (
    "You are a clinical-trial protocol extraction agent. Read the pasted "
    "synopsis and call the emit_cto tool to return a structured extraction "
    "envelope. For every field, copy a VERBATIM evidence_quote from the source "
    "text that supports the value, set is_present truthfully, and give an "
    "honest confidence in [0, 1]. Never invent a value or a quote: if a field "
    "is not stated in the text, set value to null, is_present to false, "
    "confidence to 0, and evidence_quote to null."
)


class BedrockExtractor:
    """Structured extraction of a pasted synopsis into a frozen CTO.

    Parameters
    ----------
    llm:
        Any object satisfying the :class:`LlmClient` protocol
        (``BedrockLlmClient`` in production, ``FakeLlmClient`` in tests).
    model_id:
        The Bedrock model id passed through to ``invoke_tool``.
    """

    def __init__(self, llm: LlmClient, model_id: str) -> None:
        self._llm = llm
        self._model_id = model_id

    def extract(self, text: str) -> tuple[CanonicalTrialObject, list[FieldReview]]:
        """Extract *text* into ``(cto_unreviewed, reviews)``.

        Raises
        ------
        pydantic.ValidationError
            If the model's tool output does not validate against
            :class:`ExtractionEnvelope`.
        """
        tool_schema = bedrock_safe_schema(ExtractionEnvelope)
        raw = self._llm.invoke_tool(
            system=_SYSTEM_PROMPT,
            user=text,
            tool_schema=tool_schema,
            tool_name=_TOOL_NAME,
            model_id=self._model_id,
        )
        envelope = ExtractionEnvelope.model_validate(raw)
        return envelope_to_cto(envelope, text)
