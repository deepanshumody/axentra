"""LLM facade — one swappable client for the whole Phase-2 graph.

Classes
-------
LlmClient       Protocol (runtime-checkable): ``invoke_tool`` + ``complete``.
BedrockLlmClient  Real impl over boto3 ``bedrock-runtime`` Converse API with
                  strict tool-use.
FakeLlmClient   Canned responses for hermetic tests and the offline demo.

Factory
-------
make_llm(settings) -> LlmClient

Pure helper
-----------
_build_converse_request(...)  Returns the full boto3 ``converse`` payload dict
                              so the request shape is unit-testable without AWS.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from axentra.config import Settings


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class LlmClient(Protocol):
    """Minimal LLM contract used across the Phase-2 graph nodes."""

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
        """Call the model with strict tool-use and return the tool's ``input`` dict."""
        ...

    def complete(
        self,
        system: str,
        user: str,
        *,
        model_id: str,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> str:
        """Call the model in plain-text mode and return the assistant reply."""
        ...


# ---------------------------------------------------------------------------
# Pure request-builder (unit-testable without AWS)
# ---------------------------------------------------------------------------


def _build_converse_request(
    system: str,
    user: str,
    tool_schema: dict[str, object],
    tool_name: str,
    model_id: str,
    max_tokens: int,
    temperature: float,
) -> dict[str, object]:
    """Build the full boto3 ``converse`` keyword-argument dict.

    Keeps the AWS request shape out of the ``BedrockLlmClient`` method body so
    it can be unit-tested independently without a real boto3 client.
    """
    return {
        "modelId": model_id,
        "system": [{"text": system}],
        "messages": [{"role": "user", "content": [{"text": user}]}],
        "inferenceConfig": {
            "maxTokens": max_tokens,
            "temperature": temperature,
        },
        "toolConfig": {
            "tools": [
                {
                    "toolSpec": {
                        "name": tool_name,
                        "inputSchema": {"json": tool_schema},
                    }
                }
            ],
            "toolChoice": {"tool": {"name": tool_name}},
        },
    }


# ---------------------------------------------------------------------------
# Real Bedrock implementation
# ---------------------------------------------------------------------------


class BedrockLlmClient:
    """AWS Bedrock Converse API client with strict tool-use for ``invoke_tool``.

    Parameters
    ----------
    region:
        AWS region string (e.g. ``"us-east-1"``).
    client:
        Optional pre-constructed boto3 ``bedrock-runtime`` client (typed
        ``object`` to avoid a hard boto3 import here; the mypy override covers
        boto3 at call sites).  Created lazily on first use if not provided.
    """

    def __init__(self, region: str = "us-east-1", client: object = None) -> None:
        self._region = region
        self._client: object = client  # None -> created lazily

    def _get_client(self) -> object:
        if self._client is None:
            import boto3

            self._client = boto3.client("bedrock-runtime", region_name=self._region)
        return self._client

    # ------------------------------------------------------------------
    # invoke_tool — strict tool-use via Converse API
    # ------------------------------------------------------------------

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
        """Invoke the model with strict tool-use; return the tool's ``input`` dict."""
        boto_client = self._get_client()
        request = _build_converse_request(
            system=system,
            user=user,
            tool_schema=tool_schema,
            tool_name=tool_name,
            model_id=model_id,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        response: dict[str, object] = boto_client.converse(**request)  # type: ignore[attr-defined]
        return _extract_tool_input(response, tool_name)

    # ------------------------------------------------------------------
    # complete — plain-text generation via Converse API
    # ------------------------------------------------------------------

    def complete(
        self,
        system: str,
        user: str,
        *,
        model_id: str,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> str:
        """Call the model in plain-text mode and return the assistant reply text."""
        boto_client = self._get_client()
        response: dict[str, object] = boto_client.converse(  # type: ignore[attr-defined]
            modelId=model_id,
            system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": user}]}],
            inferenceConfig={
                "maxTokens": max_tokens,
                "temperature": temperature,
            },
        )
        output = response.get("output", {})
        if not isinstance(output, dict):
            raise ValueError("Unexpected Bedrock response: 'output' is not a dict")
        message = output.get("message", {})
        if not isinstance(message, dict):
            raise ValueError("Unexpected Bedrock response: 'output.message' is not a dict")
        content = message.get("content", [])
        if not isinstance(content, list) or not content:
            raise ValueError("Unexpected Bedrock response: 'output.message.content' is empty")
        first = content[0]
        if not isinstance(first, dict):
            raise ValueError("Unexpected Bedrock response: first content block is not a dict")
        text = first.get("text", "")
        if not isinstance(text, str):
            raise ValueError("Unexpected Bedrock response: 'text' is not a string")
        return text


def _extract_tool_input(response: dict[str, object], tool_name: str) -> dict[str, object]:
    """Pull the ``toolUse.input`` dict out of a Converse response.

    Raises ``ValueError`` with a clear message if the expected structure is
    absent, so callers get an actionable error rather than a cryptic KeyError.
    """
    if "output" not in response:
        raise ValueError("Bedrock response missing 'output' dict")
    output = response["output"]
    if not isinstance(output, dict):
        raise ValueError("Bedrock response 'output' is not a dict")
    message = output.get("message", {})
    if not isinstance(message, dict):
        raise ValueError("Bedrock response missing 'output.message' dict")
    content_blocks = message.get("content", [])
    if not isinstance(content_blocks, list):
        raise ValueError("Bedrock response 'output.message.content' is not a list")
    for block in content_blocks:
        if not isinstance(block, dict):
            continue
        tool_use = block.get("toolUse")
        if not isinstance(tool_use, dict):
            continue
        if tool_use.get("name") == tool_name:
            tool_input = tool_use.get("input")
            if not isinstance(tool_input, dict):
                raise ValueError(f"toolUse.input for '{tool_name}' is not a dict: {tool_input!r}")
            return tool_input
    raise ValueError(
        f"No toolUse block for tool '{tool_name}' found in Bedrock response. "
        f"Content blocks: {content_blocks!r}"
    )


# ---------------------------------------------------------------------------
# Fake implementation (hermetic tests + offline demo)
# ---------------------------------------------------------------------------


class FakeLlmClient:
    """Canned-response LLM client for hermetic tests and the offline demo.

    Parameters
    ----------
    tool_responses:
        Mapping ``{tool_name: input_dict}`` returned by ``invoke_tool``.
        If ``None`` an empty dict is used; accessing an absent key raises a
        descriptive ``KeyError``.
    completions:
        Mapping ``{key: text}`` consulted by ``complete``.  The key is derived
        from ``user[:64]`` (first 64 chars) so tests can register a canned reply
        per prompt prefix.  If no key matches, a default echo string is
        returned.
    """

    def __init__(
        self,
        tool_responses: dict[str, dict[str, object]] | None = None,
        completions: dict[str, str] | None = None,
    ) -> None:
        self._tool_responses: dict[str, dict[str, object]] = tool_responses or {}
        self._completions: dict[str, str] = completions or {}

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
        """Return the canned ``tool_responses[tool_name]`` dict.

        Raises ``KeyError`` with a descriptive message when no canned response
        is registered for ``tool_name``.
        """
        if tool_name not in self._tool_responses:
            registered = list(self._tool_responses.keys())
            raise KeyError(
                f"FakeLlmClient has no canned response for tool '{tool_name}'. "
                f"Registered tools: {registered}. "
                "Pass the response via FakeLlmClient(tool_responses={tool_name!r: ...})."
            )
        return self._tool_responses[tool_name]

    def complete(
        self,
        system: str,
        user: str,
        *,
        model_id: str,
        max_tokens: int = 4096,
        temperature: float = 0.0,
    ) -> str:
        """Return a canned completion or an echo string.

        Looks up ``completions`` by the first 64 chars of ``user``.  Falls back
        to ``"[FakeLlmClient echo] " + user[:120]`` so callers always get a
        string without needing to pre-register every prompt.
        """
        key = user[:64]
        if key in self._completions:
            return self._completions[key]
        return f"[FakeLlmClient echo] {user[:120]}"


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def make_llm(settings: Settings) -> LlmClient:
    """Return a ``BedrockLlmClient`` when ``settings.use_bedrock`` else ``FakeLlmClient``.

    The returned object satisfies the ``LlmClient`` Protocol and can be passed
    to any Stage-2 agent without further branching.
    """
    if settings.use_bedrock:
        return BedrockLlmClient(region=settings.bedrock_region)
    return FakeLlmClient()
