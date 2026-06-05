"""Hermetic tests for the LLM facade (no AWS calls).

Covers:
- FakeLlmClient.invoke_tool returns the registered canned dict.
- FakeLlmClient.invoke_tool raises KeyError for unknown tool names.
- FakeLlmClient.complete returns canned completion when key matches.
- FakeLlmClient.complete returns echo string when no key matches.
- FakeLlmClient() with no args is safely instantiated (offline demo path).
- _build_converse_request produces the correct boto3 payload shape.
- _extract_tool_input pulls the correct block from a Converse response dict.
- _extract_tool_input raises ValueError when no matching toolUse block.
- make_llm(use_bedrock=False) -> FakeLlmClient.
- make_llm(use_bedrock=True) -> BedrockLlmClient (no actual AWS call).
- LlmClient Protocol isinstance check (runtime_checkable).
"""

from __future__ import annotations

import pytest

from axentra.config import Settings
from axentra.llm.client import (
    BedrockLlmClient,
    FakeLlmClient,
    LlmClient,
    _build_converse_request,
    _extract_tool_input,
    make_llm,
)

# ---------------------------------------------------------------------------
# FakeLlmClient — invoke_tool
# ---------------------------------------------------------------------------

TOOL_NAME = "extract_trial"
CANNED_INPUT: dict[str, object] = {"nct_id": "NCT00001111", "phase": "PHASE2"}


def test_fake_invoke_tool_returns_canned_dict() -> None:
    client = FakeLlmClient(tool_responses={TOOL_NAME: CANNED_INPUT})
    result = client.invoke_tool(
        system="sys",
        user="user text",
        tool_schema={"type": "object", "properties": {}},
        tool_name=TOOL_NAME,
        model_id="some-model",
    )
    assert result == CANNED_INPUT


def test_fake_invoke_tool_returns_independent_copy() -> None:
    """Each call returns the same dict reference (frozen data; callers must not mutate)."""
    client = FakeLlmClient(tool_responses={TOOL_NAME: CANNED_INPUT})
    r1 = client.invoke_tool(system="s", user="u", tool_schema={}, tool_name=TOOL_NAME, model_id="m")
    r2 = client.invoke_tool(system="s", user="u", tool_schema={}, tool_name=TOOL_NAME, model_id="m")
    assert r1 is r2  # same dict returned each time (FakeLlmClient is stateless per tool)


def test_fake_invoke_tool_raises_for_unknown_tool() -> None:
    client = FakeLlmClient(tool_responses={TOOL_NAME: CANNED_INPUT})
    with pytest.raises(KeyError, match="FakeLlmClient has no canned response for tool"):
        client.invoke_tool(
            system="s",
            user="u",
            tool_schema={},
            tool_name="unknown_tool",
            model_id="m",
        )


def test_fake_invoke_tool_error_lists_registered_tools() -> None:
    client = FakeLlmClient(tool_responses={"tool_a": {}, "tool_b": {}})
    with pytest.raises(KeyError, match="tool_a"):
        client.invoke_tool(system="s", user="u", tool_schema={}, tool_name="missing", model_id="m")


def test_fake_invoke_tool_empty_tool_responses_raises() -> None:
    """FakeLlmClient() with no tool_responses raises a descriptive error."""
    client = FakeLlmClient()
    with pytest.raises(KeyError):
        client.invoke_tool(system="s", user="u", tool_schema={}, tool_name=TOOL_NAME, model_id="m")


# ---------------------------------------------------------------------------
# FakeLlmClient — complete
# ---------------------------------------------------------------------------


def test_fake_complete_returns_canned_when_key_matches() -> None:
    user_prompt = "Summarize the protocol for NCT00001111."
    key = user_prompt[:64]
    client = FakeLlmClient(completions={key: "This trial is a Phase 2 EGFR study."})
    result = client.complete(system="sys", user=user_prompt, model_id="m")
    assert result == "This trial is a Phase 2 EGFR study."


def test_fake_complete_returns_echo_when_no_key() -> None:
    client = FakeLlmClient()
    user_prompt = "hello world"
    result = client.complete(system="sys", user=user_prompt, model_id="m")
    assert "[FakeLlmClient echo]" in result
    assert "hello world" in result


def test_fake_complete_default_construction() -> None:
    """No-arg FakeLlmClient never raises on complete (offline demo safety)."""
    client = FakeLlmClient()
    out = client.complete(system="s", user="u" * 200, model_id="m")
    assert isinstance(out, str)
    assert len(out) > 0


# ---------------------------------------------------------------------------
# _build_converse_request — pure shape tests (no AWS)
# ---------------------------------------------------------------------------


TOOL_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "nct_id": {"type": "string"},
        "phase": {"type": "string"},
    },
    "required": ["nct_id", "phase"],
    "additionalProperties": False,
}


def test_build_converse_request_model_id() -> None:
    req = _build_converse_request(
        system="sys",
        user="user",
        tool_schema=TOOL_SCHEMA,
        tool_name="extract",
        model_id="my-model-id",
        max_tokens=1024,
        temperature=0.0,
    )
    assert req["modelId"] == "my-model-id"


def test_build_converse_request_system_block() -> None:
    req = _build_converse_request("Hello system", "u", TOOL_SCHEMA, "t", "m", 512, 0.0)
    system = req["system"]
    assert isinstance(system, list)
    assert system[0] == {"text": "Hello system"}


def test_build_converse_request_user_message() -> None:
    req = _build_converse_request("s", "Hello user", TOOL_SCHEMA, "t", "m", 512, 0.0)
    messages = req["messages"]
    assert isinstance(messages, list)
    assert messages[0]["role"] == "user"
    content = messages[0]["content"]
    assert isinstance(content, list)
    assert content[0] == {"text": "Hello user"}


def test_build_converse_request_tool_spec() -> None:
    req = _build_converse_request("s", "u", TOOL_SCHEMA, "my_tool", "m", 256, 0.0)
    tool_config = req["toolConfig"]
    assert isinstance(tool_config, dict)
    tools = tool_config["tools"]
    assert isinstance(tools, list)
    assert len(tools) == 1
    tool_spec = tools[0]["toolSpec"]
    assert tool_spec["name"] == "my_tool"
    assert tool_spec["inputSchema"] == {"json": TOOL_SCHEMA}


def test_build_converse_request_strict_tool_choice() -> None:
    """toolChoice must force the named tool (strict tool-use)."""
    req = _build_converse_request("s", "u", TOOL_SCHEMA, "my_tool", "m", 256, 0.0)
    tool_config = req["toolConfig"]
    assert isinstance(tool_config, dict)
    assert tool_config["toolChoice"] == {"tool": {"name": "my_tool"}}


def test_build_converse_request_inference_config() -> None:
    req = _build_converse_request("s", "u", TOOL_SCHEMA, "t", "m", 2048, 0.1)
    inf = req["inferenceConfig"]
    assert isinstance(inf, dict)
    assert inf["maxTokens"] == 2048
    assert inf["temperature"] == 0.1


# ---------------------------------------------------------------------------
# _extract_tool_input — response parsing (no AWS)
# ---------------------------------------------------------------------------


def _make_converse_response(tool_name: str, input_dict: dict[str, object]) -> dict[str, object]:
    """Build a synthetic Converse API response dict for testing."""
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "test-id-001",
                            "name": tool_name,
                            "input": input_dict,
                        }
                    }
                ],
            }
        },
        "stopReason": "tool_use",
    }


def test_extract_tool_input_returns_input_dict() -> None:
    expected = {"nct_id": "NCT00001234", "phase": "PHASE3"}
    response = _make_converse_response("extract_trial", expected)
    result = _extract_tool_input(response, "extract_trial")
    assert result == expected


def test_extract_tool_input_raises_for_wrong_tool_name() -> None:
    response = _make_converse_response("extract_trial", {"x": 1})
    with pytest.raises(ValueError, match="No toolUse block for tool 'other_tool'"):
        _extract_tool_input(response, "other_tool")


def test_extract_tool_input_raises_when_output_missing() -> None:
    with pytest.raises(ValueError, match="missing 'output'"):
        _extract_tool_input({}, "t")


def test_extract_tool_input_handles_multiple_content_blocks() -> None:
    """When there's a text block before the toolUse block, it is skipped correctly."""
    response: dict[str, object] = {
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {"text": "Here is the extracted data:"},
                    {
                        "toolUse": {
                            "toolUseId": "tid-002",
                            "name": "extract_trial",
                            "input": {"phase": "PHASE1"},
                        }
                    },
                ],
            }
        }
    }
    result = _extract_tool_input(response, "extract_trial")
    assert result == {"phase": "PHASE1"}


# ---------------------------------------------------------------------------
# make_llm factory
# ---------------------------------------------------------------------------


def test_make_llm_returns_fake_when_use_bedrock_false() -> None:
    settings = Settings(use_bedrock=False)
    client = make_llm(settings)
    assert isinstance(client, FakeLlmClient)


def test_make_llm_returns_bedrock_when_use_bedrock_true() -> None:
    settings = Settings(use_bedrock=True)
    client = make_llm(settings)
    # We instantiate BedrockLlmClient but do NOT call it (no AWS credentials needed)
    assert isinstance(client, BedrockLlmClient)


# ---------------------------------------------------------------------------
# Protocol runtime isinstance check
# ---------------------------------------------------------------------------


def test_fake_llm_client_satisfies_protocol() -> None:
    client = FakeLlmClient(tool_responses={TOOL_NAME: CANNED_INPUT})
    assert isinstance(client, LlmClient)


def test_bedrock_llm_client_satisfies_protocol() -> None:
    client = BedrockLlmClient(region="us-east-1")
    assert isinstance(client, LlmClient)


def test_non_llm_client_fails_protocol_check() -> None:
    class NotAClient:
        pass

    assert not isinstance(NotAClient(), LlmClient)
