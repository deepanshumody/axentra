"""Unit tests for the Bedrock strict tool-use config builder.

Deterministic, no AWS, no network: only ``build_tool_config`` is exercised. The
live Converse call (``probe`` / ``main``) is run by the runbook step.
"""

from __future__ import annotations

from scripts.probe_bedrock import build_tool_config


def _schema() -> dict[str, object]:
    return {
        "type": "object",
        "properties": {
            "is_substantial": {"type": "boolean"},
            "reason": {"type": "string"},
        },
        "required": ["is_substantial", "reason"],
    }


def test_build_tool_config_names_the_single_tool() -> None:
    config = build_tool_config(_schema(), "classify_change")
    tools = config["tools"]
    assert isinstance(tools, list)
    assert len(tools) == 1
    spec = tools[0]["toolSpec"]
    assert spec["name"] == "classify_change"


def test_build_tool_config_wraps_schema_in_json() -> None:
    schema = _schema()
    config = build_tool_config(schema, "classify_change")
    spec = config["tools"][0]["toolSpec"]
    assert spec["inputSchema"]["json"] == schema
    assert spec["description"]  # non-empty human description


def test_build_tool_config_forces_the_tool_strictly() -> None:
    config = build_tool_config(_schema(), "classify_change")
    choice = config["toolChoice"]
    # Converse forces a specific tool via toolChoice.tool.name.
    assert choice["tool"]["name"] == "classify_change"
    # Our builder also stamps strict:true on the spec so the live probe asks for
    # grammar-constrained decoding.
    assert config["tools"][0]["toolSpec"]["strict"] is True


def test_build_tool_config_is_deterministic() -> None:
    a = build_tool_config(_schema(), "classify_change")
    b = build_tool_config(_schema(), "classify_change")
    assert a == b
