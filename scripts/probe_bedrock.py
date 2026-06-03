"""Stage-0 LIVE probe of Bedrock strict tool-use structured output.

* ``build_tool_config`` — a PURE, deterministic builder (unit-tested, no AWS)
  that assembles the Converse ``toolConfig`` forcing a single tool with
  ``strict: true``.
* ``probe`` / ``main`` — the LIVE Converse call (run by a human per the
  runbook). Confirms the model returns valid JSON tool input on the first call
  and prints the parsed tool input plus latency.
"""

from __future__ import annotations

import json
import os
import time

import boto3

# Tiny deterministic schema: a single boolean + reason. Big enough to prove
# strict structured output, small enough to compile a grammar instantly.
PROBE_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "is_substantial": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["is_substantial", "reason"],
}

PROBE_TOOL_NAME = "classify_change"

# Sonnet 4.6 inference profile (override via AXENTRA_PROBE_MODEL_ID at runtime).
DEFAULT_MODEL_ID = "us.anthropic.claude-sonnet-4-6-20260514-v1:0"

_PROBE_PROMPT = (
    "An oncology trial amendment narrowed an eligibility criterion from "
    "'ECOG 0-1' to 'ECOG 0 only'. Call the classify_change tool: is this a "
    "substantial change to the eligible population?"
)


def build_tool_config(schema: dict[str, object], name: str) -> dict[str, object]:
    """Build a Converse ``toolConfig`` forcing ``name`` with strict decoding.

    Deterministic and AWS-free: pure dict construction so it can be unit-tested.
    """
    return {
        "tools": [
            {
                "toolSpec": {
                    "name": name,
                    "description": (
                        "Return a structured judgment for the described protocol "
                        "change. Must be called exactly once."
                    ),
                    "inputSchema": {"json": schema},
                    "strict": True,
                }
            }
        ],
        "toolChoice": {"tool": {"name": name}},
    }


def probe(region: str, model_id: str) -> dict[str, object]:
    """LIVE: issue one Converse call and return the parsed tool input + latency."""
    client = boto3.client("bedrock-runtime", region_name=region)
    tool_config = build_tool_config(PROBE_SCHEMA, PROBE_TOOL_NAME)

    start = time.perf_counter()
    response = client.converse(
        modelId=model_id,
        messages=[{"role": "user", "content": [{"text": _PROBE_PROMPT}]}],
        toolConfig=tool_config,
        inferenceConfig={"maxTokens": 256, "temperature": 0.0},
    )
    latency_s = time.perf_counter() - start

    stop_reason = response.get("stopReason")
    tool_input: dict[str, object] | None = None
    blocks = response["output"]["message"]["content"]
    for block in blocks:
        if "toolUse" in block and block["toolUse"]["name"] == PROBE_TOOL_NAME:
            tool_input = block["toolUse"]["input"]
            break

    return {
        "model_id": model_id,
        "stop_reason": stop_reason,
        "first_call_valid_json": tool_input is not None,
        "tool_input": tool_input,
        "latency_seconds": round(latency_s, 3),
        "usage": response.get("usage"),
    }


def main() -> None:
    """LIVE entrypoint: probe Bedrock and print a JSON report to stdout."""
    region = os.environ.get("AXENTRA_BEDROCK_REGION", "us-east-1")
    model_id = os.environ.get("AXENTRA_PROBE_MODEL_ID", DEFAULT_MODEL_ID)
    print(json.dumps(probe(region, model_id), indent=2, default=str))


if __name__ == "__main__":
    main()
