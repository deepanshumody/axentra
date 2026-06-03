from __future__ import annotations

import json
from typing import Any

from axentra.comparator.embeddings import (
    BedrockEmbedder,
    Embedder,
    FakeEmbedder,
    LocalEmbedder,
    select_embedder,
)
from axentra.config import Settings


class _FakeBedrockClient:
    """Minimal stand-in for a boto3 bedrock-runtime client.

    Returns a fixed unit vector of the requested dim per text so the embedder is
    deterministic without any network/AWS.
    """

    def __init__(self, dim: int) -> None:
        self._dim = dim
        self.calls: list[str] = []

    def invoke_model(self, *, modelId: str, body: str, **kwargs: Any) -> dict[str, Any]:  # noqa: N803
        payload = json.loads(body)
        text = payload.get("inputText", "")
        self.calls.append(text)
        vector = [1.0 / (self._dim**0.5)] * self._dim
        response_body = json.dumps({"embedding": vector}).encode("utf-8")

        class _Stream:
            def read(self) -> bytes:
                return response_body

        return {"body": _Stream()}


def test_bedrock_embedder_returns_vectors_of_configured_dim() -> None:
    client = _FakeBedrockClient(dim=1024)
    emb: Embedder = BedrockEmbedder(
        client=client, model_id="amazon.titan-embed-text-v2:0", dim=1024
    )
    out = emb.embed(["egfr nsclc", "her2 breast"])
    assert len(out) == 2
    assert all(len(v) == 1024 for v in out)
    assert client.calls == ["egfr nsclc", "her2 breast"]


def test_bedrock_embedder_dim_is_configurable() -> None:
    client = _FakeBedrockClient(dim=256)
    emb = BedrockEmbedder(client=client, model_id="m", dim=256)
    out = emb.embed(["x"])
    assert len(out[0]) == 256


def test_local_embedder_is_deterministic_and_correct_dim() -> None:
    emb: Embedder = LocalEmbedder(dim=32)
    a = emb.embed(["alpha", "beta"])
    b = emb.embed(["alpha", "beta"])
    assert a == b
    assert all(len(v) == 32 for v in a)
    assert a[0] != a[1]


def test_select_embedder_local_when_provider_not_bedrock() -> None:
    settings = Settings(embedding_provider="local", real_embedding_dim=64)
    emb = select_embedder(settings)
    assert isinstance(emb, LocalEmbedder)
    assert len(emb.embed(["z"])[0]) == 64


def test_fake_embedder_still_present() -> None:
    # Regression: FakeEmbedder remains the hermetic-test embedder.
    assert len(FakeEmbedder().embed(["t"])[0]) == 16
