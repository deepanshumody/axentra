from __future__ import annotations

import hashlib
import json
import math
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from axentra.config import Settings


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class Reranker(Protocol):
    def rerank(self, query: str, candidates: list[str]) -> list[float]: ...


class FakeEmbedder:
    """Deterministic hash-based embedder for hermetic tests.

    Each text maps to a fixed unit-normalized vector derived from its SHA-256
    digest, so embeddings are stable across runs and differ per text.

    Default dim is 16 to match Settings.embedding_dim and the vector(16) column.
    """

    def __init__(self, dim: int = 16) -> None:
        self._dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> list[float]:
        raw = hashlib.sha256(text.encode("utf-8")).digest()
        vals: list[float] = []
        for i in range(self._dim):
            byte = raw[i % len(raw)]
            vals.append((byte / 255.0) * 2.0 - 1.0)
        norm = math.sqrt(sum(v * v for v in vals)) or 1.0
        return [v / norm for v in vals]


class FakeReranker:
    """Deterministic lexical-overlap reranker for hermetic tests.

    Scores each candidate by Jaccard-ish token overlap with the query, so a
    candidate sharing more tokens with the query ranks higher.
    """

    def rerank(self, query: str, candidates: list[str]) -> list[float]:
        q_tokens = set(query.lower().split())
        scores: list[float] = []
        for cand in candidates:
            c_tokens = set(cand.lower().split())
            if not q_tokens or not c_tokens:
                scores.append(0.0)
                continue
            overlap = len(q_tokens & c_tokens)
            union = len(q_tokens | c_tokens)
            scores.append(overlap / union if union else 0.0)
        return scores


class LocalEmbedder:
    """Deterministic local fallback embedder (no network/AWS).

    Identical algorithm to :class:`FakeEmbedder` but with a production-leaning
    name and a configurable dim, so an offline GO/NO-GO dry-run can run without
    Bedrock credentials. It is NOT dead code: ``select_embedder`` returns it
    whenever ``embedding_provider`` is not ``"bedrock"``.
    """

    def __init__(self, dim: int) -> None:
        self._dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> list[float]:
        raw = hashlib.sha256(text.encode("utf-8")).digest()
        vals: list[float] = []
        for i in range(self._dim):
            byte = raw[i % len(raw)]
            vals.append((byte / 255.0) * 2.0 - 1.0)
        norm = math.sqrt(sum(v * v for v in vals)) or 1.0
        return [v / norm for v in vals]


class BedrockEmbedder:
    """Real embedder over an Amazon Bedrock embedding model (Titan/Cohere).

    ``client`` is a boto3 ``bedrock-runtime`` client (typed ``object`` to avoid a
    hard boto3 import here; the mypy override covers boto3 at call sites).
    Each text is sent as a single ``invoke_model`` request with an
    ``{"inputText": ...}`` body; the response body is JSON with an
    ``"embedding"`` array of length ``dim``.
    """

    def __init__(self, client: object, model_id: str, dim: int) -> None:
        self._client = client
        self._model_id = model_id
        self._dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            body = json.dumps({"inputText": text})
            response = self._client.invoke_model(  # type: ignore[attr-defined]
                modelId=self._model_id,
                body=body,
            )
            payload = json.loads(response["body"].read())
            vector = [float(x) for x in payload["embedding"]]
            if len(vector) != self._dim:
                raise ValueError(f"bedrock embedding dim {len(vector)} != configured {self._dim}")
            out.append(vector)
        return out


def select_embedder(settings: Settings) -> Embedder:
    """Pick the production embedder from settings (R10).

    ``embedding_provider == "bedrock"`` -> :class:`BedrockEmbedder` over a real
    ``bedrock-runtime`` client at ``settings.bedrock_region`` and
    ``settings.embedding_model_id``; otherwise the deterministic
    :class:`LocalEmbedder` at ``settings.real_embedding_dim``.

    Wiring ``select_embedder`` into ``build_engine_from_corpus`` is a Stage-2
    task; the LIVE GO/NO-GO run (Task 16) calls this for a genuine precision
    number, while offline ``run_gonogo`` tests inject ``FakeEmbedder``.
    """
    if settings.embedding_provider == "bedrock":
        import boto3

        client = boto3.client("bedrock-runtime", region_name=settings.bedrock_region)
        return BedrockEmbedder(
            client=client,
            model_id=settings.embedding_model_id,
            dim=settings.real_embedding_dim,
        )
    return LocalEmbedder(dim=settings.real_embedding_dim)
