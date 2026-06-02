from __future__ import annotations

import hashlib
import math
from typing import Protocol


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
