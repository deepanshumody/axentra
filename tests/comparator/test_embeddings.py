from __future__ import annotations

from axentra.comparator.embeddings import (
    Embedder,
    FakeEmbedder,
    FakeReranker,
    Reranker,
)


def test_fake_embedder_is_deterministic() -> None:
    emb: Embedder = FakeEmbedder(dim=8)
    a = emb.embed(["hello world", "another text"])
    b = emb.embed(["hello world", "another text"])
    assert a == b
    assert len(a) == 2
    assert all(len(v) == 8 for v in a)


def test_fake_embedder_differs_by_text() -> None:
    emb = FakeEmbedder(dim=8)
    out = emb.embed(["alpha", "beta"])
    assert out[0] != out[1]


def test_fake_embedder_default_dim_is_16() -> None:
    emb = FakeEmbedder()
    vecs = emb.embed(["test"])
    assert len(vecs[0]) == 16


def test_fake_reranker_scores_overlap() -> None:
    rr: Reranker = FakeReranker()
    scores = rr.rerank("egfr nsclc lung", ["egfr nsclc trial", "diabetes study"])
    assert len(scores) == 2
    assert scores[0] > scores[1]
