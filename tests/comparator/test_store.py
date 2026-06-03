from __future__ import annotations

import pytest

from axentra.comparator.store import InMemoryVectorStore, PgVectorStore, VectorStore


def test_inmemory_store_cosine_ordering() -> None:
    store: VectorStore = InMemoryVectorStore()
    store.add("NCT1", "1", [1.0, 0.0], {"therapeutic_area": "oncology"})
    store.add("NCT2", "1", [0.9, 0.1], {"therapeutic_area": "oncology"})
    store.add("NCT3", "1", [0.0, 1.0], {"therapeutic_area": "immunology"})

    results = store.query([1.0, 0.0], k=3)
    assert [r[0] for r in results] == ["NCT1", "NCT2", "NCT3"]
    assert results[0][2] >= results[1][2] >= results[2][2]
    nct1 = results[0]
    assert nct1[1] == "1"
    assert nct1[3]["therapeutic_area"] == "oncology"


def test_inmemory_store_k_limit() -> None:
    store = InMemoryVectorStore()
    for i in range(5):
        store.add(f"NCT{i}", "1", [float(i), 1.0], {"therapeutic_area": "oncology"})
    results = store.query([1.0, 1.0], k=2)
    assert len(results) == 2


def test_inmemory_store_empty() -> None:
    store = InMemoryVectorStore()
    assert store.query([1.0, 0.0], k=5) == []


@pytest.mark.integration
def test_pgvector_store_add_and_query(session: object) -> None:
    """PgVectorStore round-trips vectors through the comparator_vectors table."""
    from sqlalchemy.orm import Session

    from axentra.config import Settings

    assert isinstance(session, Session)
    pg_store: VectorStore = PgVectorStore(session)

    dim = Settings().real_embedding_dim
    vec_a = [1.0] + [0.0] * (dim - 1)
    vec_b = [0.0] * (dim - 1) + [1.0]

    pg_store.add("PG_NCT1", "1", vec_a, {"therapeutic_area": "oncology"})
    pg_store.add("PG_NCT2", "1", vec_b, {"therapeutic_area": "immunology"})

    results = pg_store.query(vec_a, k=2)
    assert len(results) == 2
    # First result should be PG_NCT1 (exact match → highest cosine similarity)
    assert results[0][0] == "PG_NCT1"
    assert results[0][1] == "1"
    assert results[0][2] > results[1][2]
    assert results[0][3]["therapeutic_area"] == "oncology"


@pytest.mark.integration
def test_pgvector_store_k_limit(session: object) -> None:
    """PgVectorStore respects k parameter."""
    from sqlalchemy.orm import Session

    from axentra.config import Settings

    assert isinstance(session, Session)
    pg_store = PgVectorStore(session)

    dim = Settings().real_embedding_dim
    for i in range(5):
        vec = [0.0] * dim
        vec[i % dim] = 1.0
        pg_store.add(f"PG_K{i}", "1", vec, {"i": i})

    query_vec = [1.0] + [0.0] * (dim - 1)
    results = pg_store.query(query_vec, k=3)
    assert len(results) == 3
