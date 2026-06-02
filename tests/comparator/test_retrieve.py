from __future__ import annotations

from datetime import date

import pytest

from axentra.comparator.embeddings import FakeEmbedder, FakeReranker
from axentra.comparator.retrieve import ComparatorRetriever, InsufficientSupport
from axentra.comparator.store import InMemoryVectorStore
from axentra.cto.schema import (
    CanonicalTrialObject,
    Endpoint,
    Indication,
    ScheduleOfAssessments,
    Sponsor,
    StudyDesign,
)
from axentra.types import Phase, RiskCategory


def _cto(area: str = "oncology") -> CanonicalTrialObject:
    return CanonicalTrialObject(
        nct_id="NCT_QUERY",
        phase=Phase.PHASE_2,
        indication=Indication(text="NSCLC", mesh_id="D002289"),
        biomarkers=[],
        design=StudyDesign(randomized=True, blinding="double", n_arms=2, planned_enrollment=120),
        arms=[],
        endpoints=[Endpoint(name="PFS", kind="time_to_event", is_primary=True)],
        eligibility=[],
        soa=ScheduleOfAssessments(visits=[]),
        sponsor=Sponsor(name="S", sponsor_class="industry"),
        geographies=["US"],
        therapeutic_area=area,
        design_date=date(2023, 1, 1),
        provenance={},
    )


def _seed_store(n_oncology: int, n_immunology: int) -> InMemoryVectorStore:
    store = InMemoryVectorStore()
    emb = FakeEmbedder(dim=8)
    for i in range(n_oncology):
        vec = emb.embed([f"oncology trial {i}"])[0]
        store.add(
            f"ONC{i}",
            "1",
            vec,
            {"therapeutic_area": "oncology", "amended": i % 2 == 0},
        )
    for i in range(n_immunology):
        vec = emb.embed([f"immunology trial {i}"])[0]
        store.add(
            f"IMM{i}",
            "1",
            vec,
            {"therapeutic_area": "immunology", "amended": False},
        )
    return store


def test_find_returns_cohort_above_min_support() -> None:
    store = _seed_store(n_oncology=25, n_immunology=5)
    retriever = ComparatorRetriever(
        store=store,
        embedder=FakeEmbedder(dim=8),
        reranker=FakeReranker(),
        min_support=20,
    )
    cohort = retriever.find(_cto("oncology"), RiskCategory.ELIGIBILITY_RESTRICTIVENESS)
    assert cohort.support == len(cohort.members)
    assert cohort.support >= 20
    assert all(m.nct_id.startswith("ONC") for m in cohort.members)


def test_find_filters_by_therapeutic_area() -> None:
    store = _seed_store(n_oncology=25, n_immunology=25)
    retriever = ComparatorRetriever(
        store=store,
        embedder=FakeEmbedder(dim=8),
        reranker=FakeReranker(),
        min_support=20,
    )
    cohort = retriever.find(_cto("immunology"), RiskCategory.SOA_BURDEN)
    assert all(m.nct_id.startswith("IMM") for m in cohort.members)


def test_find_raises_insufficient_support() -> None:
    store = _seed_store(n_oncology=5, n_immunology=5)
    retriever = ComparatorRetriever(
        store=store,
        embedder=FakeEmbedder(dim=8),
        reranker=FakeReranker(),
        min_support=20,
    )
    with pytest.raises(InsufficientSupport) as exc_info:
        retriever.find(_cto("oncology"), RiskCategory.ELIGIBILITY_RESTRICTIVENESS)
    err = exc_info.value
    assert err.category == RiskCategory.ELIGIBILITY_RESTRICTIVENESS
    assert err.support == 5
    assert err.min_support == 20


def test_find_orders_by_rerank_score() -> None:
    """Rerank score drives ordering even when ANN cosine score disagrees.

    Candidate A has ANN cosine similarity = 1.0 (its embedding is identical to
    the query embedding), but its payload ``text`` has zero token overlap with
    the query → rerank score = 0.0.

    Candidate B has ANN cosine similarity ≈ 0.225 (unrelated embedding), but
    its ``text`` is the exact query string → rerank score = 1.0.

    In the old code (``similarity = ann_score``, re-sorted by similarity) A
    would come first.  With the fix (``similarity = rerank_score``, members
    built in rerank order) B must come first and ``members[0].similarity``
    must equal B's rerank score (1.0).
    """
    emb = FakeEmbedder(dim=8)

    # Derive the query vector that the retriever will use so we can craft A's
    # embedding to be identical (maximum ANN cosine similarity).
    from axentra.comparator.retrieve import _query_text

    query_text = _query_text(_cto("oncology"), RiskCategory.ELIGIBILITY_RESTRICTIVENESS)
    query_vec = emb.embed([query_text])[0]

    store = InMemoryVectorStore()

    # Candidate A: ANN cosine = 1.0, rerank score = 0.0 (no query token overlap)
    store.add(
        "RERANK_A",
        "1",
        query_vec,  # identical to query → highest cosine
        {"therapeutic_area": "oncology", "text": "alpha beta gamma delta zeta", "amended": False},
    )

    # Candidate B: ANN cosine ≈ 0.225, rerank score = 1.0 (exact query match)
    low_cosine_vec = emb.embed(["completely different unrelated text"])[0]
    store.add(
        "RERANK_B",
        "1",
        low_cosine_vec,
        {"therapeutic_area": "oncology", "text": query_text, "amended": False},
    )

    # Add 20 background oncology trials to satisfy min_support=20.
    for i in range(20):
        bg_vec = emb.embed([f"background oncology trial {i}"])[0]
        store.add(
            f"BG{i}",
            "1",
            bg_vec,
            {"therapeutic_area": "oncology", "text": f"background trial {i}", "amended": False},
        )

    retriever = ComparatorRetriever(
        store=store,
        embedder=emb,
        reranker=FakeReranker(),
        min_support=20,
    )
    cohort = retriever.find(_cto("oncology"), RiskCategory.ELIGIBILITY_RESTRICTIVENESS)

    nct_ids = [m.nct_id for m in cohort.members]
    # B must come before A: rerank score beats ANN cosine
    assert "RERANK_B" in nct_ids, "RERANK_B not in cohort members"
    assert "RERANK_A" in nct_ids, "RERANK_A not in cohort members"
    assert nct_ids.index("RERANK_B") < nct_ids.index("RERANK_A"), (
        "RERANK_B should rank ahead of RERANK_A (rerank score 1.0 > 0.0)"
    )
    # similarity on the top member should be the rerank score, not the ANN score
    assert cohort.members[0].nct_id == "RERANK_B"
    assert cohort.members[0].similarity == 1.0


def test_insufficient_support_attributes() -> None:
    """InsufficientSupport stores all three constructor args as attributes."""
    category = RiskCategory.SOA_BURDEN
    err = InsufficientSupport(category, support=3, min_support=20)
    assert err.category is category
    assert err.support == 3
    assert err.min_support == 20
    assert "SOA_BURDEN" in str(err)
    assert "3" in str(err)
    assert "20" in str(err)
