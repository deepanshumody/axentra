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
    store = _seed_store(n_oncology=22, n_immunology=0)
    retriever = ComparatorRetriever(
        store=store,
        embedder=FakeEmbedder(dim=8),
        reranker=FakeReranker(),
        min_support=20,
    )
    cohort = retriever.find(_cto("oncology"), RiskCategory.ELIGIBILITY_RESTRICTIVENESS)
    sims = [m.similarity for m in cohort.members]
    assert sims == sorted(sims, reverse=True)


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
