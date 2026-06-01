from __future__ import annotations

from axentra.comparator.embeddings import Embedder, Reranker
from axentra.comparator.store import VectorStore
from axentra.cto.feature_view import TrialFeatureView
from axentra.cto.schema import CanonicalTrialObject
from axentra.types import ComparatorCohort, ComparatorTrial, RiskCategory

# NOTE: The vector-store payload is expected to carry a "text" key (trial
# indication/endpoints/etc.) and an "amended" key; the indexer (Task 18 CLI)
# populates these fields when building the comparator corpus.


class InsufficientSupport(Exception):
    """Raised when a comparator cohort has fewer members than ``min_support``."""

    def __init__(self, category: RiskCategory, support: int, min_support: int) -> None:
        super().__init__(f"insufficient support for {category.value}: {support} < {min_support}")
        self.category = category
        self.support = support
        self.min_support = min_support


def _query_text(cto: CanonicalTrialObject, category: RiskCategory) -> str:
    fv = TrialFeatureView(cto)
    parts = [
        fv.therapeutic_area(),
        cto.indication.text,
        category.value,
        " ".join(b.symbol for b in cto.biomarkers),
        " ".join(ep.name for ep in cto.endpoints),
    ]
    return " ".join(p for p in parts if p).strip()


def _fingerprint(cto: CanonicalTrialObject, category: RiskCategory) -> str:
    return f"{cto.therapeutic_area}:{cto.indication.text}:{category.value}"


def _candidate_fallback(row: tuple[str, str, float, dict[str, object]]) -> str:
    """Best-effort candidate text when the payload lacks a 'text' key."""
    nct_id, _version, _score, payload = row
    parts = [
        str(payload.get("therapeutic_area", "")),
        str(payload.get("indication", "")),
        nct_id,
    ]
    return " ".join(p for p in parts if p).strip()


class ComparatorRetriever:
    """Structured payload filter → ANN → rerank → min_support gate."""

    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        reranker: Reranker,
        min_support: int = 20,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._reranker = reranker
        self._min_support = min_support

    def find(self, cto: CanonicalTrialObject, category: RiskCategory) -> ComparatorCohort:
        query = _query_text(cto, category)
        query_vec = self._embedder.embed([query])[0]

        # Over-fetch then apply the structured payload filter (same
        # therapeutic_area), so the post-filter pool can still meet min_support.
        raw = self._store.query(query_vec, k=max(self._min_support * 4, 80))
        target_area = TrialFeatureView(cto).therapeutic_area()
        filtered = [row for row in raw if row[3].get("therapeutic_area") == target_area]

        # Enforce min-support gate AFTER structured filter, BEFORE rerank.
        if len(filtered) < self._min_support:
            raise InsufficientSupport(category, len(filtered), self._min_support)

        # Use the rich payload "text" field so the reranker has meaningful signal.
        # Fall back to a best-effort string from other payload fields if absent.
        candidate_texts = [
            str(row[3].get("text", "")) or _candidate_fallback(row) for row in filtered
        ]
        rerank_scores = self._reranker.rerank(query, candidate_texts)

        # Sort by rerank score descending; use ANN cosine score as a tiebreaker.
        ranked = sorted(
            zip(filtered, rerank_scores, strict=True),
            key=lambda pair: (pair[1], pair[0][2]),
            reverse=True,
        )

        # Build members in rerank order — similarity carries the rerank score so
        # downstream consumers see the best-available relevance signal.
        members: list[ComparatorTrial] = []
        for row, rerank_score in ranked:
            nct_id, version, _ann_score, payload = row
            members.append(
                ComparatorTrial(
                    nct_id=nct_id,
                    version=version,
                    similarity=float(rerank_score),
                    # amendment_events is populated by a later indexing step (Task 18).
                    amended=bool(payload.get("amended", False)),
                    amendment_events=[],
                )
            )
        # ranked is already ordered by rerank score descending; no secondary sort needed.
        return ComparatorCohort(
            query_fingerprint=_fingerprint(cto, category),
            members=members,
            support=len(members),
        )
