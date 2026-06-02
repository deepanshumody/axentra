from __future__ import annotations

from datetime import date

import pytest

from axentra.comparator.embeddings import FakeEmbedder, FakeReranker
from axentra.comparator.retrieve import ComparatorRetriever
from axentra.comparator.store import InMemoryVectorStore
from axentra.cto.schema import (
    Arm,
    Biomarker,
    CanonicalTrialObject,
    EligibilityCriterion,
    Endpoint,
    Indication,
    ScheduleOfAssessments,
    Sponsor,
    StudyDesign,
    Visit,
)
from axentra.eval.backtest import temporal_backtest
from axentra.eval.kill_threshold import apply_kill_threshold
from axentra.risk.engine import RiskEngine
from axentra.risk.rules.engine import RuleEngine
from axentra.risk.rules.packs.immunology import immunology_rules
from axentra.risk.rules.packs.oncology import oncology_rules
from axentra.risk.soa_burden import SoaBurdenScorer
from axentra.risk.stats.calibrate import CalibratedAbstentionGate
from axentra.risk.stats.model import StatModel
from axentra.types import (
    Abstention,
    AmendmentEvent,
    ChangeCategory,
    ComparatorCohort,
    EvidenceBundle,
    FlagCandidate,
    Phase,
    ProvenanceRef,
    RiskCategory,
)


def _provenance() -> dict[str, ProvenanceRef]:
    from axentra.types import ApprovalStatus

    ref = ProvenanceRef(
        source_system="ctgov",
        source_doc_id="NCT-TEST",
        source_version="1",
        passage_locator="protocolSection",
        extractor="test",
        extractor_version="0.1",
        confidence=1.0,
        approval_status=ApprovalStatus.UNREVIEWED,
    )
    return {"root": ref}


def _make_flag(category: RiskCategory, prob: float = 0.9) -> FlagCandidate:
    """Return a minimal FlagCandidate for a given category."""
    return FlagCandidate(
        flag_id="test-flag",
        category=category,
        rule_or_model_id="test-rule",
        comparators=ComparatorCohort(query_fingerprint="fp", members=[]),
        effect_size=prob,
        calibrated_probability=prob,
        time_to_amendment_days=None,
        evidence=EvidenceBundle(
            comparator_nct_versions=[],
            cited_passages=[],
            cost_mapping={},
            content_hash="deadbeef",
        ),
    )


class FakeEngine:
    """Controllable engine double: flags ``flagged_nct_ids`` with ``flag_category``.

    For all other (category, trial) combinations an Abstention is returned so
    that only the one category we care about contributes to the confusion matrix.
    """

    def __init__(
        self,
        flagged_nct_ids: frozenset[str],
        flag_category: RiskCategory,
    ) -> None:
        self._flagged = flagged_nct_ids
        self._category = flag_category

    def assess(
        self,
        cto: CanonicalTrialObject,
        as_of: date | None = None,
    ) -> list[FlagCandidate | Abstention]:
        results: list[FlagCandidate | Abstention] = []
        for cat in RiskCategory:
            if cat == self._category and cto.nct_id in self._flagged:
                results.append(_make_flag(cat))
            else:
                results.append(Abstention(category=cat, reason="test-abstain", support=0))
        return results


def _make_cto(
    nct_id: str | None,
    therapeutic_area: str,
    design_date: date | None = date(2021, 1, 1),
) -> CanonicalTrialObject:
    return CanonicalTrialObject(
        nct_id=nct_id,
        phase=Phase.PHASE_2,
        indication=Indication(text="Disease", mesh_id="D000001"),
        biomarkers=[Biomarker(symbol="EGFR", hgnc_id="HGNC:3236")],
        design=StudyDesign(randomized=True, blinding="double", n_arms=2, planned_enrollment=120),
        arms=[
            Arm(name="A", arm_type="experimental"),
            Arm(name="B", arm_type="comparator"),
        ],
        endpoints=[
            Endpoint(name="ORR", kind="response", is_primary=True),
            Endpoint(name="OS", kind="survival", is_primary=False),
        ],
        eligibility=[
            EligibilityCriterion(text="Age >= 18", is_inclusion=True, structured=None),
            EligibilityCriterion(text="ECOG 0-1", is_inclusion=True, structured={"max_ecog": 1}),
            EligibilityCriterion(text="No prior therapy", is_inclusion=False, structured=None),
            EligibilityCriterion(text="No brain mets", is_inclusion=False, structured=None),
            EligibilityCriterion(
                text="Adequate organ function", is_inclusion=True, structured=None
            ),
        ],
        soa=ScheduleOfAssessments(
            visits=[
                Visit(name="Screening", day=-14, window_days=3, procedures=["labs"]),
                Visit(
                    name="C1D1",
                    day=1,
                    window_days=1,
                    procedures=["labs", "ecg", "ct", "pk", "biopsy"],
                ),
                Visit(name="C2D1", day=22, window_days=2, procedures=["labs"]),
            ]
        ),
        sponsor=Sponsor(name="Acme", sponsor_class="industry"),
        geographies=["US"],
        therapeutic_area=therapeutic_area,
        design_date=design_date,
        provenance=_provenance(),
    )


def _build_engine() -> RiskEngine:
    embedder = FakeEmbedder()
    store = InMemoryVectorStore()
    # Seed enough comparators per slice that min_support is satisfiable.
    for area in ("oncology", "immunology"):
        for i in range(40):
            payload: dict[str, object] = {
                "nct_id": f"NCT-{area}-{i:03d}",
                "version": "1",
                "therapeutic_area": area,
                "amended": i % 2 == 0,
            }
            vector = embedder.embed([f"{area} comparator {i}"])[0]
            store.add(f"NCT-{area}-{i:03d}", "1", vector, payload)
    retriever = ComparatorRetriever(
        store=store, embedder=embedder, reranker=FakeReranker(), min_support=5
    )
    rule_engine = RuleEngine(oncology_rules() + immunology_rules())
    soa_scorer = SoaBurdenScorer(weights={"labs": 0.1, "biopsy": 1.0, "pk": 0.5})
    gate = CalibratedAbstentionGate(threshold=0.0, min_support=5)
    return RiskEngine(
        rule_engine=rule_engine,
        soa_scorer=soa_scorer,
        stat_model=StatModel(),
        gate=gate,
        retriever=retriever,
    )


def test_temporal_backtest_reports_both_slices() -> None:
    engine = _build_engine()
    trials = [
        _make_cto("NCT-ONC-1", "oncology"),
        _make_cto("NCT-IMM-1", "immunology"),
    ]
    ground_truth: dict[str, list[AmendmentEvent]] = {
        "NCT-ONC-1": [
            AmendmentEvent(
                nct_id="NCT-ONC-1",
                from_version="1",
                to_version="2",
                submitted_date=date(2022, 6, 1),
                changed_fields=["eligibility"],
                category=ChangeCategory.ELIGIBILITY,
                is_substantial=True,
            )
        ],
        "NCT-IMM-1": [
            AmendmentEvent(
                nct_id="NCT-IMM-1",
                from_version="1",
                to_version="2",
                submitted_date=date(2022, 6, 1),
                changed_fields=["soa"],
                category=ChangeCategory.SOA,
                is_substantial=True,
            )
        ],
    }
    results = temporal_backtest(
        engine,
        trials,
        ground_truth,
        train_cutoff=date(2022, 1, 1),
        test_window=(date(2022, 1, 1), date(2023, 1, 1)),
    )
    slices = {r.slice for r in results}
    assert "oncology" in slices
    assert "immunology" in slices
    # Every result carries a real category/slice pair and a boolean pass.
    for r in results:
        assert r.slice in {"oncology", "immunology"}
        assert isinstance(r.passed, bool)
        assert 0.0 <= r.precision <= 1.0
        assert 0.0 <= r.fpr <= 1.0
        assert 0.0 <= r.coverage <= 1.0
        assert r.ece >= 0.0

    # apply_kill_threshold consumes the same results without raising.
    passing, disabled = apply_kill_threshold(results)
    assert len(passing) + len(disabled) == len(results)


# ---------------------------------------------------------------------------
# New tests: exact confusion-matrix values, skip-on-date, skip-on-slice,
# and skip-on-None-nct_id.
# ---------------------------------------------------------------------------

_CAT = RiskCategory.ELIGIBILITY_RESTRICTIVENESS
_TRAIN = date(2022, 1, 1)
_WINDOW = (date(2022, 1, 1), date(2023, 1, 1))
_AMENDMENT = AmendmentEvent(
    nct_id="placeholder",
    from_version="1",
    to_version="2",
    submitted_date=date(2022, 6, 1),
    changed_fields=["eligibility"],
    category=ChangeCategory.ELIGIBILITY,
    is_substantial=True,
)


def _amendment_for(nct_id: str) -> AmendmentEvent:
    return _AMENDMENT.model_copy(update={"nct_id": nct_id})


def test_backtest_confusion_matrix_exact_metrics() -> None:
    """Three oncology trials give TP=1, FP=1, TN=1 for ELIGIBILITY_RESTRICTIVENESS.

    Expected metrics (hand-computed):
        precision = TP / (TP + FP) = 1/2 = 0.5
        fpr       = FP / (FP + TN) = 1/2 = 0.5
        coverage  = n_flagged / n_total = 2/3
    """
    # Trial A: flagged AND amended  -> TP
    # Trial B: flagged AND NOT amended -> FP
    # Trial C: NOT flagged AND NOT amended -> TN
    trials = [
        _make_cto("NCT-TP", "oncology"),
        _make_cto("NCT-FP", "oncology"),
        _make_cto("NCT-TN", "oncology"),
    ]
    # Engine flags trials A and B (but not C).
    engine = FakeEngine(
        flagged_nct_ids=frozenset({"NCT-TP", "NCT-FP"}),
        flag_category=_CAT,
    )
    # Only trial A is in ground_truth (it was actually amended).
    ground_truth: dict[str, list[AmendmentEvent]] = {
        "NCT-TP": [_amendment_for("NCT-TP")],
    }

    results = temporal_backtest(
        engine,  # type: ignore[arg-type]
        trials,
        ground_truth,
        train_cutoff=_TRAIN,
        test_window=_WINDOW,
    )

    # Isolate the result for the one category/slice combination we care about.
    oncology_results = [r for r in results if r.slice == "oncology" and r.category == _CAT]
    assert len(oncology_results) == 1
    r = oncology_results[0]

    assert r.precision == 0.5, f"expected precision=0.5, got {r.precision}"
    assert r.fpr == 0.5, f"expected fpr=0.5, got {r.fpr}"
    assert r.coverage == pytest.approx(2 / 3), f"expected coverage=2/3, got {r.coverage}"
    assert r.n == 3


def test_backtest_skips_trial_after_train_cutoff() -> None:
    """A trial whose design_date is after train_cutoff must not be scored."""
    future_cto = _make_cto("NCT-FUTURE", "oncology", design_date=date(2023, 6, 1))
    engine = FakeEngine(
        flagged_nct_ids=frozenset({"NCT-FUTURE"}),
        flag_category=_CAT,
    )
    ground_truth: dict[str, list[AmendmentEvent]] = {
        "NCT-FUTURE": [_amendment_for("NCT-FUTURE")],
    }
    results = temporal_backtest(
        engine,  # type: ignore[arg-type]
        [future_cto],
        ground_truth,
        train_cutoff=_TRAIN,
        test_window=_WINDOW,
    )
    # No trials were eligible, so no results should be emitted.
    assert results == [], "trials after train_cutoff must be skipped"


def test_backtest_drops_unknown_therapeutic_area() -> None:
    """A trial whose therapeutic_area is not a known slice is excluded from scoring."""
    unknown_cto = _make_cto("NCT-UNK", "cardiology")
    engine = FakeEngine(
        flagged_nct_ids=frozenset({"NCT-UNK"}),
        flag_category=_CAT,
    )
    ground_truth: dict[str, list[AmendmentEvent]] = {
        "NCT-UNK": [_amendment_for("NCT-UNK")],
    }
    results = temporal_backtest(
        engine,  # type: ignore[arg-type]
        [unknown_cto],
        ground_truth,
        train_cutoff=_TRAIN,
        test_window=_WINDOW,
    )
    assert results == [], "trials with unknown therapeutic_area must be dropped"


def test_backtest_skips_none_nct_id() -> None:
    """A trial with nct_id=None is skipped and does not appear in any result."""
    none_id_cto = _make_cto(None, "oncology")
    # Even if the engine would flag it, it must be skipped entirely.
    engine = FakeEngine(
        flagged_nct_ids=frozenset(),  # engine flags nothing (nct_id is None anyway)
        flag_category=_CAT,
    )
    ground_truth: dict[str, list[AmendmentEvent]] = {}
    results = temporal_backtest(
        engine,  # type: ignore[arg-type]
        [none_id_cto],
        ground_truth,
        train_cutoff=_TRAIN,
        test_window=_WINDOW,
    )
    assert results == [], "trials with nct_id=None must be skipped"
