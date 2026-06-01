from __future__ import annotations

from datetime import date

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
from axentra.types import AmendmentEvent, ChangeCategory, Phase, ProvenanceRef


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


def _make_cto(nct_id: str, therapeutic_area: str) -> CanonicalTrialObject:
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
        design_date=date(2021, 1, 1),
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
