"""LangGraph orchestrator tests (Stage-2 Task 8) — TDD: tests first.

Hermetic: a fake extractor, a fake engine returning a FIXED flag set, a fake
ledger factory, ``FakeLlmClient``-backed explain/judge agents, and a LangGraph
``MemorySaver`` checkpointer.  No AWS, no DB.

The properties under test:

* The graph runs ``extract`` then PAUSES at Gate-1 (assess has NOT run).
* Resuming with corrections proceeds through ``assess`` and PAUSES at Gate-2.
* Resuming with ``accepted_flag_ids`` reaches ``finalize`` with a run_manifest.
* The LLM never creates a flag: the final flags come ONLY from the engine,
  modulo the deterministic ``slice_mask`` kill-threshold drop.
* ``slice_mask`` drops a flag whose (category, slice) fails the injected backtest.
"""

from __future__ import annotations

from collections.abc import Callable

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from axentra.cto.schema import (
    CanonicalTrialObject,
    EligibilityCriterion,
    Indication,
    ScheduleOfAssessments,
    Sponsor,
    StudyDesign,
)
from axentra.explain.agent import ExplanationAgent
from axentra.explain.judge import FaithfulnessJudge
from axentra.extract.gate1 import FieldReview, ReviewReason
from axentra.graph.build import build_graph
from axentra.types import (
    Abstention,
    ApprovalStatus,
    BacktestResult,
    CitedPassage,
    ComparatorCohort,
    ComparatorTrial,
    EvidenceBundle,
    FlagCandidate,
    Phase,
    ProvenanceRef,
    RiskCategory,
)

# ---------------------------------------------------------------------------
# Fakes / fixtures
# ---------------------------------------------------------------------------


def _ref(status: ApprovalStatus = ApprovalStatus.UNREVIEWED) -> ProvenanceRef:
    return ProvenanceRef(
        source_system="user_paste",
        source_doc_id="paste-001",
        source_version=None,
        passage_locator="0:5",
        extractor="bedrock_extractor",
        extractor_version="0.1.0",
        confidence=0.4,
        approval_status=status,
    )


def _draft_cto() -> CanonicalTrialObject:
    return CanonicalTrialObject(
        nct_id=None,
        phase=Phase.PHASE_2,
        indication=Indication(text="NSCLC", mesh_id=None),
        biomarkers=[],
        design=StudyDesign(randomized=True, blinding="DOUBLE", n_arms=2, planned_enrollment=120),
        arms=[],
        endpoints=[],
        eligibility=[EligibilityCriterion(text="ECOG 0-1", is_inclusion=True, structured=None)],
        soa=ScheduleOfAssessments(visits=[]),
        sponsor=Sponsor(name="Acme", sponsor_class="INDUSTRY"),
        geographies=[],
        therapeutic_area="oncology",
        design_date=None,
        provenance={"indication.text": _ref(), "design.blinding": _ref()},
    )


def _cohort() -> ComparatorCohort:
    return ComparatorCohort(
        query_fingerprint="fp",
        members=[
            ComparatorTrial(
                nct_id="NCT00000001",
                version="3",
                similarity=0.9,
                amended=True,
                amendment_events=[],
            ),
            ComparatorTrial(
                nct_id="NCT00000002",
                version="2",
                similarity=0.8,
                amended=False,
                amendment_events=[],
            ),
        ],
    )


def _flag(flag_id: str, category: RiskCategory) -> FlagCandidate:
    cohort = _cohort()
    return FlagCandidate(
        flag_id=flag_id,
        category=category,
        rule_or_model_id=f"{category.value}_v1",
        comparators=cohort,
        effect_size=0.62,
        calibrated_probability=0.78,
        time_to_amendment_days=180.0,
        evidence=EvidenceBundle(
            comparator_nct_versions=[("NCT00000001", "3"), ("NCT00000002", "2")],
            cited_passages=[
                CitedPassage(
                    source_system="ctgov",
                    source_doc_id="NCT00000001",
                    passage_locator="NCT00000001:3",
                    text="50% of comparable trials were amended.",
                )
            ],
            cost_mapping={},
            content_hash="deadbeef" * 8,
        ),
    )


class FakeExtractor:
    """Returns a fixed draft CTO + field reviews, ignoring the text."""

    def __init__(
        self, cto: CanonicalTrialObject, reviews: list[FieldReview], record: list[str]
    ) -> None:
        self._cto = cto
        self._reviews = reviews
        self._record = record

    def extract(self, text: str) -> tuple[CanonicalTrialObject, list[FieldReview]]:
        self._record.append("extract")
        return self._cto, self._reviews


class FakeEngine:
    """Deterministic risk decider: returns a FIXED flag + abstention set.

    Records each call so a test can assert assess ran (or did not) at a gate.
    """

    def __init__(
        self,
        flags: list[FlagCandidate],
        abstentions: list[Abstention],
        record: list[str],
    ) -> None:
        self._flags = flags
        self._abstentions = abstentions
        self._record = record

    def assess(
        self, cto: CanonicalTrialObject, as_of: object = None
    ) -> list[FlagCandidate | Abstention]:
        self._record.append("assess")
        out: list[FlagCandidate | Abstention] = list(self._flags)
        out.extend(self._abstentions)
        return out


class FakeLedger:
    """Minimal EvidenceLedger stand-in: only sign_run is exercised here."""

    def sign_run(
        self, rule_pack_version: str, model_version: str, corpus_snapshot_id: str
    ) -> object:
        from axentra.evidence.ledger import EvidenceLedger

        # Reuse the REAL signing logic (pure, no DB) for fidelity.
        return EvidenceLedger.sign_run(
            self,  # type: ignore[arg-type]
            rule_pack_version,
            model_version,
            corpus_snapshot_id,
        )


def _reviews() -> list[FieldReview]:
    return [
        FieldReview(
            path="design.blinding",
            value="DOUBLE",
            evidence_quote="double-blind",
            span=(10, 22),
            confidence=0.40,
            reason=ReviewReason.LOW_CONFIDENCE,
        )
    ]


def _clean_explain_agent() -> ExplanationAgent:
    """An ExplanationAgent whose fake LLM emits a clean, grounded template."""
    from axentra.llm.client import FakeLlmClient

    llm = FakeLlmClient(
        tool_responses={
            "emit_explanation": {
                "template": "Amended in {amendment_rate} of {support_n}.",
                "used_slot_ids": ["amendment_rate", "support_n"],
            }
        }
    )
    return ExplanationAgent(llm=llm, model_id="sonnet")


def _entailing_judge() -> FaithfulnessJudge:
    from axentra.llm.client import FakeLlmClient

    llm = FakeLlmClient(tool_responses={"emit_verdict": {"verdict": "ENTAILED"}})
    return FaithfulnessJudge(llm=llm, model_id="haiku")


def _passing_backtest(categories: list[RiskCategory]) -> list[BacktestResult]:
    """A backtest where every (category, 'oncology') cell clears the kill bar."""
    return [
        BacktestResult(
            category=cat,
            slice="oncology",
            precision=0.90,
            fpr=0.10,
            ece=0.02,
            coverage=0.80,
            n=50,
            passed=True,
        )
        for cat in categories
    ]


def _ledger_factory() -> Callable[[], FakeLedger]:
    return lambda: FakeLedger()


def _build(
    *,
    extractor: FakeExtractor,
    engine: FakeEngine,
    backtest_results: list[BacktestResult],
) -> object:
    return build_graph(
        extractor=extractor,
        engine=engine,
        expl_agent=_clean_explain_agent(),
        judge=_entailing_judge(),
        ledger_factory=_ledger_factory(),
        backtest_results=backtest_results,
        checkpointer=MemorySaver(),
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_pauses_at_gate1_before_assess() -> None:
    record: list[str] = []
    extractor = FakeExtractor(_draft_cto(), _reviews(), record)
    engine = FakeEngine([_flag("elg_001", RiskCategory.ELIGIBILITY_RESTRICTIVENESS)], [], record)
    app = _build(
        extractor=extractor,
        engine=engine,
        backtest_results=_passing_backtest([RiskCategory.ELIGIBILITY_RESTRICTIVENESS]),
    )
    cfg = {"configurable": {"thread_id": "s1"}}

    result = app.invoke({"source_text": "a phase 2 nsclc trial"}, cfg)

    # Extract ran; assess has NOT (paused at Gate-1).
    assert record == ["extract"]
    assert "__interrupt__" in result
    state = app.get_state(cfg)
    assert state.next == ("gate1",)
    # The Gate-1 interrupt payload carries the field reviews for the human.
    interrupts = result["__interrupt__"]
    assert interrupts[0].value["field_reviews"]


def test_full_two_gate_flow_reaches_finalize() -> None:
    record: list[str] = []
    extractor = FakeExtractor(_draft_cto(), _reviews(), record)
    flag = _flag("elg_001", RiskCategory.ELIGIBILITY_RESTRICTIVENESS)
    engine = FakeEngine([flag], [], record)
    app = _build(
        extractor=extractor,
        engine=engine,
        backtest_results=_passing_backtest([RiskCategory.ELIGIBILITY_RESTRICTIVENESS]),
    )
    cfg = {"configurable": {"thread_id": "s2"}}

    app.invoke({"source_text": "paste"}, cfg)

    # Resume Gate-1 with a correction -> proceeds to assess and pauses at Gate-2.
    resumed = app.invoke(Command(resume={"corrections": {"design.blinding": "SINGLE"}}), cfg)
    assert "assess" in record
    assert app.get_state(cfg).next == ("gate2",)
    assert "__interrupt__" in resumed

    # Resume Gate-2 with acceptance -> reaches finalize with a run_manifest.
    final = app.invoke(Command(resume={"accepted_flag_ids": ["elg_001"]}), cfg)
    assert app.get_state(cfg).next == ()
    assert final["run_manifest"] is not None
    assert final["run_manifest"]["signature"]
    assert final["accepted_flag_ids"] == ["elg_001"]


def test_llm_never_creates_a_flag() -> None:
    """The final flags equal the engine's output (modulo slice_mask)."""
    record: list[str] = []
    extractor = FakeExtractor(_draft_cto(), _reviews(), record)
    flags = [
        _flag("elg_001", RiskCategory.ELIGIBILITY_RESTRICTIVENESS),
        _flag("soa_001", RiskCategory.SOA_BURDEN),
    ]
    engine = FakeEngine(flags, [], record)
    # Backtest passes BOTH categories -> no slice_mask drop.
    app = _build(
        extractor=extractor,
        engine=engine,
        backtest_results=_passing_backtest(
            [RiskCategory.ELIGIBILITY_RESTRICTIVENESS, RiskCategory.SOA_BURDEN]
        ),
    )
    cfg = {"configurable": {"thread_id": "s3"}}

    app.invoke({"source_text": "paste"}, cfg)
    app.invoke(Command(resume={"corrections": {}}), cfg)
    final = app.invoke(Command(resume={"accepted_flag_ids": ["elg_001", "soa_001"]}), cfg)

    final_ids = {f["flag_id"] for f in final["flags"]}
    assert final_ids == {"elg_001", "soa_001"}  # exactly the engine's flags
    assert engine.assess  # sanity


def test_slice_mask_drops_failing_category() -> None:
    """A flag whose (category, slice) fails the backtest is dropped pre-Gate-2."""
    record: list[str] = []
    extractor = FakeExtractor(_draft_cto(), _reviews(), record)
    flags = [
        _flag("elg_001", RiskCategory.ELIGIBILITY_RESTRICTIVENESS),
        _flag("soa_001", RiskCategory.SOA_BURDEN),
    ]
    engine = FakeEngine(flags, [], record)
    # Only ELIGIBILITY passes; SOA_BURDEN is BELOW the precision bar -> dropped.
    backtest = [
        BacktestResult(
            category=RiskCategory.ELIGIBILITY_RESTRICTIVENESS,
            slice="oncology",
            precision=0.90,
            fpr=0.10,
            ece=0.02,
            coverage=0.80,
            n=50,
            passed=True,
        ),
        BacktestResult(
            category=RiskCategory.SOA_BURDEN,
            slice="oncology",
            precision=0.50,  # below 0.80 -> fails kill threshold
            fpr=0.40,
            ece=0.10,
            coverage=0.30,
            n=50,
            passed=False,
        ),
    ]
    app = _build(extractor=extractor, engine=engine, backtest_results=backtest)
    cfg = {"configurable": {"thread_id": "s4"}}

    app.invoke({"source_text": "paste"}, cfg)
    resumed = app.invoke(Command(resume={"corrections": {}}), cfg)

    surviving_ids = {f["flag_id"] for f in app.get_state(cfg).values["flags"]}
    assert surviving_ids == {"elg_001"}  # SOA flag dropped by slice_mask
    # The trust summary was computed and only the passing cell is shown.
    trust = app.get_state(cfg).values["trust_summary"]
    assert trust is not None
    assert trust["k_shown"] == 1
    assert "__interrupt__" in resumed


def test_make_memory_graph_helper() -> None:
    """The convenience builder wires a MemorySaver and runs end-to-end."""
    from axentra.graph.build import make_memory_graph

    record: list[str] = []
    extractor = FakeExtractor(_draft_cto(), _reviews(), record)
    engine = FakeEngine([_flag("elg_001", RiskCategory.ELIGIBILITY_RESTRICTIVENESS)], [], record)
    app = make_memory_graph(
        extractor=extractor,
        engine=engine,
        expl_agent=_clean_explain_agent(),
        judge=_entailing_judge(),
        ledger_factory=_ledger_factory(),
        backtest_results=_passing_backtest([RiskCategory.ELIGIBILITY_RESTRICTIVENESS]),
    )
    cfg = {"configurable": {"thread_id": "s5"}}
    app.invoke({"source_text": "paste"}, cfg)
    app.invoke(Command(resume={"corrections": {}}), cfg)
    final = app.invoke(Command(resume={"accepted_flag_ids": ["elg_001"]}), cfg)
    assert final["run_manifest"] is not None
