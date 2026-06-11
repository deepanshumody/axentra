"""FastAPI service tests — Stage-2 Task 9 (TDD: tests first).

Hermetic: ``TestClient`` + memory graph + ``FakeLlmClient`` + fake engine.
No AWS, no DB.  Tests cover:

* ``POST /sessions`` -> ``{"session_id": <uuid>}``
* Happy path: extract -> confirm -> finalize returns cited flags + trust_summary
  + run_manifest.
* ``POST /sessions/{id}/extract`` with blank/empty text -> clean JSON error (not 500).
* ``GET /backtest`` returns a trust-summary shape.
* ``GET /sessions/{id}/history`` returns a non-empty audit list.
* ``GET /sessions/{id}/verify`` returns a verify result.
* ``create_app`` accepts injected deps (memory graph + fake engine).
* Module import does NOT trigger AWS or DB connections.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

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
from axentra.graph.build import make_memory_graph
from axentra.llm.client import FakeLlmClient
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
# Shared fakes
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
        ],
    )


def _flag(
    flag_id: str, category: RiskCategory = RiskCategory.ELIGIBILITY_RESTRICTIVENESS
) -> FlagCandidate:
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
            comparator_nct_versions=[("NCT00000001", "3")],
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


class FakeExtractor:
    def __init__(
        self,
        cto: CanonicalTrialObject,
        reviews: list[FieldReview],
    ) -> None:
        self._cto = cto
        self._reviews = reviews

    def extract(self, text: str) -> tuple[CanonicalTrialObject, list[FieldReview]]:
        return self._cto, self._reviews


class FakeEngine:
    def __init__(
        self,
        flags: list[FlagCandidate],
        abstentions: list[Abstention],
    ) -> None:
        self._flags = flags
        self._abstentions = abstentions

    def assess(
        self, cto: CanonicalTrialObject, as_of: object = None
    ) -> list[FlagCandidate | Abstention]:
        out: list[FlagCandidate | Abstention] = list(self._flags)
        out.extend(self._abstentions)
        return out


class FakeLedger:
    def sign_run(
        self, rule_pack_version: str, model_version: str, corpus_snapshot_id: str
    ) -> object:
        from axentra.evidence.ledger import EvidenceLedger

        return EvidenceLedger.sign_run(
            self,  # type: ignore[arg-type]
            rule_pack_version,
            model_version,
            corpus_snapshot_id,
        )


def _clean_explain_agent() -> ExplanationAgent:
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
    llm = FakeLlmClient(tool_responses={"emit_verdict": {"verdict": "ENTAILED"}})
    return FaithfulnessJudge(llm=llm, model_id="haiku")


def _passing_backtest(categories: list[RiskCategory]) -> list[BacktestResult]:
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


def _make_test_client(
    flags: list[FlagCandidate] | None = None,
) -> TestClient:
    """Build a TestClient with a memory graph and injected fakes."""
    if flags is None:
        flags = [_flag("elg_001", RiskCategory.ELIGIBILITY_RESTRICTIVENESS)]

    categories = list({f.category for f in flags})
    backtest = _passing_backtest(categories)

    graph = make_memory_graph(
        extractor=FakeExtractor(_draft_cto(), _reviews()),
        engine=FakeEngine(flags, []),
        expl_agent=_clean_explain_agent(),
        judge=_entailing_judge(),
        ledger_factory=lambda: FakeLedger(),
        backtest_results=backtest,
    )

    from axentra.api.app import create_app

    app = create_app(
        graph_deps={
            "graph": graph,
            "backtest_results": backtest,
        }
    )
    return TestClient(app)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestCreateSession:
    def test_post_sessions_returns_session_id(self) -> None:
        client = _make_test_client()
        resp = client.post("/sessions")
        assert resp.status_code == 200
        body = resp.json()
        assert "session_id" in body
        # Must be a non-empty string
        assert isinstance(body["session_id"], str)
        assert len(body["session_id"]) > 0

    def test_two_sessions_have_distinct_ids(self) -> None:
        client = _make_test_client()
        id1 = client.post("/sessions").json()["session_id"]
        id2 = client.post("/sessions").json()["session_id"]
        assert id1 != id2


class TestExtract:
    def test_extract_returns_cto_and_gate1_reviews(self) -> None:
        client = _make_test_client()
        session_id = client.post("/sessions").json()["session_id"]

        resp = client.post(
            f"/sessions/{session_id}/extract",
            json={"text": "Phase 2 NSCLC trial with ECOG 0-1 patients."},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert "cto" in body
        assert "field_reviews" in body
        assert "gate1" in body
        # CTO must have an indication
        assert body["cto"]["indication"]["text"] == "NSCLC"
        # gate1 is a list of review dicts
        assert isinstance(body["gate1"], list)

    def test_extract_missing_session_returns_404(self) -> None:
        client = _make_test_client()
        resp = client.post(
            "/sessions/nonexistent-uuid/extract",
            json={"text": "some text"},
        )
        assert resp.status_code == 404

    def test_extract_empty_text_returns_clean_error_not_500(self) -> None:
        """An empty/blank text must yield a clean JSON error, not a 500 trace."""
        client = _make_test_client()
        session_id = client.post("/sessions").json()["session_id"]

        resp = client.post(
            f"/sessions/{session_id}/extract",
            json={"text": ""},
        )
        # Must be a 4xx client error (not 5xx server error)
        assert resp.status_code < 500
        assert resp.status_code >= 400
        body = resp.json()
        # FastAPI returns {"detail": ...} for validation / HTTPException
        assert "detail" in body or "status" in body

    def test_extract_whitespace_only_text_returns_clean_error(self) -> None:
        client = _make_test_client()
        session_id = client.post("/sessions").json()["session_id"]

        resp = client.post(
            f"/sessions/{session_id}/extract",
            json={"text": "   "},
        )
        assert resp.status_code < 500
        assert resp.status_code >= 400


class TestHappyPath:
    """Full extract -> confirm -> finalize flow."""

    def _run_extract(self, client: TestClient, session_id: str) -> dict[str, object]:
        resp = client.post(
            f"/sessions/{session_id}/extract",
            json={"text": "Phase 2 NSCLC trial with ECOG 0-1."},
        )
        assert resp.status_code == 200
        return resp.json()  # type: ignore[return-value]

    def _run_confirm(
        self, client: TestClient, session_id: str, corrections: dict[str, object] | None = None
    ) -> dict[str, object]:
        resp = client.post(
            f"/sessions/{session_id}/confirm",
            json={"corrections": corrections or {}},
        )
        assert resp.status_code == 200
        return resp.json()  # type: ignore[return-value]

    def _run_finalize(
        self, client: TestClient, session_id: str, accepted_ids: list[str]
    ) -> dict[str, object]:
        resp = client.post(
            f"/sessions/{session_id}/finalize",
            json={"accepted_flag_ids": accepted_ids},
        )
        assert resp.status_code == 200
        return resp.json()  # type: ignore[return-value]

    def test_confirm_returns_flags_with_cited_evidence(self) -> None:
        client = _make_test_client()
        sid = client.post("/sessions").json()["session_id"]
        self._run_extract(client, sid)
        confirm_body = self._run_confirm(client, sid)

        assert "flags" in confirm_body
        assert "trust_summary" in confirm_body

        flags = confirm_body["flags"]
        assert len(flags) >= 1

        # Every flag must have evidence with cited passages
        for flag in flags:
            assert "evidence" in flag
            assert "cited_passages" in flag["evidence"]
            assert len(flag["evidence"]["cited_passages"]) >= 1

    def test_confirm_returns_trust_summary_shape(self) -> None:
        client = _make_test_client()
        sid = client.post("/sessions").json()["session_id"]
        self._run_extract(client, sid)
        confirm_body = self._run_confirm(client, sid)

        ts = confirm_body["trust_summary"]
        assert "overall_precision" in ts
        assert "k_shown" in ts
        assert "m_total" in ts
        assert "rows" in ts
        assert "as_of" in ts

    def test_confirm_returns_explained_flags(self) -> None:
        client = _make_test_client()
        sid = client.post("/sessions").json()["session_id"]
        self._run_extract(client, sid)
        confirm_body = self._run_confirm(client, sid)

        assert "explained" in confirm_body
        assert "abstentions" in confirm_body

    def test_finalize_returns_run_manifest(self) -> None:
        client = _make_test_client()
        sid = client.post("/sessions").json()["session_id"]
        self._run_extract(client, sid)
        confirm_body = self._run_confirm(client, sid)

        flag_ids = [f["flag_id"] for f in confirm_body["flags"]]
        final_body = self._run_finalize(client, sid, flag_ids)

        assert "run_manifest" in final_body
        manifest = final_body["run_manifest"]
        assert "rule_pack_version" in manifest
        assert "model_version" in manifest
        assert "corpus_snapshot_id" in manifest
        assert "signature" in manifest
        # Signature is a non-empty string
        assert isinstance(manifest["signature"], str)
        assert len(manifest["signature"]) > 0

    def test_full_happy_path_returns_cited_flags_trust_summary_run_manifest(self) -> None:
        """The complete 3-step flow satisfies all assertions in the spec."""
        client = _make_test_client()
        sid = client.post("/sessions").json()["session_id"]

        # Step 1: extract
        extract_body = self._run_extract(client, sid)
        assert "cto" in extract_body
        assert "gate1" in extract_body

        # Step 2: confirm
        confirm_body = self._run_confirm(client, sid, {"design.blinding": "SINGLE"})

        flags = confirm_body["flags"]
        assert len(flags) >= 1
        # Each flag came from the (fake) engine — the LLM never created it
        assert flags[0]["flag_id"] == "elg_001"

        trust = confirm_body["trust_summary"]
        assert trust["overall_precision"] > 0

        explained = confirm_body["explained"]
        assert len(explained) >= 1

        # Step 3: finalize
        flag_ids = [f["flag_id"] for f in flags]
        final_body = self._run_finalize(client, sid, flag_ids)

        manifest = final_body["run_manifest"]
        assert manifest["signature"]

    def test_flags_came_from_engine_not_llm(self) -> None:
        """The flag_id must equal the engine's flag, not something invented by the LLM."""
        engine_flag = _flag("engine_flag_001", RiskCategory.ELIGIBILITY_RESTRICTIVENESS)
        client = _make_test_client(flags=[engine_flag])

        sid = client.post("/sessions").json()["session_id"]
        self._run_extract(client, sid)
        confirm_body = self._run_confirm(client, sid)

        flag_ids = [f["flag_id"] for f in confirm_body["flags"]]
        assert "engine_flag_001" in flag_ids


class TestConfirmBeforeExtract:
    def test_confirm_without_prior_extract_returns_error(self) -> None:
        client = _make_test_client()
        sid = client.post("/sessions").json()["session_id"]
        resp = client.post(
            f"/sessions/{sid}/confirm",
            json={"corrections": {}},
        )
        # Either 400 (bad request) or 409 (conflict) — not 500
        assert resp.status_code < 500
        assert resp.status_code >= 400


class TestFinalizeBeforeConfirm:
    def test_finalize_without_prior_confirm_returns_error(self) -> None:
        client = _make_test_client()
        sid = client.post("/sessions").json()["session_id"]
        self._extract(client, sid)
        resp = client.post(
            f"/sessions/{sid}/finalize",
            json={"accepted_flag_ids": []},
        )
        # Must not be 500
        assert resp.status_code < 500
        assert resp.status_code >= 400

    def _extract(self, client: TestClient, sid: str) -> None:
        resp = client.post(
            f"/sessions/{sid}/extract",
            json={"text": "Phase 2 NSCLC trial."},
        )
        assert resp.status_code == 200


class TestBacktest:
    def test_backtest_returns_trust_summary_shape(self) -> None:
        client = _make_test_client()
        resp = client.get("/backtest")
        assert resp.status_code == 200
        body = resp.json()
        assert "overall_precision" in body
        assert "k_shown" in body
        assert "m_total" in body
        assert "rows" in body
        assert "as_of" in body

    def test_backtest_rows_have_expected_fields(self) -> None:
        client = _make_test_client()
        body = client.get("/backtest").json()
        for row in body["rows"]:
            assert "category" in row
            assert "slice" in row
            assert "precision" in row
            assert "wilson_lb" in row
            assert "n" in row


class TestHistory:
    def test_history_returns_list_after_extract(self) -> None:
        client = _make_test_client()
        sid = client.post("/sessions").json()["session_id"]
        client.post(
            f"/sessions/{sid}/extract",
            json={"text": "Phase 2 NSCLC trial."},
        )
        resp = client.get(f"/sessions/{sid}/history")
        assert resp.status_code == 200
        body = resp.json()
        assert "history" in body
        assert isinstance(body["history"], list)
        assert len(body["history"]) >= 1

    def test_history_missing_session_returns_404(self) -> None:
        client = _make_test_client()
        resp = client.get("/sessions/nonexistent/history")
        assert resp.status_code == 404


class TestVerify:
    def test_verify_returns_result(self) -> None:
        client = _make_test_client()
        sid = client.post("/sessions").json()["session_id"]
        resp = client.get(f"/sessions/{sid}/verify")
        assert resp.status_code == 200
        body = resp.json()
        assert "verified" in body

    def test_verify_missing_session_returns_404(self) -> None:
        client = _make_test_client()
        resp = client.get("/sessions/nonexistent/verify")
        assert resp.status_code == 404


class TestImportClean:
    def test_module_imports_without_aws_or_db(self) -> None:
        """Importing create_app must NOT trigger any AWS or DB connections."""
        # If this test runs (even in isolation) without raising, the import is clean.
        import importlib

        # Fresh-reload to verify no side effects.
        import axentra.api.app as api_mod

        importlib.reload(api_mod)
        assert hasattr(api_mod, "create_app")
        assert hasattr(api_mod, "app")

    def test_create_app_factory_accepts_graph_deps(self) -> None:
        from axentra.api.app import create_app

        flags = [_flag("f1")]
        categories = [RiskCategory.ELIGIBILITY_RESTRICTIVENESS]
        backtest = _passing_backtest(categories)
        graph = make_memory_graph(
            extractor=FakeExtractor(_draft_cto(), _reviews()),
            engine=FakeEngine(flags, []),
            expl_agent=_clean_explain_agent(),
            judge=_entailing_judge(),
            ledger_factory=lambda: FakeLedger(),
            backtest_results=backtest,
        )
        app = create_app(graph_deps={"graph": graph, "backtest_results": backtest})
        assert app is not None
        # The injected graph is used (not a default graph that would call AWS)
        client = TestClient(app)
        resp = client.post("/sessions")
        assert resp.status_code == 200
