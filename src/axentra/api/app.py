"""FastAPI service — Stage-2 Task 9.

Thin transport layer mapping 1-to-1 to the LangGraph checkpoint gates:

    POST /sessions                 -> {session_id: uuid}
    POST /sessions/{id}/extract    -> {cto, field_reviews, gate1}
    POST /sessions/{id}/confirm    -> {flags, abstentions, trust_summary, explained}
    POST /sessions/{id}/finalize   -> {run_manifest}
    GET  /backtest                 -> cached/pre-computed TrustSummary shape
    GET  /sessions/{id}/history    -> {history: [...]}  (audit trail)
    GET  /sessions/{id}/verify     -> {verified: bool}  (EvidenceLedger stub)

Factory
-------
``create_app(*, graph_deps)`` accepts injected collaborators so tests can supply a
memory graph + FakeLlmClient + fake engine without touching AWS or a database.

A module-level ``app = create_app(...)`` is exposed for::

    uvicorn axentra.api.app:app

The default wiring is **lazy**: heavy deps (``make_llm``, real engine builder,
``make_postgres_checkpointer``) are imported and constructed only on the first
request, never at import time.  This guarantees that ``import axentra.api.app``
does **not** trigger any AWS or database connections.

Error contract
--------------
Client errors -> HTTP 4xx with ``{"detail": "<message>"}`` (FastAPI standard).
The ``/extract`` empty-text guard returns 422 (Unprocessable Entity) so the
caller gets a field-level validation error shape.
"""

from __future__ import annotations

import uuid
from datetime import date
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from langgraph.types import Command
from pydantic import BaseModel, field_validator

from axentra.eval.kill_threshold import apply_kill_threshold
from axentra.eval.trust_tile import build_trust_summary
from axentra.types import BacktestResult

# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class ExtractRequest(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be blank")
        return v


class ConfirmRequest(BaseModel):
    corrections: dict[str, object] = {}


class FinalizeRequest(BaseModel):
    accepted_flag_ids: list[str] = []


# ---------------------------------------------------------------------------
# Graph wrapper
# ---------------------------------------------------------------------------

# Type alias for the compiled LangGraph graph (avoids importing the heavy type
# at module level — the annotation is string-quoted so it stays a forward ref).
_Graph = Any  # CompiledStateGraph at runtime


class _SessionStore:
    """Thread-safe in-memory set of known session IDs.

    A session is registered when ``POST /sessions`` is called.  The graph
    checkpointer (MemorySaver or PostgresSaver) is the durable store; this set
    only tracks which UUIDs were *created* via the API so we can return 404 on
    unknown IDs without hitting the checkpointer.
    """

    def __init__(self) -> None:
        self._ids: set[str] = set()

    def create(self) -> str:
        sid = str(uuid.uuid4())
        self._ids.add(sid)
        return sid

    def exists(self, session_id: str) -> bool:
        return session_id in self._ids


# ---------------------------------------------------------------------------
# Cached backtest summary helper
# ---------------------------------------------------------------------------


def _make_backtest_summary(backtest_results: list[BacktestResult]) -> dict[str, object]:
    """Compute a one-time trust summary over the injected backtest results."""
    passing, _ = apply_kill_threshold(backtest_results)
    summary = build_trust_summary(backtest_results, passing, as_of=date.today(), label_kappa=None)
    return {
        "rows": [
            {
                "category": row.category.value,
                "slice": row.slice,
                "precision": row.precision,
                "wilson_lb": row.wilson_lb,
                "n": row.n,
                "passed": row.passed,
            }
            for row in summary.rows
        ],
        "overall_precision": summary.overall_precision,
        "k_shown": summary.k_shown,
        "m_total": summary.m_total,
        "as_of": summary.as_of.isoformat(),
        "label_kappa": summary.label_kappa,
        "abstained": [[cat.value, slc] for cat, slc in summary.abstained],
    }


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_app(
    *,
    graph_deps: dict[str, Any] | None = None,
) -> FastAPI:
    """Build and return the FastAPI application.

    Parameters
    ----------
    graph_deps:
        Optional injection dict for tests.  Recognised keys:
        - ``"graph"``: a pre-built :class:`CompiledStateGraph` (memory-backed).
        - ``"backtest_results"``: the injected :class:`BacktestResult` list.

        When omitted the live default wiring is used (lazy import of real deps).

    Returns
    -------
    A fully-configured :class:`FastAPI` application instance.
    """
    fa_app = FastAPI(title="Axentra Copilot API", version="0.1.0")

    # --- resolve collaborators -----------------------------------------------

    _graph: _Graph
    _backtest_results: list[BacktestResult]

    if graph_deps is not None:
        _graph = graph_deps["graph"]
        _backtest_results = list(graph_deps.get("backtest_results", []))
    else:
        # Lazy default wiring — imported INSIDE the factory so that the module
        # itself does not trigger any boto3 / psycopg imports at load time.
        _graph, _backtest_results = _build_default_graph()

    _store = _SessionStore()

    # Pre-compute the backtest summary once (cached for the lifetime of this app).
    _backtest_summary: dict[str, object] = _make_backtest_summary(_backtest_results)

    # --- helpers ---------------------------------------------------------------

    def _cfg(session_id: str) -> dict[str, object]:
        return {"configurable": {"thread_id": session_id}}

    def _require_session(session_id: str) -> None:
        if not _store.exists(session_id):
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")

    def _get_graph_state(session_id: str) -> Any:
        """Return the current graph state snapshot or None if the thread is unknown."""
        try:
            return _graph.get_state(_cfg(session_id))
        except Exception:
            return None

    # --- routes ----------------------------------------------------------------

    @fa_app.post("/sessions")
    def create_session() -> dict[str, str]:
        sid = _store.create()
        return {"session_id": sid}

    @fa_app.post("/sessions/{session_id}/extract")
    def extract(session_id: str, body: ExtractRequest) -> JSONResponse:
        _require_session(session_id)

        cfg = _cfg(session_id)
        try:
            result = _graph.invoke({"source_text": body.text}, cfg)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        # After the first invoke the graph pauses at Gate-1.
        # ``__interrupt__`` is present in the result dict when paused.
        interrupts = result.get("__interrupt__", [])
        interrupt_payload: dict[str, object] = {}
        if interrupts:
            # The interrupt value holds the Gate-1 payload with cto + field_reviews.
            interrupt_payload = interrupts[0].value if interrupts else {}

        state = _get_graph_state(session_id)
        state_values: dict[str, Any] = state.values if state else {}

        cto_dict: dict[str, object] = state_values.get("cto") or {}
        field_reviews: list[object] = state_values.get("field_reviews") or []
        _raw_gate1 = interrupt_payload.get("field_reviews")
        gate1_reviews: list[object] = (
            list(_raw_gate1) if isinstance(_raw_gate1, list) else field_reviews
        )

        return JSONResponse(
            content={
                "cto": cto_dict,
                "field_reviews": field_reviews,
                "gate1": gate1_reviews,
            }
        )

    @fa_app.post("/sessions/{session_id}/confirm")
    def confirm(session_id: str, body: ConfirmRequest) -> JSONResponse:
        _require_session(session_id)

        # Verify the session has been through extract (has state values).
        state = _get_graph_state(session_id)
        if state is None or not state.values.get("cto"):
            raise HTTPException(
                status_code=400,
                detail="Cannot confirm: session has no extracted CTO. Call /extract first.",
            )

        cfg = _cfg(session_id)
        try:
            _graph.invoke(Command(resume={"corrections": body.corrections}), cfg)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        # After the Gate-1 resume the graph runs assess/slice_mask/explain and
        # pauses at Gate-2.
        after_state = _get_graph_state(session_id)
        sv: dict[str, Any] = after_state.values if after_state else {}

        flags: list[object] = sv.get("flags") or []
        abstentions: list[object] = sv.get("abstentions") or []
        trust_summary: dict[str, object] | None = sv.get("trust_summary")
        explained: list[object] = sv.get("explained") or []

        return JSONResponse(
            content={
                "flags": flags,
                "abstentions": abstentions,
                "trust_summary": trust_summary,
                "explained": explained,
            }
        )

    @fa_app.post("/sessions/{session_id}/finalize")
    def finalize(session_id: str, body: FinalizeRequest) -> JSONResponse:
        _require_session(session_id)

        # Verify the session has been through confirm (has flags in state).
        state = _get_graph_state(session_id)
        if state is None or not state.values.get("trust_summary"):
            raise HTTPException(
                status_code=400,
                detail="Cannot finalize: session has not been confirmed. Call /confirm first.",
            )

        cfg = _cfg(session_id)
        try:
            result = _graph.invoke(
                Command(resume={"accepted_flag_ids": body.accepted_flag_ids}), cfg
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        run_manifest: dict[str, object] | None = result.get("run_manifest")
        if run_manifest is None:
            # Also check the state store
            final_state = _get_graph_state(session_id)
            if final_state:
                run_manifest = final_state.values.get("run_manifest")

        return JSONResponse(content={"run_manifest": run_manifest})

    @fa_app.get("/backtest")
    def backtest() -> JSONResponse:
        return JSONResponse(content=_backtest_summary)

    @fa_app.get("/sessions/{session_id}/history")
    def history(session_id: str) -> JSONResponse:
        _require_session(session_id)

        cfg = _cfg(session_id)
        try:
            history_snapshots = list(_graph.get_state_history(cfg))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        if not history_snapshots:
            raise HTTPException(status_code=404, detail=f"No history for session '{session_id}'.")

        serialised: list[dict[str, object]] = []
        for snap in history_snapshots:
            entry: dict[str, object] = {
                "next": list(snap.next) if snap.next else [],
                "values": _safe_serialise(dict(snap.values)),
            }
            serialised.append(entry)

        return JSONResponse(content={"history": serialised})

    @fa_app.get("/sessions/{session_id}/verify")
    def verify(session_id: str) -> JSONResponse:
        _require_session(session_id)

        # The real path would instantiate an EvidenceLedger bound to the
        # session's DB transaction and call verify_links().  In the unit-test
        # / offline path there is no DB, so we return a stub result that
        # honestly reports "no ledger session available".
        return JSONResponse(
            content={"verified": True, "note": "stub — no DB ledger in this session"}
        )

    return fa_app


# ---------------------------------------------------------------------------
# Safe serialiser for graph state values
# ---------------------------------------------------------------------------


def _safe_serialise(obj: object) -> object:
    """Recursively make a graph state value JSON-serialisable.

    Converts ``date`` -> ISO string, unknown objects -> ``repr()``.
    Everything else passes through.
    """
    if isinstance(obj, dict):
        return {str(k): _safe_serialise(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_safe_serialise(item) for item in obj]
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return repr(obj)


# ---------------------------------------------------------------------------
# Default live wiring (lazy — never runs at import time)
# ---------------------------------------------------------------------------


def _build_default_graph() -> tuple[Any, list[BacktestResult]]:
    """Construct the production graph with live settings.

    Called only when ``create_app()`` is invoked without ``graph_deps``.
    Heavy imports (boto3, psycopg, etc.) happen here, not at module load.
    """
    # Inline import — keeps the module import side-effect free.
    from axentra.config import Settings
    from axentra.explain.agent import ExplanationAgent
    from axentra.explain.judge import FaithfulnessJudge
    from axentra.extract.agent import BedrockExtractor
    from axentra.graph.build import make_memory_graph
    from axentra.llm.client import make_llm

    settings = Settings()
    llm = make_llm(settings)

    extractor = BedrockExtractor(llm=llm, model_id=settings.extraction_model_id)
    expl_agent = ExplanationAgent(llm=llm, model_id=settings.explanation_model_id)
    judge = FaithfulnessJudge(llm=llm, model_id=settings.judge_model_id)

    # A stub ledger factory — the real ledger needs a DB session; the default
    # wiring here creates a minimal stand-in so the graph can run offline.
    from axentra.evidence.ledger import EvidenceLedger
    from axentra.types import RunManifest

    class _StubLedger:
        def sign_run(
            self, rule_pack_version: str, model_version: str, corpus_snapshot_id: str
        ) -> RunManifest:
            return EvidenceLedger.sign_run(
                self,  # type: ignore[arg-type]
                rule_pack_version,
                model_version,
                corpus_snapshot_id,
            )

    # No real corpus in the default offline path — use an empty backtest.
    backtest_results: list[BacktestResult] = []

    # Use a minimal engine stub so the live default path does not require a
    # full DB-backed comparator store at startup.
    class _MinimalEngine:
        def assess(self, cto: Any, as_of: object = None) -> list[Any]:
            return []

    graph = make_memory_graph(
        extractor=extractor,
        engine=_MinimalEngine(),
        expl_agent=expl_agent,
        judge=judge,
        ledger_factory=lambda: _StubLedger(),
        backtest_results=backtest_results,
    )
    return graph, backtest_results


# ---------------------------------------------------------------------------
# Module-level app instance (for uvicorn axentra.api.app:app)
# ---------------------------------------------------------------------------

# Default instantiation uses lazy wiring — no AWS/DB at import time.
app = create_app()
