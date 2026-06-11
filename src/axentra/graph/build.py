"""LangGraph orchestrator — Stage-2 Task 8.

One deterministic ``StateGraph`` per session (``thread_id == session_id``) with
**fixed edges** (no agentic routing) and **two human-approval interrupts**::

    START -> extract -> [INTERRUPT Gate-1] -> assess -> slice_mask
          -> explain -> faithfulness -> [INTERRUPT Gate-2] -> finalize -> END

The LLM is sandboxed by graph topology: no edge lets an LLM node create,
suppress, or upgrade a :class:`FlagCandidate`.  Flags are decided **only** by the
unchanged Phase-1 :meth:`RiskEngine.assess` in the ``assess`` node; the only
flag-set narrowing is the deterministic ``slice_mask`` kill-threshold drop.

Installed LangGraph interrupt API (1.2.x)
-----------------------------------------
A node calls ``interrupt(payload)`` (from ``langgraph.types``).  On the first
pass this *pauses* the run: ``app.invoke(initial, config)`` returns a state dict
carrying an ``"__interrupt__"`` key and ``app.get_state(config).next`` reports
the interrupting node.  The human resumes with
``app.invoke(Command(resume=value), config)``; the interrupting node re-executes
and ``interrupt(...)`` returns ``value``.  Because the node body re-runs on
resume, gate nodes are kept minimal — they only stash the human's input into the
state; all logic that consumes that input lives in the *following* node.

The faithfulness gate is folded into ``explain`` (the per-claim NLI judge and the
deterministic ``enforce_grounding`` check both live inside
:func:`explain_with_gate`); the ``faithfulness`` node is therefore a no-op
assertion that no ungrounded sentence escaped, preserving the documented topology
without duplicating the gate logic.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import date
from typing import TYPE_CHECKING, Protocol

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from axentra.eval.kill_threshold import apply_kill_threshold
from axentra.eval.trust_tile import TrustSummary, build_trust_summary
from axentra.explain.claims import build_claim_slots
from axentra.explain.loop import DroppedExplanation, ExplainedFlag, explain_with_gate
from axentra.extract.gate1 import FieldReview, apply_corrections
from axentra.graph.state import (
    CopilotState,
    abstention_to_state,
    cto_from_state,
    cto_to_state,
    flag_from_state,
    flag_to_state,
)
from axentra.types import (
    Abstention,
    BacktestResult,
    FlagCandidate,
    RiskCategory,
    RunManifest,
)

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

    from axentra.cto.schema import CanonicalTrialObject
    from axentra.explain.agent import ExplanationAgent
    from axentra.explain.judge import FaithfulnessJudge


# ---------------------------------------------------------------------------
# Collaborator protocols (so a fake engine / extractor / ledger satisfies typing)
# ---------------------------------------------------------------------------


class Extractor(Protocol):
    def extract(self, text: str) -> tuple[CanonicalTrialObject, list[FieldReview]]: ...


class Engine(Protocol):
    def assess(
        self, cto: CanonicalTrialObject, as_of: date | None = None
    ) -> list[FlagCandidate | Abstention]: ...


class Ledger(Protocol):
    def sign_run(
        self, rule_pack_version: str, model_version: str, corpus_snapshot_id: str
    ) -> RunManifest: ...


# Versions stamped into the run manifest.  Centralised so the graph is the single
# source of the provenance triple for a session.
_RULE_PACK_VERSION = "phase2-stage2"
_MODEL_VERSION = "fixed-edges-v1"
_CORPUS_SNAPSHOT_ID = "frozen-oncology-corpus"


def _trust_summary_to_state(summary: TrustSummary) -> dict[str, object]:
    """Render a TrustSummary into a JSON/msgpack-safe checkpoint dict.

    ``RiskCategory`` enums become their string values, ``date`` becomes ISO text,
    and the ``(category, slice)`` abstained tuples become ``[category, slice]``
    lists so the whole structure survives the checkpointer untouched.
    """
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


def _field_review_to_dict(review: FieldReview) -> dict[str, object]:
    return {
        "path": review.path,
        "value": review.value,
        "evidence_quote": review.evidence_quote,
        "span": list(review.span) if review.span is not None else None,
        "confidence": review.confidence,
        "reason": review.reason,
    }


def build_graph(
    *,
    extractor: Extractor,
    engine: Engine,
    expl_agent: ExplanationAgent,
    judge: FaithfulnessJudge,
    ledger_factory: Callable[[], Ledger],
    backtest_results: list[BacktestResult],
    checkpointer: object,
) -> CompiledStateGraph[CopilotState, None, CopilotState, CopilotState]:
    """Compile the two-gate deterministic copilot graph.

    Parameters
    ----------
    extractor:
        The extraction agent (LLM-backed); ``extract(text) -> (cto, reviews)``.
    engine:
        The unchanged Phase-1 ``RiskEngine`` (or a fake) — the SOLE risk decider.
    expl_agent / judge:
        The explanation agent and independent faithfulness judge for the
        gated ``explain`` node.
    ledger_factory:
        A zero-arg callable returning a fresh :class:`Ledger` for ``finalize``
        (so a DB-bound ledger can be created lazily inside the request).
    backtest_results:
        The frozen real-corpus backtest the ``slice_mask`` node runs the
        kill-threshold over (test-injected in unit tests).
    checkpointer:
        A LangGraph checkpointer (``MemorySaver`` in tests; ``PostgresSaver`` in
        the live path).

    Returns
    -------
    The compiled graph.  Run it with a per-session ``thread_id`` config.
    """

    # ----- nodes -----------------------------------------------------------

    def extract(state: CopilotState) -> CopilotState:
        cto, reviews = extractor.extract(state["source_text"])
        return {
            "cto": cto_to_state(cto),
            "field_reviews": [_field_review_to_dict(r) for r in reviews],
        }

    def gate1(state: CopilotState) -> CopilotState:
        # Pause for the human to confirm/correct the draft CTO.  On resume the
        # human's dotted-path corrections come back as the interrupt value.
        human = interrupt(
            {
                "gate": "gate1",
                "cto": state["cto"],
                "field_reviews": state.get("field_reviews", []),
            }
        )
        corrections = {}
        if isinstance(human, dict):
            raw = human.get("corrections", {})
            if isinstance(raw, dict):
                corrections = raw
        return {"corrections": corrections}

    def assess(state: CopilotState) -> CopilotState:
        # Reconstruct the FROZEN draft CTO, apply the confirmed Gate-1
        # corrections (CONFIRMED/CORRECTED provenance), then call the unchanged
        # Phase-1 risk engine.  PURE — no LLM here.
        cto_data = state["cto"]
        assert cto_data is not None  # extract always populates it
        draft = cto_from_state(cto_data)
        confirmed = apply_corrections(draft, state.get("corrections", {}))

        results = engine.assess(confirmed)
        flags = [r for r in results if isinstance(r, FlagCandidate)]
        abstentions = [r for r in results if isinstance(r, Abstention)]
        return {
            "cto": cto_to_state(confirmed),
            "flags": [flag_to_state(f) for f in flags],
            "abstentions": [abstention_to_state(a) for a in abstentions],
        }

    def slice_mask(state: CopilotState) -> CopilotState:
        # Deterministic, non-bypassable honest-number node.  Run the kill
        # threshold over the frozen backtest; drop any flag whose risk category
        # is not in the passing set, then build the support-weighted trust tile.
        passing, _disabled = apply_kill_threshold(backtest_results)
        passing_categories: set[RiskCategory] = {cat for cat, _slice in passing}

        kept = [
            f
            for f in state.get("flags", [])
            if RiskCategory(str(f["category"])) in passing_categories
        ]
        summary = build_trust_summary(
            backtest_results, passing, as_of=date.today(), label_kappa=None
        )
        return {"flags": kept, "trust_summary": _trust_summary_to_state(summary)}

    def explain(state: CopilotState) -> CopilotState:
        # Verbalise each SURVIVING flag through the gated explanation loop.  The
        # faithfulness gate (NLI judge + enforce_grounding) lives inside
        # explain_with_gate; this never adds/removes a flag, only prose.
        explained: list[dict[str, object]] = []
        for flag_data in state.get("flags", []):
            flag = flag_from_state(flag_data)
            slots = build_claim_slots(flag)
            outcome = explain_with_gate(flag, slots, expl_agent, judge)
            if isinstance(outcome, ExplainedFlag):
                explained.append(
                    {
                        "flag_id": outcome.flag.flag_id,
                        "kind": "EXPLAINED",
                        "sentence": outcome.sentence,
                        "used_slot_ids": [s.slot_id for s in outcome.used_slots],
                    }
                )
            else:  # DroppedExplanation — the flag still ships with raw evidence.
                assert isinstance(outcome, DroppedExplanation)
                explained.append(
                    {
                        "flag_id": outcome.flag.flag_id,
                        "kind": "DROPPED",
                        "reason": outcome.reason,
                    }
                )
        return {"explained": explained}

    def faithfulness(state: CopilotState) -> CopilotState:
        # The gate already ran inside explain_with_gate.  This no-op assertion
        # preserves the documented topology and fails closed if any EXPLAINED
        # outcome somehow lacks a grounded sentence.
        for item in state.get("explained", []):
            if item.get("kind") == "EXPLAINED" and not item.get("sentence"):
                raise AssertionError(
                    f"Ungrounded explanation escaped the faithfulness gate: {item!r}"
                )
        return {}

    def gate2(state: CopilotState) -> CopilotState:
        # Pause for the human to accept/reject the explained flags.
        human = interrupt(
            {
                "gate": "gate2",
                "flags": state.get("flags", []),
                "explained": state.get("explained", []),
                "trust_summary": state.get("trust_summary"),
            }
        )
        accepted: list[str] = []
        if isinstance(human, dict):
            raw = human.get("accepted_flag_ids", [])
            if isinstance(raw, list):
                accepted = [str(x) for x in raw]
        return {"accepted_flag_ids": accepted}

    def finalize(state: CopilotState) -> CopilotState:
        ledger = ledger_factory()
        manifest = ledger.sign_run(
            rule_pack_version=_RULE_PACK_VERSION,
            model_version=_MODEL_VERSION,
            corpus_snapshot_id=_CORPUS_SNAPSHOT_ID,
        )
        return {"run_manifest": manifest.model_dump(mode="json")}

    # ----- fixed edges -----------------------------------------------------

    builder: StateGraph[CopilotState, None, CopilotState, CopilotState] = StateGraph(CopilotState)
    builder.add_node("extract", extract)
    builder.add_node("gate1", gate1)
    builder.add_node("assess", assess)
    builder.add_node("slice_mask", slice_mask)
    builder.add_node("explain", explain)
    builder.add_node("faithfulness", faithfulness)
    builder.add_node("gate2", gate2)
    builder.add_node("finalize", finalize)

    builder.add_edge(START, "extract")
    builder.add_edge("extract", "gate1")
    builder.add_edge("gate1", "assess")
    builder.add_edge("assess", "slice_mask")
    builder.add_edge("slice_mask", "explain")
    builder.add_edge("explain", "faithfulness")
    builder.add_edge("faithfulness", "gate2")
    builder.add_edge("gate2", "finalize")
    builder.add_edge("finalize", END)

    return builder.compile(checkpointer=checkpointer)  # type: ignore[arg-type]


def make_memory_graph(
    *,
    extractor: Extractor,
    engine: Engine,
    expl_agent: ExplanationAgent,
    judge: FaithfulnessJudge,
    ledger_factory: Callable[[], Ledger],
    backtest_results: list[BacktestResult],
) -> CompiledStateGraph[CopilotState, None, CopilotState, CopilotState]:
    """Build the graph backed by an in-memory checkpointer (tests / offline).

    The live path instead constructs a ``PostgresSaver`` over
    ``Settings.database_url`` (its own ``langgraph`` schema) and passes it to
    :func:`build_graph` — see :func:`make_postgres_checkpointer`.
    """
    return build_graph(
        extractor=extractor,
        engine=engine,
        expl_agent=expl_agent,
        judge=judge,
        ledger_factory=ledger_factory,
        backtest_results=backtest_results,
        checkpointer=MemorySaver(),
    )


def _to_psycopg_dsn(database_url: str) -> str:
    """Normalise a SQLAlchemy ``postgresql+psycopg://`` URL to a plain DSN.

    ``PostgresSaver.from_conn_string`` wants a driverless ``postgresql://`` DSN;
    ``Settings.database_url`` carries the SQLAlchemy ``+psycopg`` driver suffix.
    """
    return database_url.replace("postgresql+psycopg://", "postgresql://", 1)


@contextmanager
def make_postgres_checkpointer(database_url: str) -> Iterator[object]:
    """Yield a set-up ``PostgresSaver`` on *database_url* for the live path.

    The live FastAPI service wraps a request in this context manager and passes
    the yielded saver to :func:`build_graph`.  ``setup()`` creates the LangGraph
    checkpoint tables on first use (idempotent).  Imported lazily so the heavy
    ``psycopg_pool`` dependency is only loaded when the Postgres path is taken.
    """
    from langgraph.checkpoint.postgres import PostgresSaver

    with PostgresSaver.from_conn_string(_to_psycopg_dsn(database_url)) as saver:
        saver.setup()
        yield saver
