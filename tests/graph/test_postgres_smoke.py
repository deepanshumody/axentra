"""PostgresSaver smoke test for the live checkpointer path (Stage-2 Task 8).

Marked ``integration`` — it needs the real Postgres at ``localhost:5432``.  It
verifies the same two-gate interrupt/resume flow as the hermetic tests, but
checkpointed through ``langgraph-checkpoint-postgres`` so the live path is
exercised end-to-end (pause at Gate-1, resume, pause at Gate-2, finalize, with
``get_state_history`` recording the audit trail).
"""

from __future__ import annotations

import pytest
from langgraph.types import Command

from axentra.graph.build import build_graph, make_postgres_checkpointer
from axentra.types import RiskCategory

from .test_build import (
    FakeEngine,
    FakeExtractor,
    _clean_explain_agent,
    _draft_cto,
    _entailing_judge,
    _flag,
    _ledger_factory,
    _passing_backtest,
    _reviews,
)

pytestmark = pytest.mark.integration


def test_postgres_checkpointer_two_gate_flow(db_url: str) -> None:
    record: list[str] = []
    extractor = FakeExtractor(_draft_cto(), _reviews(), record)
    engine = FakeEngine([_flag("elg_001", RiskCategory.ELIGIBILITY_RESTRICTIVENESS)], [], record)

    with make_postgres_checkpointer(db_url) as checkpointer:
        app = build_graph(
            extractor=extractor,
            engine=engine,
            expl_agent=_clean_explain_agent(),
            judge=_entailing_judge(),
            ledger_factory=_ledger_factory(),
            backtest_results=_passing_backtest([RiskCategory.ELIGIBILITY_RESTRICTIVENESS]),
            checkpointer=checkpointer,
        )
        cfg = {"configurable": {"thread_id": "pg-smoke-1"}}

        first = app.invoke({"source_text": "paste"}, cfg)
        assert "__interrupt__" in first
        assert app.get_state(cfg).next == ("gate1",)

        app.invoke(Command(resume={"corrections": {}}), cfg)
        assert app.get_state(cfg).next == ("gate2",)

        final = app.invoke(Command(resume={"accepted_flag_ids": ["elg_001"]}), cfg)
        assert app.get_state(cfg).next == ()
        assert final["run_manifest"] is not None
        assert final["run_manifest"]["signature"]

        # The checkpoint history is the durable audit unit.
        history = list(app.get_state_history(cfg))
        assert len(history) > 1
