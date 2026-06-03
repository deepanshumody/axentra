"""Unit test for the GO/NO-GO markdown renderer (no DB, no engine)."""

from __future__ import annotations

from datetime import date

from axentra.eval.trust_tile import FamilyRow, TrustSummary
from axentra.phase2_probe import render_gonogo_md
from axentra.types import RiskCategory


def _crafted_summary() -> TrustSummary:
    rows = [
        FamilyRow(
            category=RiskCategory.ELIGIBILITY_RESTRICTIVENESS,
            slice="EGFR_ALK_NSCLC",
            precision=0.86,
            wilson_lb=0.81,
            n=42,
            passed=True,
        ),
        FamilyRow(
            category=RiskCategory.SOA_BURDEN,
            slice="HER2",
            precision=0.55,
            wilson_lb=0.40,
            n=18,
            passed=False,
        ),
    ]
    return TrustSummary(
        rows=rows,
        overall_precision=0.86,
        k_shown=1,
        m_total=2,
        as_of=date(2024, 12, 31),
        label_kappa=0.74,
        abstained=[(RiskCategory.SOA_BURDEN, "HER2")],
    )


def test_render_gonogo_md_emits_expected_sections() -> None:
    md = render_gonogo_md(_crafted_summary())

    # Title + the four required sections.
    assert "# Phase 2 GO/NO-GO Report" in md
    assert "## Decision" in md
    assert "## Per-family backtest" in md
    assert "## Trust summary" in md
    assert "## Abstained cells" in md

    # The decision rule renders NO-GO because k_shown=1 is below the >= 2 bar.
    # Assert the DECISION line (the title "GO/NO-GO Report" contains the
    # substring "NO-GO" unconditionally, so a bare substring check is vacuous).
    assert "Decision: **NO-GO**" in md

    # Per-family table carries both rows with precision + Wilson LB.
    assert "EGFR_ALK_NSCLC" in md
    assert "0.86" in md  # precision of the passing row
    assert "0.81" in md  # wilson_lb of the passing row
    assert "HER2" in md

    # Kappa gate is surfaced (Task 17 records it here).
    assert "0.74" in md
    assert "kappa" in md.lower()

    # PASS/FAIL markers per row.
    assert "PASS" in md
    assert "FAIL" in md


def test_render_gonogo_md_go_when_enough_cells_pass() -> None:
    summary = _crafted_summary()
    go_summary = TrustSummary(
        rows=summary.rows,
        overall_precision=0.86,
        k_shown=3,  # >= 2 cells clear -> GO
        m_total=5,
        as_of=date(2024, 12, 31),
        label_kappa=0.74,
        abstained=[],
    )
    md = render_gonogo_md(go_summary)
    assert "Decision: **GO**" in md
    # The DECISION must be GO, not NO-GO. (The report title legitimately contains
    # the substring "GO/NO-GO Report"; assert on the decision line, not the title.)
    assert "Decision: **NO-GO**" not in md
