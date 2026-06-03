"""Phase 2 GO/NO-GO probe: real-corpus per-biomarker-family backtest -> report.

This is the explicit project GO/NO-GO gate. The chain is::

    build_real_corpus(worklist) -> persists Study rows tagged with biomarker_family
    real_to_cto(record)         -> the SAME CTOs are turned into the engine corpus
    build_engine_from_ctos(...) -> a REAL RiskEngine over those CTOs (R1: never feed
                                   raw snapshots to the synopsis loader)
    temporal_backtest(slice_of=slice_by_biomarker_family(...)) -> per-family results
    apply_kill_threshold(results) -> which (category, family) cells clear KILL
    build_trust_summary(...)    -> support-weighted precision + Wilson LB per row

``render_gonogo_md`` turns the TrustSummary into the committed
``docs/phase2/GONOGO_REPORT.md`` artifact. The decision rule (>= 2 cells clear
honestly) is rendered explicitly so the human executor can read GO vs NO-GO.

OFFLINE vs LIVE (R10): the OFFLINE unit/integration tests inject a FakeEmbedder
and assert STRUCTURE (per-family rows produced), never a specific precision. The
LIVE go/no-go run (Task 16) injects a REAL embedder via select_embedder so the
precision number is genuine.

R1 -- engine from CTOs, NOT snapshots: ``run_gonogo`` builds CTOs via
``real_to_cto`` and feeds THOSE CTOs to ``build_engine_from_ctos``. It NEVER
passes snapshot JSON / file paths to ``build_engine_from_corpus`` (which calls
``load_cto_from_synopsis`` -> ``to_cto`` and RAISES ``missing axentraExtensions``
on a genuine record).
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from datetime import date
from pathlib import Path

from sqlalchemy.orm import Session

from axentra.comparator.embeddings import Embedder
from axentra.cto.schema import CanonicalTrialObject
from axentra.eval.backtest import temporal_backtest
from axentra.eval.kill_threshold import apply_kill_threshold
from axentra.eval.slice import slice_by_biomarker_family
from axentra.eval.trust_tile import TrustSummary, build_trust_summary
from axentra.ingest.change_type import classify_change
from axentra.ingest.cohort import NctSpec
from axentra.ingest.ctgov import CtGovRecord
from axentra.ingest.diff import diff_versions
from axentra.ingest.history import HistoryClient
from axentra.ingest.real_to_cto import real_to_cto
from axentra.types import AmendmentEvent

_LOGGER = logging.getLogger(__name__)

# A NO-GO unless at least this many (category, family) cells clear KILL honestly.
GONOGO_MIN_PASSING_CELLS: int = 2


def _load_records(snapshot_dir: str, nct_id: str) -> list[CtGovRecord]:
    """Load a single NCT snapshot JSON and reconstruct ordered ``CtGovRecord``s.

    Reuses :meth:`HistoryClient._reconstruct` (R2: two-arg signature ``(nct_id,
    body)``, transport-less via ``HistoryClient(transport=None)``) so the
    version-ordering + ``submittedDate``-lifting logic is identical to the
    scraper. Records are returned oldest..newest.
    """
    snapshot_path = Path(snapshot_dir) / f"{nct_id}.json"
    with snapshot_path.open("r", encoding="utf-8") as handle:
        body: dict[str, object] = json.load(handle)
    # R2: transport-less HistoryClient — only the pure ._reconstruct is called.
    client = HistoryClient(transport=None)  # type: ignore[arg-type]
    return client._reconstruct(nct_id, body)


def _submitted_date(record: CtGovRecord) -> date | None:
    """Parse a version's submitted date to a real ``date`` (no ``str|None`` sentinel).

    Prefer the ``submittedDate`` key ``_reconstruct`` lifts into ``record.raw``;
    fall back to ``protocolSection.statusModule.lastUpdateSubmitDate``; else
    return ``None`` so the caller SKIPS-WITH-LOG rather than silently mis-dating
    the version (never a ``date(1900, 1, 1)`` sentinel, never a raw ``str`` into
    ``diff_versions``).
    """
    raw = record.raw
    value = raw.get("submittedDate")
    if isinstance(value, str) and value.strip():
        return date.fromisoformat(value)
    section = raw.get("protocolSection")
    if isinstance(section, dict):
        status = section.get("statusModule")
        if isinstance(status, dict):
            last = status.get("lastUpdateSubmitDate")
            if isinstance(last, str) and last.strip():
                return date.fromisoformat(last)
    return None


def _build_trials_and_ground_truth(
    snapshot_dir: str,
    worklist: list[NctSpec],
) -> tuple[list[CanonicalTrialObject], dict[str, list[AmendmentEvent]], dict[str, str]]:
    """Turn each NCT's snapshot into (oldest-version CTO, real amendment events).

    The oldest version is the pre-amendment design we score; ground-truth events
    are the real diffs between consecutive versions. ``family_lookup`` maps
    ``nct_id -> biomarker_family`` so the slice function can bucket by family.

    Date handling: each version's ``submittedDate`` is parsed to a real ``date``
    (R9); the diff between two consecutive versions is dated by the LATER
    version's submitted date. A version with no usable submitted date is
    skipped-with-log (never silently mis-dated), so by the time ``diff_versions``
    runs every retained version carries a real ``date``.
    """
    trials: list[CanonicalTrialObject] = []
    ground_truth: dict[str, list[AmendmentEvent]] = defaultdict(list)
    family_lookup: dict[str, str] = {}

    for spec in worklist:
        records = _load_records(snapshot_dir, spec.nct_id)

        # Keep only versions we can date (skip-with-log; never a sentinel date).
        dated: list[tuple[CtGovRecord, date]] = []
        for record in records:
            submitted = _submitted_date(record)
            if submitted is None:
                _LOGGER.warning(
                    "no submittedDate for %s v%s -- skipping version",
                    spec.nct_id,
                    record.version,
                )
                continue
            dated.append((record, submitted))

        if not dated:
            continue
        family_lookup[spec.nct_id] = spec.biomarker_family

        # Score the oldest (pre-amendment) design.
        oldest_record, _oldest_date = dated[0]
        trials.append(real_to_cto(oldest_record, biomarker_family=spec.biomarker_family))

        # Real amendment events = diffs between consecutive dated versions.
        for (prev_record, _prev_date), (curr_record, curr_date) in zip(
            dated, dated[1:], strict=False
        ):
            event = diff_versions(
                real_to_cto(prev_record, biomarker_family=spec.biomarker_family),
                real_to_cto(curr_record, biomarker_family=spec.biomarker_family),
                prev_version=prev_record.version,
                curr_version=curr_record.version,
                submitted_date=curr_date,
            )
            _category, is_substantial = classify_change(event)
            event = event.model_copy(update={"is_substantial": is_substantial})
            ground_truth[spec.nct_id].append(event)

    return trials, dict(ground_truth), family_lookup


def _persist_corpus(session: Session, snapshot_dir: str, worklist: list[NctSpec]) -> str:
    """Thin wrapper over build_real_corpus so run_gonogo has one persistence seam."""
    from axentra.corpus.build_real import build_real_corpus

    return build_real_corpus(worklist, session, snapshot_dir)


def run_gonogo(
    session: Session,
    snapshot_dir: str,
    worklist: list[NctSpec],
    train_cutoff: date,
    test_window: tuple[date, date],
    label_kappa: float | None,
    *,
    embedder: Embedder | None = None,
) -> TrustSummary:
    """Run the full real-corpus per-family backtest and produce a TrustSummary.

    R1: builds CTOs via ``real_to_cto`` and feeds THOSE CTOs to
    ``build_engine_from_ctos`` (NOT snapshot JSON to a synopsis loader). R10:
    pass a ``FakeEmbedder`` for OFFLINE tests; pass ``select_embedder(settings)``
    for the LIVE run.
    """
    # Local import avoids a CLI<->probe import cycle (cli imports probe helpers too).
    from axentra.cli import build_engine_from_ctos
    from axentra.config import Settings

    # 1. Persist the real corpus (tags Study.biomarker_family); idempotent upsert.
    corpus_snapshot_id = _persist_corpus(session, snapshot_dir, worklist)

    # 2. Build trials + real ground-truth + family lookup from the SAME snapshots.
    trials, ground_truth, family_lookup = _build_trials_and_ground_truth(snapshot_dir, worklist)

    # 3. Real engine over those CTOs (R1). A FakeEmbedder probe runs on a tiny
    #    corpus, so min_support=1; the LIVE embedder run uses the configured floor.
    engine = build_engine_from_ctos(
        trials,
        min_support=Settings().min_support if embedder is None else 1,
        embedder=embedder,
    )

    # 4. Per-family backtest via slice_of=slice_by_biomarker_family.
    slice_of = slice_by_biomarker_family(family_lookup)
    results = temporal_backtest(
        engine,
        trials,
        ground_truth,
        train_cutoff=train_cutoff,
        test_window=test_window,
        slice_of=slice_of,
    )

    # 5. Kill-threshold partition + trust summary (Wilson LB per row).
    passing, _disabled = apply_kill_threshold(results)
    summary = build_trust_summary(
        results,
        passing,
        as_of=train_cutoff,
        label_kappa=label_kappa,
    )
    # corpus_snapshot_id is informational; the summary carries the decision payload.
    _ = corpus_snapshot_id
    return summary


def _decision(summary: TrustSummary) -> tuple[str, str]:
    """Return (decision, rationale) per the >= GONOGO_MIN_PASSING_CELLS rule."""
    if summary.k_shown >= GONOGO_MIN_PASSING_CELLS:
        return (
            "GO",
            f"{summary.k_shown} of {summary.m_total} (category, family) cells clear "
            f"the KILL threshold (precision >= 0.80). Proceed to Stage 2.",
        )
    return (
        "NO-GO",
        f"Only {summary.k_shown} of {summary.m_total} (category, family) cells clear "
        f"the KILL threshold (need >= {GONOGO_MIN_PASSING_CELLS}). STOP and invoke the "
        f"contingency (relax coverage, narrow family, or ship as research-preview).",
    )


def render_gonogo_md(summary: TrustSummary) -> str:
    """Render the committed docs/phase2/GONOGO_REPORT.md content from a TrustSummary."""
    decision, rationale = _decision(summary)
    kappa_text = (
        f"{summary.label_kappa:.2f}" if summary.label_kappa is not None else "not yet labeled"
    )

    lines: list[str] = []
    lines.append("# Phase 2 GO/NO-GO Report")
    lines.append("")
    lines.append(f"_As of {summary.as_of.isoformat()}._")
    lines.append("")

    lines.append("## Decision")
    lines.append("")
    lines.append(f"Decision: **{decision}**")
    lines.append("")
    lines.append(rationale)
    lines.append("")
    lines.append(
        f"Cells clearing KILL: **{summary.k_shown} / {summary.m_total}**. "
        f"Support-weighted precision over passing cells: **{summary.overall_precision:.3f}**."
    )
    lines.append("")
    lines.append(
        f"Label adjudication Cohen's kappa: **{kappa_text}** "
        "(GATE: precision is only trustworthy once kappa >= 0.70 -- see Task 17)."
    )
    lines.append("")

    lines.append("## Per-family backtest")
    lines.append("")
    lines.append("| Category | Biomarker family | Precision | Wilson LB (95%) | n | Result |")
    lines.append("| --- | --- | ---: | ---: | ---: | --- |")
    for row in summary.rows:
        marker = "PASS" if row.passed else "FAIL"
        lines.append(
            f"| {row.category.value} | {row.slice} | "
            f"{row.precision:.2f} | {row.wilson_lb:.2f} | {row.n} | {marker} |"
        )
    lines.append("")

    lines.append("## Trust summary")
    lines.append("")
    lines.append(
        "Overall precision is **support-weighted over passing cells only** (a cell that "
        "fails KILL contributes no precision to the headline number). Each row's Wilson "
        "lower bound is the honest floor of precision at 95% confidence given its support."
    )
    lines.append("")

    lines.append("## Abstained cells")
    lines.append("")
    if summary.abstained:
        for category, family in summary.abstained:
            lines.append(f"- {category.value} / {family} (insufficient support or failed KILL)")
    else:
        lines.append("- None.")
    lines.append("")

    return "\n".join(lines)
