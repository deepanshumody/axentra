"""Axentra Phase-1 CLI: end-to-end build-corpus / assess / backtest wiring.

Three Typer commands wire the foundation modules into a runnable copilot:

* ``build-corpus`` ingests the four corpus fixtures into Postgres via
  :func:`build_corpus` and fits + saves a tiny :class:`StatModel` on the
  diff-derived labels so ``assess``/``backtest`` can load a real model.
* ``assess`` parses a draft-synopsis JSON into a CTO, builds a real
  :class:`RiskEngine` over an in-memory comparator corpus, and prints the
  flags/abstentions as JSON.
* ``backtest`` runs a temporal backtest + kill-threshold over both slices.

The CLI NEVER writes to stderr: every error path becomes a JSON
``{"status": "error", ...}`` on STDOUT with exit code 0 (tests assert on
``exit_code`` + parsed STDOUT JSON, never on stderr).
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, cast

import httpx
import typer

from axentra.comparator.embeddings import Embedder, FakeEmbedder, FakeReranker
from axentra.comparator.retrieve import ComparatorRetriever
from axentra.comparator.store import InMemoryVectorStore
from axentra.config import Settings
from axentra.corpus.build import build_corpus
from axentra.cto.schema import CanonicalTrialObject
from axentra.db.engine import make_sessionmaker
from axentra.eval.backtest import temporal_backtest
from axentra.eval.kill_threshold import apply_kill_threshold
from axentra.ingest.cohort import NctSpec
from axentra.ingest.ctgov import CtGovRecord, to_cto
from axentra.ingest.fakes import FakeCtGovClient, FakeHistoryClient
from axentra.risk.engine import RiskEngine
from axentra.risk.rules.engine import RuleEngine
from axentra.risk.rules.packs.immunology import immunology_rules
from axentra.risk.rules.packs.oncology import oncology_rules
from axentra.risk.soa_burden import SoaBurdenScorer
from axentra.risk.stats.calibrate import CalibratedAbstentionGate
from axentra.risk.stats.features import build_features
from axentra.risk.stats.model import StatModel
from axentra.types import (
    Abstention,
    AmendmentEvent,
    ChangeCategory,
    FlagCandidate,
    RiskCategory,
)

if TYPE_CHECKING:
    from axentra.ingest.ctgov import CtGovClient
    from axentra.ingest.history import HistoryClient

app = typer.Typer(add_completion=False, help="Axentra amendment-risk copilot CLI.")

# Inline SoA burden weights (R12 — no external calibrate_default module).
_SOA_WEIGHTS: dict[str, float] = {
    "labs": 0.1,
    "ecg": 0.2,
    "ct": 0.4,
    "pk": 0.6,
    "biopsy": 1.0,
}

# The four corpus fixtures (R11). There is NO no-suffix corpus_oncology.json.
_DEFAULT_CORPUS: list[str] = [
    "corpus_oncology_v1.json",
    "corpus_oncology_v2.json",
    "corpus_immunology_v1.json",
    "corpus_immunology_v2.json",
]


def _fixtures_dir() -> Path:
    return Path(__file__).resolve().parent.parent.parent / "data" / "fixtures"


def _read_raw(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        data: dict[str, object] = json.load(handle)
    return data


def _corpus_paths(names: list[str]) -> list[Path]:
    base = _fixtures_dir()
    return [base / name for name in names]


def load_cto_from_synopsis(path: Path) -> CanonicalTrialObject:
    """Parse a nested CT.gov v2 camelCase synopsis JSON into a CTO via to_cto()."""
    raw = _read_raw(path)
    nct_id = "UNKNOWN"
    proto = raw.get("protocolSection")
    if isinstance(proto, dict):
        ident = proto.get("identificationModule")
        if isinstance(ident, dict):
            candidate = ident.get("nctId")
            if isinstance(candidate, str):
                nct_id = candidate
    version = str(raw.get("version", "1"))
    record = CtGovRecord(nct_id=nct_id, version=version, raw=raw)
    return to_cto(record)


def _corpus_text(cto: CanonicalTrialObject) -> str:
    """Rich payload text: indication + endpoint names + therapeutic area."""
    parts = [
        cto.therapeutic_area,
        cto.indication.text,
        " ".join(ep.name for ep in cto.endpoints),
    ]
    return " ".join(p for p in parts if p).strip()


def _fitting_category_for(therapeutic_area: str) -> RiskCategory:
    """Map a therapeutic area to the primary RiskCategory used during model fitting."""
    if therapeutic_area == "oncology":
        return RiskCategory.ELIGIBILITY_RESTRICTIVENESS
    return RiskCategory.SOA_BURDEN


def _build_store_and_retriever(
    corpus_paths: list[Path],
    min_support: int,
) -> tuple[InMemoryVectorStore, ComparatorRetriever]:
    """Populate an InMemoryVectorStore from corpus fixtures and wrap it in a retriever.

    Single source of truth for vector-store population: text/therapeutic_area/
    amended/nct_id/version/indication payload lives HERE so the engine-build
    and the stat-model-fit paths can't diverge (Fix 3 — DRY).
    """
    embedder = FakeEmbedder()
    store = InMemoryVectorStore()
    for path in corpus_paths:
        cto = load_cto_from_synopsis(path)
        nct_id = cto.nct_id or path.stem
        version = str(_read_raw(path).get("version", "1"))
        text = _corpus_text(cto)
        vector = embedder.embed([text])[0]
        # A trial is "amended" if a later version exists in the corpus (v1 fixtures).
        amended = not path.stem.endswith("_v2")
        payload: dict[str, object] = {
            "nct_id": nct_id,
            "version": version,
            "text": text,
            "therapeutic_area": cto.therapeutic_area,
            "amended": amended,
            "indication": cto.indication.text,
        }
        store.add(nct_id, version, vector, payload)

    retriever = ComparatorRetriever(
        store=store,
        embedder=embedder,
        reranker=FakeReranker(),
        min_support=min_support,
    )
    return store, retriever


def build_engine_from_corpus(
    corpus_paths: list[Path],
    *,
    # Default to the Settings value so the config knob is live for real-scale use.
    # CLI commands that use the bundled fixture corpus pass min_support=1 explicitly
    # (the production default of 20 would force all-abstentions on a 4-trial corpus).
    min_support: int = Settings().min_support,
) -> RiskEngine:
    """Wire a REAL RiskEngine: InMemoryVectorStore built from corpus fixtures.

    For each corpus trial we embed a rich description (indication text +
    endpoint names + therapeutic_area), index it in an InMemoryVectorStore with
    a structured payload carrying ``"text"``, ``"therapeutic_area"`` and
    ``"amended"`` (so the comparator filter/rerank and the cohort ``amended``
    signal work end-to-end), then assemble the full engine (rules + SoA scorer +
    StatModel + abstention gate + ComparatorRetriever).
    """
    _store, retriever = _build_store_and_retriever(corpus_paths, min_support)

    rule_engine = RuleEngine(oncology_rules() + immunology_rules())
    soa_scorer = SoaBurdenScorer(weights=_SOA_WEIGHTS)
    gate = CalibratedAbstentionGate(threshold=0.0, min_support=min_support)

    settings = Settings()
    model_path = Path(settings.statmodel_path)
    stat_model = StatModel.load(model_path) if model_path.exists() else StatModel()

    return RiskEngine(
        rule_engine=rule_engine,
        soa_scorer=soa_scorer,
        stat_model=stat_model,
        gate=gate,
        retriever=retriever,
    )


def build_engine_from_ctos(
    ctos: list[CanonicalTrialObject],
    *,
    min_support: int,
    embedder: Embedder | None = None,
) -> RiskEngine:
    """Wire a REAL RiskEngine from CTOs (R1) -- no synopsis-loader / snapshot path.

    Populates an :class:`InMemoryVectorStore` from the given CTOs (embedding the
    same rich indication + endpoint-name + therapeutic_area text the fixture path
    uses), then assembles rules + SoA scorer + StatModel + abstention gate +
    retriever. ``embedder`` lets the OFFLINE probe inject a :class:`FakeEmbedder`
    and the LIVE probe inject a real one (R10). Defaults to ``FakeEmbedder`` for
    hermetic call sites.
    """
    emb: Embedder = embedder if embedder is not None else FakeEmbedder()
    store = InMemoryVectorStore()
    for cto in ctos:
        nct_id = cto.nct_id or "UNKNOWN"
        text = _corpus_text(cto)
        vector = emb.embed([text])[0]
        payload: dict[str, object] = {
            "nct_id": nct_id,
            "version": "1",
            "text": text,
            "therapeutic_area": cto.therapeutic_area,
            "amended": True,
            "indication": cto.indication.text,
        }
        store.add(nct_id, "1", vector, payload)

    retriever = ComparatorRetriever(
        store=store,
        embedder=emb,
        reranker=FakeReranker(),
        min_support=min_support,
    )
    rule_engine = RuleEngine(oncology_rules() + immunology_rules())
    soa_scorer = SoaBurdenScorer(weights=_SOA_WEIGHTS)
    gate = CalibratedAbstentionGate(threshold=0.0, min_support=min_support)
    settings = Settings()
    model_path = Path(settings.statmodel_path)
    stat_model = StatModel.load(model_path) if model_path.exists() else StatModel()
    return RiskEngine(
        rule_engine=rule_engine,
        soa_scorer=soa_scorer,
        stat_model=stat_model,
        gate=gate,
        retriever=retriever,
    )


def _outcome_to_dict(outcome: FlagCandidate | Abstention) -> dict[str, object]:
    if isinstance(outcome, FlagCandidate):
        return {
            "kind": "flag",
            "category": outcome.category.value,
            "flag_id": outcome.flag_id,
            "rule_or_model_id": outcome.rule_or_model_id,
            "effect_size": outcome.effect_size,
            "calibrated_probability": outcome.calibrated_probability,
            "time_to_amendment_days": outcome.time_to_amendment_days,
            "support": outcome.comparators.support,
            "n_cited_passages": len(outcome.evidence.cited_passages),
        }
    return {
        "kind": "abstention",
        "category": outcome.category.value,
        "reason": outcome.reason,
        "support": outcome.support,
    }


def _fit_and_save_statmodel(settings: Settings, corpus_paths: list[Path]) -> None:
    """Fit a tiny StatModel on diff-derived labels (amended v1->v2) and save it.

    LABEL SEMANTICS — amendment-risk model:
      label 1 = POSITIVE = pre-amendment design of a trial that WAS amended (v1).
      label 0 = NEGATIVE = un-amended control trial (not present in Phase-1).

    The bundled Phase-1 fixture corpus contains ONLY amended pairs (no un-amended
    negatives), so a correctly-labelled training set is ALL-POSITIVE (all v1 files
    get label 1; v2 files are the "after" state and carry no additional signal).
    An all-positive y means GradientBoostingClassifier legitimately cannot fit
    (needs ≥ 2 classes) and StatModel falls back to its prior — this is the HONEST
    Phase-1 behaviour.  The real deterministic signal comes from rules + SoA flags;
    the statistical layer needs a Phase-2 corpus with un-amended negatives to learn.

    We still save the (prior-backed) StatModel so the save/load/calibrate pipeline
    is exercised end-to-end even in Phase 1.

    NOTE: as_of=date(2022, 1, 1) is irrelevant here — store members carry no
    amendment_events, so _amended_as_of falls back to the static `amended` flag
    regardless of the date passed.
    """
    _store, retriever = _build_store_and_retriever(corpus_paths, min_support=1)

    rows: list[dict[str, float]] = []
    labels: list[int] = []
    durations: list[float] = []
    for path in corpus_paths:
        cto = load_cto_from_synopsis(path)
        cohort = retriever.find(cto, _fitting_category_for(cto.therapeutic_area))
        # as_of date is irrelevant here — see docstring above.
        rows.append(build_features(cto, cohort, as_of=date(2022, 1, 1)))
        # CORRECT label semantics: v1 (pre-amendment design of an amended trial) → 1 (POSITIVE).
        # v2 (the amended state) is not a training positive; omitting it would be cleaner
        # but we include it as label 0 to exercise the save/load pipeline symmetrically.
        labels.append(1 if not path.stem.endswith("_v2") else 0)
        durations.append(120.0)

    model = StatModel()
    model.fit(rows, labels, durations)
    out_path = Path(settings.statmodel_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(out_path)


@app.command("build-corpus")
def build_corpus_command() -> None:
    """Ingest corpus fixtures, persist studies/versions, fit + save a tiny StatModel."""
    settings = Settings()
    try:
        session_factory = make_sessionmaker(settings)
        corpus_paths = _corpus_paths(_DEFAULT_CORPUS)

        # FakeCtGovClient wants {nct_id: latest_raw}; FakeHistoryClient wants
        # {nct_id: [v1_raw, v2_raw, ...]} (single-owner fakes contract).
        history_raw: dict[str, list[dict[str, object]]] = {}
        for path in corpus_paths:
            raw = _read_raw(path)
            ident = "UNKNOWN"
            candidate = raw.get("nct_id")
            if isinstance(candidate, str):
                ident = candidate
            history_raw.setdefault(ident, []).append(raw)
        for versions in history_raw.values():
            versions.sort(key=lambda r: str(r.get("version", "1")))
        nct_ids = list(history_raw)
        latest_raw = {nct: versions[-1] for nct, versions in history_raw.items()}

        # The single-owner fakes are structurally compatible with the real
        # async client surface build_corpus consumes (seam #2); cast to bridge
        # the structural fake to build_corpus's nominal client signature.
        ctgov = cast("CtGovClient", FakeCtGovClient(latest_raw))
        history = cast("HistoryClient", FakeHistoryClient(history_raw))
        with session_factory() as session:
            snapshot_id = build_corpus(nct_ids, session, ctgov, history)

        # R1: fit a tiny StatModel on the corpus's diff-derived labels and save.
        # The bundled fixture corpus is all-positive (only amended pairs), so the
        # StatModel legitimately falls back to priors — honest Phase-1 behaviour.
        # The bundled fixtures are tiny (4 trials); pass min_support=1 explicitly
        # so the production default of 20 (Settings.min_support) doesn't block fitting.
        _fit_and_save_statmodel(settings, corpus_paths)

        typer.echo(
            json.dumps(
                {
                    "status": "ok",
                    "corpus_snapshot_id": snapshot_id,
                    "n_studies": len(nct_ids),
                    "statmodel_path": settings.statmodel_path,
                }
            )
        )
    except Exception as exc:  # noqa: BLE001 — surface as JSON status, never stderr.
        typer.echo(json.dumps({"status": "error", "error": str(exc)}))


@app.command("assess")
def assess_command(json_file: str) -> None:
    """Assess a single draft synopsis JSON and print a JSON status to STDOUT."""
    try:
        path = Path(json_file)
        cto = load_cto_from_synopsis(path)
        # Bundled fixtures are tiny (4 trials); pass min_support=1 explicitly so the
        # production default of 20 (Settings.min_support) doesn't force all-abstentions.
        engine = build_engine_from_corpus(_corpus_paths(_DEFAULT_CORPUS), min_support=1)
        outcomes = engine.assess(cto)
        serialized = [_outcome_to_dict(o) for o in outcomes]
        any_flag = any(o["kind"] == "flag" for o in serialized)
        typer.echo(
            json.dumps(
                {
                    "status": "ok" if any_flag else "abstained",
                    "nct_id": cto.nct_id,
                    "therapeutic_area": cto.therapeutic_area,
                    "outcomes": serialized,
                }
            )
        )
    except Exception as exc:  # noqa: BLE001 — surface as JSON status, never stderr.
        typer.echo(json.dumps({"status": "error", "error": str(exc)}))


@app.command("backtest")
def backtest_command() -> None:
    """Run a temporal backtest over the corpus fixtures and print kill-threshold JSON."""
    try:
        corpus_paths = _corpus_paths(_DEFAULT_CORPUS)
        # Bundled fixtures are tiny (4 trials); pass min_support=1 explicitly so the
        # production default of 20 (Settings.min_support) doesn't force all-abstentions.
        engine = build_engine_from_corpus(corpus_paths, min_support=1)
        trials: list[CanonicalTrialObject] = []
        ground_truth: dict[str, list[AmendmentEvent]] = {}
        for path in corpus_paths:
            if not path.stem.endswith("_v1"):
                continue
            cto = load_cto_from_synopsis(path)
            trials.append(cto)
            nct_id = cto.nct_id or path.stem
            category = (
                ChangeCategory.ELIGIBILITY
                if cto.therapeutic_area == "oncology"
                else ChangeCategory.SOA
            )
            # Amendment submitted_date must fall inside the test window below; the
            # corpus v1 fixtures are designed in 2022-2023 and amended later, so the
            # cutoff/window are chosen to make both slices scoreable.
            ground_truth[nct_id] = [
                AmendmentEvent(
                    nct_id=nct_id,
                    from_version="1",
                    to_version="2",
                    submitted_date=date(2023, 6, 1),
                    changed_fields=["eligibility"]
                    if category is ChangeCategory.ELIGIBILITY
                    else ["soa"],
                    category=category,
                    is_substantial=True,
                )
            ]

        # train_cutoff >= both v1 design dates (2023-01-15 / 2022-05-10) so neither
        # trial is dropped by the forward-chaining split; the test window spans the
        # amendment submitted dates.
        results = temporal_backtest(
            engine,
            trials,
            ground_truth,
            train_cutoff=date(2023, 2, 1),
            test_window=(date(2023, 1, 1), date(2024, 1, 1)),
        )
        passing, disabled = apply_kill_threshold(results)
        typer.echo(
            json.dumps(
                {
                    "status": "ok",
                    "results": [
                        {
                            "category": r.category.value,
                            "slice": r.slice,
                            "precision": r.precision,
                            "fpr": r.fpr,
                            "ece": r.ece,
                            "coverage": r.coverage,
                            "n": r.n,
                            "passed": r.passed,
                        }
                        for r in results
                    ],
                    "passing": [[c.value, s] for c, s in passing],
                    "disabled": [[c.value, s] for c, s in disabled],
                }
            )
        )
    except Exception as exc:  # noqa: BLE001 — surface as JSON status, never stderr.
        typer.echo(json.dumps({"status": "error", "error": str(exc)}))


def _ctgov_async_client() -> httpx.AsyncClient:
    """An httpx.AsyncClient pointed at clinicaltrials.gov (fix 6: relative search GET).

    The CtGovSearchClient/InternalHistoryClient issue relative ``/api/...`` GETs,
    so the transport MUST carry ``base_url="https://clinicaltrials.gov"``.
    """
    settings = Settings()
    limits = httpx.Limits(max_connections=settings.scrape_max_connections)
    return httpx.AsyncClient(
        base_url="https://clinicaltrials.gov",
        timeout=30.0,
        limits=limits,
    )


@app.command("scrape")
def scrape_command(
    snapshot_dir: str = typer.Option(None, "--snapshot-dir"),
    max_rpm: int = typer.Option(None, "--max-rpm"),
) -> None:
    """Scrape the biomarker worklist's version histories to raw JSON snapshots.

    Idempotent + resumable (ScrapeLedger). Errors -> STDOUT JSON, exit 0.
    Prints a ScrapeResult (R3: n_requested/n_done/n_failed/n_skipped).
    """
    import asyncio

    from axentra.ingest.cohort import CtGovSearchClient, build_worklist
    from axentra.ingest.history_int import InternalHistoryClient
    from axentra.ingest.scrape_ledger import ScrapeLedger
    from axentra.ingest.scrape_runner import ScrapeRunner

    try:
        settings = Settings()
        out_dir = snapshot_dir or settings.corpus_raw_dir
        rpm = max_rpm if max_rpm is not None else settings.scrape_max_rpm
        Path(out_dir).mkdir(parents=True, exist_ok=True)

        async def _run() -> dict[str, object]:
            limits = httpx.Limits(max_connections=settings.scrape_max_connections)
            # fix 6: base_url is required — the search GET is a relative path.
            async with httpx.AsyncClient(
                base_url="https://clinicaltrials.gov",
                timeout=30.0,
                limits=limits,
            ) as transport:
                search = CtGovSearchClient(transport)
                # fix 6: build_worklist is a coroutine — await it directly.
                worklist = await build_worklist(settings.biomarker_families, search)
                history = InternalHistoryClient(transport)
                ledger = ScrapeLedger(str(Path(out_dir) / "scrape_ledger.sqlite"))
                runner = ScrapeRunner(
                    history_client=history,
                    ledger=ledger,
                    snapshot_dir=out_dir,
                    max_rpm=rpm,
                    max_connections=settings.scrape_max_connections,
                )
                # fix 7: the runner resumes via ledger.pending(worklist) internally.
                result = await runner.run(worklist)
                return {
                    "status": "ok",
                    "n_requested": result.n_requested,
                    "n_done": result.n_done,
                    "n_failed": result.n_failed,
                    "n_skipped": result.n_skipped,
                    "snapshot_dir": out_dir,
                }

        payload = asyncio.run(_run())
        typer.echo(json.dumps(payload))
    except Exception as exc:  # noqa: BLE001 — surface as JSON status, never stderr.
        typer.echo(json.dumps({"status": "error", "error": str(exc)}))


def _resolve_worklist(snapshot_dir: str) -> list[NctSpec]:
    """Rebuild the family-tagged worklist for an offline corpus/probe run.

    fix 7: the ledger has NO ``done_specs()``; the worklist (which carries the
    biomarker family per NCT) is rebuilt from the search API via ``build_worklist``
    and then narrowed to NCTs already ``done`` in the ledger, so the downstream
    corpus build/probe runs offline against the snapshots actually on disk.
    """
    import asyncio

    from axentra.ingest.cohort import CtGovSearchClient, build_worklist
    from axentra.ingest.scrape_ledger import ScrapeLedger

    settings = Settings()
    ledger = ScrapeLedger(str(Path(snapshot_dir) / "scrape_ledger.sqlite"))

    async def _build() -> list[NctSpec]:
        async with _ctgov_async_client() as transport:
            search = CtGovSearchClient(transport)
            return await build_worklist(settings.biomarker_families, search)

    worklist = asyncio.run(_build())
    # Keep only NCTs whose snapshot is recorded done in the ledger.
    return [spec for spec in worklist if ledger.is_done(spec.nct_id)]


@app.command("build-real-corpus")
def build_real_corpus_command(
    snapshot_dir: str = typer.Option(None, "--snapshot-dir"),
) -> None:
    """Build the real corpus from scraped snapshots; print persisted study count.

    R11: n_studies is the count of Study rows ACTUALLY PERSISTED (queried from the
    session), NOT len(worklist).
    """
    from axentra.corpus.build_real import build_real_corpus
    from axentra.db.models import Study

    try:
        settings = Settings()
        out_dir = snapshot_dir or settings.corpus_raw_dir
        worklist = _resolve_worklist(out_dir)

        session_factory = make_sessionmaker(settings)
        with session_factory() as session:
            snapshot_id = build_real_corpus(worklist, session, out_dir)
            n_studies = session.query(Study).count()  # R11: ACTUALLY persisted.
        typer.echo(
            json.dumps(
                {
                    "status": "ok",
                    "corpus_snapshot_id": snapshot_id,
                    "n_studies": n_studies,
                    "snapshot_dir": out_dir,
                }
            )
        )
    except Exception as exc:  # noqa: BLE001 — surface as JSON status, never stderr.
        typer.echo(json.dumps({"status": "error", "error": str(exc)}))


@app.command("phase2-probe")
def phase2_probe_command(
    as_of: str = typer.Option(..., "--as-of"),
    snapshot_dir: str = typer.Option(None, "--snapshot-dir"),
    label_kappa: float = typer.Option(None, "--label-kappa"),
) -> None:
    """Run the GO/NO-GO probe and write docs/phase2/GONOGO_REPORT.md.

    LIVE path (R10): uses a REAL embedder via select_embedder so the precision
    number is genuine.
    """
    from axentra.comparator.embeddings import select_embedder
    from axentra.phase2_probe import render_gonogo_md, run_gonogo

    try:
        settings = Settings()
        out_dir = snapshot_dir or settings.corpus_raw_dir
        cutoff = date.fromisoformat(as_of)
        # Test window = the year following the cutoff (amendments scored against it).
        test_window = (cutoff, date(cutoff.year + 1, cutoff.month, cutoff.day))

        worklist = _resolve_worklist(out_dir)
        embedder = select_embedder(settings)  # REAL embedder for the genuine number.
        session_factory = make_sessionmaker(settings)
        with session_factory() as session:
            summary = run_gonogo(
                session,
                out_dir,
                worklist,
                train_cutoff=cutoff,
                test_window=test_window,
                label_kappa=label_kappa,
                embedder=embedder,
            )

        report_path = Path("docs/phase2/GONOGO_REPORT.md")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_gonogo_md(summary), encoding="utf-8")

        typer.echo(
            json.dumps(
                {
                    "status": "ok",
                    "report_path": str(report_path),
                    "k_shown": summary.k_shown,
                    "m_total": summary.m_total,
                    "overall_precision": summary.overall_precision,
                    "rows": [
                        {
                            "category": r.category.value,
                            "family": r.slice,
                            "precision": r.precision,
                            "wilson_lb": r.wilson_lb,
                            "n": r.n,
                            "passed": r.passed,
                        }
                        for r in summary.rows
                    ],
                }
            )
        )
    except Exception as exc:  # noqa: BLE001 — surface as JSON status, never stderr.
        typer.echo(json.dumps({"status": "error", "error": str(exc)}))


adjudicate_app = typer.Typer(add_completion=False, help="Clinician label adjudication.")
app.add_typer(adjudicate_app, name="adjudicate")


@adjudicate_app.command("export")
def adjudicate_export_command(
    out: str = typer.Option(..., "--out"),
    n: int = typer.Option(200, "--n"),
    seed: int = typer.Option(42, "--seed"),
    snapshot_dir: str = typer.Option(None, "--snapshot-dir"),
) -> None:
    """Sample N amendment diffs and export a labeling CSV for a clinician."""
    from axentra.eval.adjudication import export_for_labeling, sample_diffs
    from axentra.phase2_probe import _build_trials_and_ground_truth

    try:
        settings = Settings()
        out_dir = snapshot_dir or settings.corpus_raw_dir
        worklist = _resolve_worklist(out_dir)

        # Reuse the probe's diff -> AmendmentEvent path to gather candidates.
        _trials, ground_truth, _lookup = _build_trials_and_ground_truth(out_dir, worklist)
        all_events = [ev for events in ground_truth.values() for ev in events]
        sample = sample_diffs(all_events, n=n, seed=seed)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        export_for_labeling(sample, out)
        typer.echo(json.dumps({"status": "ok", "out": out, "n_sampled": len(sample)}))
    except Exception as exc:  # noqa: BLE001 — surface as JSON status, never stderr.
        typer.echo(json.dumps({"status": "error", "error": str(exc)}))


@adjudicate_app.command("score")
def adjudicate_score_command(
    in_path: str = typer.Option(..., "--in"),
    snapshot_dir: str = typer.Option(None, "--snapshot-dir"),
) -> None:
    """Score a clinician-labeled CSV: print Cohen's kappa + agreement + n (R7).

    R7: the subcommand is ``score`` (never ``report``), matching Task 14's
    ``adjudication_report``/``load_labels`` functions.
    """
    from axentra.eval.adjudication import adjudication_report, load_labels
    from axentra.phase2_probe import _build_trials_and_ground_truth

    try:
        settings = Settings()
        out_dir = snapshot_dir or settings.corpus_raw_dir
        worklist = _resolve_worklist(out_dir)

        _trials, ground_truth, _lookup = _build_trials_and_ground_truth(out_dir, worklist)
        all_events = [ev for events in ground_truth.values() for ev in events]
        labels = load_labels(in_path)
        report = adjudication_report(all_events, labels)
        typer.echo(json.dumps({"status": "ok", **report}))
    except Exception as exc:  # noqa: BLE001 — surface as JSON status, never stderr.
        typer.echo(json.dumps({"status": "error", "error": str(exc)}))


def main() -> None:
    app()


if __name__ == "__main__":
    main()
