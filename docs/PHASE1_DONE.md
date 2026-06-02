# Phase 1 — Definition of Done

Phase 1 ("prove-or-kill foundation") delivers an end-to-end, runnable
amendment-risk copilot over a small but real corpus, wired together by the
`axentra` CLI (`build-corpus` / `assess` / `backtest`). Every deliverable below
is implemented, tested, and exercised by the end-to-end gate
(`tests/test_e2e_phase1.py`) and the CLI.

## Deliverable checklist

- [x] **Corpus + diff-derived labels.**
      `axentra.corpus.build.build_corpus` ingests the four corpus fixtures
      (`data/fixtures/corpus_{oncology,immunology}_{v1,v2}.json`) through the
      single-owner fakes (`axentra.ingest.fakes`), maps each version to a
      `CanonicalTrialObject`, diffs consecutive versions into `AmendmentEvent`s,
      classifies them, and idempotently upserts Studies / StudyVersions /
      StudyAmendments / clinical rows (each with provenance). The CLI
      `build-corpus` additionally exercises the full fit/save pipeline for
      `StatModel` and persists the result to `artifacts/statmodel.pkl`.
      **Note:** the bundled Phase-1 fixture corpus contains only amended pairs
      (no un-amended negatives), so a correctly-labelled training set is
      all-positive → `GradientBoostingClassifier` legitimately cannot fit (needs
      ≥ 2 classes) and `StatModel` falls back to its prior.  This is the
      **honest Phase-1 behaviour**: the real deterministic signal comes from
      rule + SoA flags; the statistical layer needs a Phase-2 corpus with
      un-amended negatives to learn a calibrated probability.  The
      save/load/calibrate pipeline is fully exercised; `calibrated_probability`
      reflects the prior (0.5) pending a labeled Phase-2 corpus.

- [x] **Rule pack + SoA burden producing CITED flags.**
      `RuleEngine(oncology_rules() + immunology_rules())` plus
      `SoaBurdenScorer` emit `FlagCandidate`s. `RiskEngine.assess` binds
      NON-EMPTY `cited_passages` to every shipped flag (resolved from the flag's
      own comparator cohort — "no black-box summaries"), and `SoaBurdenScorer`
      emits a per-procedure `cost_mapping` into its flag's evidence. The e2e and
      CLI assert every `FlagCandidate.evidence.cited_passages` is non-empty.

- [x] **Comparator engine.**
      `ComparatorRetriever` over an `InMemoryVectorStore` (16-dim `FakeEmbedder`
      + `FakeReranker`): structured payload filter (`therapeutic_area`) → ANN →
      rerank → `min_support` gate. The CLI populates each payload with `text`
      (indication + endpoint names + therapeutic area), `therapeutic_area`, and
      `amended`, so the filter/rerank and the cohort `amended` signal work
      end-to-end.

- [x] **Abstention gate (calibration + conformal).**
      `CalibratedAbstentionGate` (isotonic calibration + split-conformal lower
      bound) decides when to abstain on the stats flag; `InsufficientSupport`
      from the retriever becomes a per-category `Abstention`. Flags and
      abstentions are serialized side by side by the CLI.

- [x] **Provenance / evidence ledger.**
      `EvidenceLedger.bind(flag, cited)` content-hashes each bundle via the
      single shared `content_hash_for` formula and persists an `EvidenceRow`
      (`verify_links` re-derives and checks each hash). The non-ledger
      `RiskEngine` path uses the SAME formula, so cited-flag evidence is
      consistent across paths.

- [x] **Temporal-backtest eval reporting per-category precision / FPR / ECE.**
      `eval.backtest.temporal_backtest` runs forward-chaining (no leakage:
      engine queried `as_of=train_cutoff`) and emits one `BacktestResult` per
      `(RiskCategory, slice)` with precision, FPR, ECE, coverage, and `n`.
      `eval.kill_threshold.apply_kill_threshold` partitions each
      `(category, slice)` key into passing vs disabled against the kill
      thresholds **precision ≥ 0.80, FPR ≤ 0.20, coverage ≥ 0.60, ECE ≤ 0.05**.

- [x] **Oncology + immunology slices.**
      The backtest reports BOTH the `oncology` and `immunology` slices; the
      kill-threshold decision is slice-wise (a category may pass for one slice
      and be disabled for the other). The e2e test asserts both slices are
      produced.

- [x] **Runnable CLI (`axentra`).**
      Three Typer commands — `build-corpus`, `assess <json_file>`, `backtest` —
      each print JSON to STDOUT and exit 0. Errors are surfaced as
      `{"status": "error", ...}` on STDOUT (never stderr).

## Gate status (verification)

- `uv run pytest -m "integration or not integration" -q` → all pass (incl. the
  e2e + CLI integration tests).
- `uv run pytest -q` (default: non-integration) → green.
- `uv run mypy` (strict, `src`) → clean.
- `uv run ruff check src tests` and `uv run ruff format --check src tests` → clean.
- `data/fixtures/draft_synopsis.json` parses as JSON (nested CT.gov v2
  camelCase, `design.nArms = 2`, ≥ 3 eligibility criteria).
- Manual CLI run confirmed: `axentra build-corpus` → `{"status": "ok", ...}`;
  `axentra assess data/fixtures/draft_synopsis.json` → cited oncology flags;
  `axentra backtest` → per-`(category, slice)` report for both slices.
