# Phase 2 — Stage 0 Go/No-Go Memo

> Status: **SCAFFOLD — fill the bracketed fields by running the two live probes (Task 1 & Task 2 runbooks).** The code halves (`scripts/probe_history.py`, `scripts/probe_bedrock.py`) are built and tested; this memo records the *live* findings that gate Stage 1.

## 1. Internal History-of-Changes endpoint

> **Agent-sandbox probe run (2026-06-03):** Ran `scripts/probe_history.py` from the Claude Code environment → **HTTP 403** on all 5 NCTs (generic CDN "403 Forbidden" page, no rate-limit headers). A follow-up diagnostic showed the **documented public `/api/v2/studies/{nct}` ALSO 403s** the same way, with or without browser-like headers. Conclusion: clinicaltrials.gov's WAF is **blocking this sandbox's datacenter/cloud egress IP at the edge** (a domain-wide block, not a per-endpoint or UA filter). This is an environment/IP issue — NOT a code or endpoint-shape problem. **Re-run this probe (and the scrape) from a normal residential/office network**, where the public API and the History-of-Changes tab are reachable in a browser. If the internal `/api/int/.../history` endpoint still 403s from a clean IP, it is auth/cookie-gated and `InternalHistoryClient` will need adjusting (or switch to a documented bulk source).

Run: `uv run python scripts/probe_history.py`
- Endpoint shape: [ single call to /api/int/studies/{nct}/history returning `studyVersions` array? OR two-step? ] → [ ___ ]
- Shape-compatible with `HistoryClient._reconstruct` (two-arg)? → [ yes / no ]
- Rate-limit headers observed (Retry-After / X-RateLimit-*): [ ___ ]
- Acceptable-use posture: **snapshot-only** (scrape once, freeze to `data/corpus/raw/`, demo from snapshot, never live). Respect ≤45 req/min, polite UA + contact.
- **Decision:** [ GO — InternalHistoryClient reuse confirmed / NO-GO — adapt scraper to ___ ]

## 2. Bedrock strict tool-use structured output
Run: `uv run python scripts/probe_bedrock.py` (with AWS creds + Bedrock model access)
- `stopReason == "tool_use"` and valid strict JSON returned first-call? → [ yes / no ]
- Models confirmed accessible: Sonnet 4.6 (extract+explain), Haiku 4.5 (judge): [ ___ ]
- Grammar-compile latency (first vs warm call): [ ___ ]
- **Decision:** [ GO — structured output green / NO-GO — ___ ]

## 3. Overall Stage-0 verdict
- [ ] History endpoint confirmed → `scrape_runner` may proceed
- [ ] Bedrock structured output confirmed → the Stage-2 extractor may proceed
- **GO / NO-GO to Stage 1 build:** [ ___ ]
