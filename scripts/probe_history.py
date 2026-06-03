"""Stage-0 LIVE probe of the CT.gov internal History-of-Changes endpoint.

Two halves:

* ``parse_probe`` — a PURE summarizer (unit-tested, no network) that reports
  whether a payload carries the ``studyVersions`` array we expect and whether it
  is shape-compatible with :meth:`HistoryClient._reconstruct`.
* ``probe_nct`` / ``main`` — the LIVE async GET against
  ``/api/int/studies/{nct}/history`` for a handful of known oncology NCTs. Run
  by a human per the runbook; it prints status, rate-limit headers, and a
  ``parse_probe`` summary so we can confirm the endpoint shape before building
  the scraper.
"""

from __future__ import annotations

import asyncio
import json

import httpx

from axentra.ingest.history import HistoryClient

# Known, long-running oncology trials with multiple amendments. These are public
# NCT ids used ONLY to inspect the endpoint shape during the Stage-0 probe.
PROBE_NCTS: tuple[str, ...] = (
    "NCT02775435",
    "NCT02578680",
    "NCT02763566",
    "NCT03088540",
    "NCT02628067",
)

_RATE_LIMIT_HEADERS: tuple[str, ...] = (
    "retry-after",
    "x-ratelimit-limit",
    "x-ratelimit-remaining",
    "x-ratelimit-reset",
)


def parse_probe(payload: dict[str, object]) -> dict[str, object]:
    """Summarize an internal-history payload without touching the network.

    Reports the presence/size of ``studyVersions``, the first version's label,
    submitted date, and protocolSection keys, and whether the payload is
    shape-compatible with :meth:`HistoryClient._reconstruct` (the exact parser
    the real scraper reuses).
    """
    raw_versions = payload.get("studyVersions")
    has_versions = isinstance(raw_versions, list)
    versions: list[object] = raw_versions if isinstance(raw_versions, list) else []

    first_label: str | None = None
    first_date: str | None = None
    section_keys: list[str] = []
    if versions and isinstance(versions[0], dict):
        first = versions[0]
        label = first.get("version")
        first_label = str(label) if label is not None else None
        submitted = first.get("submittedDate")
        first_date = str(submitted) if submitted is not None else None
        study = first.get("study")
        if isinstance(study, dict):
            section = study.get("protocolSection")
            if isinstance(section, dict):
                section_keys = sorted(str(k) for k in section)

    # Drive the SAME reconstruction logic the scraper will use. A transport-less
    # client is fine because _reconstruct never touches the network (R2 arity).
    client = HistoryClient(transport=None)  # type: ignore[arg-type]
    nct_for_probe = "PROBE"
    reconstructed = client._reconstruct(nct_for_probe, payload)
    n_reconstructed = len(reconstructed)

    return {
        "has_study_versions": has_versions,
        "n_versions": len(versions),
        "first_version_label": first_label,
        "first_submitted_date": first_date,
        "first_version_section_keys": section_keys,
        "reconstruct_compatible": has_versions and n_reconstructed > 0,
        "n_reconstructed": n_reconstructed,
    }


async def probe_nct(client: httpx.AsyncClient, nct: str) -> dict[str, object]:
    """LIVE: GET the internal history for one NCT and summarize it."""
    resp = await client.get(f"/api/int/studies/{nct}/history")
    headers = {name: resp.headers[name] for name in _RATE_LIMIT_HEADERS if name in resp.headers}
    out: dict[str, object] = {
        "nct": nct,
        "status": resp.status_code,
        "rate_limit_headers": headers,
    }
    if resp.status_code == 200:
        out["summary"] = parse_probe(resp.json())
    else:
        out["body_head"] = resp.text[:200]
    return out


async def main() -> None:
    """LIVE entrypoint: probe each NCT and print a JSON report to stdout."""
    results: list[dict[str, object]] = []
    async with httpx.AsyncClient(
        base_url="https://clinicaltrials.gov",
        timeout=30.0,
        headers={"User-Agent": "axentra-stage0-probe/0.1 (research; contact in repo)"},
    ) as client:
        for nct in PROBE_NCTS:
            results.append(await probe_nct(client, nct))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
