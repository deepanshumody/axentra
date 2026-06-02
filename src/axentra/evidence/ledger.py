"""EvidenceLedger: bind cited passages to flags, content-hash them, sign runs.

Every bound flag gets a stable sha256 content hash computed over its comparator
(nct, version) pairs, its cited-passage locators, and its cost mapping — via the
shared ``content_hash_for`` helper (Task 15's canonical formula). The hash and
payload are persisted to the ``evidence_row`` table (with tenant_id/consent_flag).
``verify_links`` re-derives each row's hash from its payload and returns False if
any stored hash disagrees (a deliberately broken provenance link is a never-event).
"""

from __future__ import annotations

import hashlib
import json

from sqlalchemy.orm import Session

from axentra.db.models import EvidenceRow
from axentra.risk.rules.engine import content_hash_for
from axentra.types import (
    CitedPassage,
    EvidenceBundle,
    FlagCandidate,
    RunManifest,
)


def _bundle_payload(
    comparator_nct_versions: list[tuple[str, str]],
    cited_passages: list[CitedPassage],
    cost_mapping: dict[str, float],
) -> dict[str, object]:
    """Build a deterministic, JSON-serialisable payload for an evidence bundle.

    Stores the full cited-passage records (not just locators) so the payload
    can be used to reconstruct a ``CitedPassage`` list for ``verify_links``
    recomputation via ``content_hash_for``.
    """
    return {
        "comparator_nct_versions": [[nct, ver] for nct, ver in sorted(comparator_nct_versions)],
        "cited_passages": sorted(
            [
                {
                    "source_system": p.source_system,
                    "source_doc_id": p.source_doc_id,
                    "passage_locator": p.passage_locator,
                    "text": p.text,
                }
                for p in cited_passages
            ],
            key=lambda d: (
                str(d["source_system"]),
                str(d["source_doc_id"]),
                str(d["passage_locator"]),
                str(d["text"]),
            ),
        ),
        "cost_mapping": {k: cost_mapping[k] for k in sorted(cost_mapping)},
    }


class EvidenceLedger:
    """Persist evidence bundles and verify provenance links for flagged trials."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def bind(self, flag: FlagCandidate, cited: list[CitedPassage]) -> EvidenceBundle:
        """Inject cited passages, compute content hash, persist an EvidenceRow.

        Uses the shared ``content_hash_for`` formula so the ledger and the
        RiskEngine non-ledger path produce identical hashes for the same inputs.
        """
        comparator_nct_versions = list(flag.evidence.comparator_nct_versions)
        cost_mapping = dict(flag.evidence.cost_mapping)

        content_hash = content_hash_for(comparator_nct_versions, cited, cost_mapping)

        payload = _bundle_payload(comparator_nct_versions, cited, cost_mapping)

        bundle = EvidenceBundle(
            comparator_nct_versions=comparator_nct_versions,
            cited_passages=list(cited),
            cost_mapping=cost_mapping,
            content_hash=content_hash,
        )

        row = EvidenceRow(
            flag_id=flag.flag_id,
            content_hash=content_hash,
            payload=payload,
        )
        self.session.add(row)
        self.session.commit()
        return bundle

    def sign_run(
        self,
        rule_pack_version: str,
        model_version: str,
        corpus_snapshot_id: str,
    ) -> RunManifest:
        """Deterministic run signature (sha256) over the three version identifiers.

        Same inputs always produce the same signature — a deterministic,
        reproducible provenance stamp for a full assessment run.
        """
        material = json.dumps(
            {
                "rule_pack_version": rule_pack_version,
                "model_version": model_version,
                "corpus_snapshot_id": corpus_snapshot_id,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        signature = hashlib.sha256(material).hexdigest()
        return RunManifest(
            rule_pack_version=rule_pack_version,
            model_version=model_version,
            corpus_snapshot_id=corpus_snapshot_id,
            signature=signature,
        )

    def verify_links(self) -> bool:
        """Re-derive each persisted row's hash; return False if any disagrees.

        Recomputes via ``content_hash_for`` using the comparator pairs, cited
        passage locators, and cost mapping stored in each row's payload.
        A mismatch indicates a tampered or corrupted provenance link — a
        never-event in normal operation.
        """
        rows = self.session.query(EvidenceRow).all()
        for row in rows:
            payload = row.payload
            if not isinstance(payload, dict):
                return False

            raw_pairs = payload.get("comparator_nct_versions", [])
            if not isinstance(raw_pairs, list):
                return False
            comparator_nct_versions: list[tuple[str, str]] = [
                (str(p[0]), str(p[1])) for p in raw_pairs
            ]

            raw_cited = payload.get("cited_passages", [])
            if not isinstance(raw_cited, list):
                return False
            cited_passages: list[CitedPassage] = [
                CitedPassage(
                    source_system=str(c["source_system"]),
                    source_doc_id=str(c["source_doc_id"]),
                    passage_locator=str(c["passage_locator"]),
                    text=str(c["text"]),
                )
                for c in raw_cited
            ]

            raw_cost = payload.get("cost_mapping", {})
            if not isinstance(raw_cost, dict):
                return False
            cost_mapping: dict[str, float] = {k: float(v) for k, v in raw_cost.items()}

            recomputed = content_hash_for(comparator_nct_versions, cited_passages, cost_mapping)
            if recomputed != row.content_hash:
                return False
        return True
