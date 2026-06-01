"""Tests for EvidenceLedger against a throwaway Postgres cluster.

All tests are ``@pytest.mark.integration`` and use the shared ``session``
fixture from the root ``conftest.py`` (throwaway DB against the container).
"""

from __future__ import annotations

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from axentra.db.models import EvidenceRow
from axentra.evidence.ledger import EvidenceLedger
from axentra.risk.rules.engine import content_hash_for
from axentra.types import (
    CitedPassage,
    ComparatorCohort,
    ComparatorTrial,
    EvidenceBundle,
    FlagCandidate,
    RiskCategory,
)


def _flag() -> FlagCandidate:
    cohort = ComparatorCohort(
        query_fingerprint="fp",
        members=[
            ComparatorTrial(
                nct_id="NCT00000001",
                version="2",
                similarity=0.9,
                amended=True,
                amendment_events=[],
            ),
            ComparatorTrial(
                nct_id="NCT00000002",
                version="1",
                similarity=0.8,
                amended=False,
                amendment_events=[],
            ),
        ],
        support=2,
    )
    return FlagCandidate(
        flag_id="flag-soa-1",
        category=RiskCategory.SOA_BURDEN,
        rule_or_model_id="soa.burden",
        comparators=cohort,
        effect_size=0.5,
        calibrated_probability=0.62,
        time_to_amendment_days=120.0,
        evidence=EvidenceBundle(
            comparator_nct_versions=[("NCT00000001", "2"), ("NCT00000002", "1")],
            cited_passages=[],
            cost_mapping={"biopsy": 1200.0, "ct": 800.0},
            content_hash="",
        ),
    )


def _cited() -> list[CitedPassage]:
    return [
        CitedPassage(
            source_system="ctgov",
            source_doc_id="NCT00000001",
            passage_locator="protocolSection.armsInterventionsModule",
            text="Biopsy required at each cycle.",
        )
    ]


@pytest.mark.integration
def test_bind_injects_passages_and_persists_evidence_row(session: Session) -> None:
    ledger = EvidenceLedger(session)
    bundle = ledger.bind(_flag(), _cited())

    assert bundle.cited_passages == _cited()
    assert bundle.content_hash  # non-empty
    rows = session.query(EvidenceRow).all()
    assert len(rows) == 1
    assert rows[0].flag_id == "flag-soa-1"
    assert rows[0].content_hash == bundle.content_hash
    assert rows[0].tenant_id == "public"
    assert rows[0].consent_flag is False


@pytest.mark.integration
def test_content_hash_is_stable_and_deterministic(session: Session) -> None:
    ledger = EvidenceLedger(session)
    b1 = ledger.bind(_flag(), _cited())
    b2 = ledger.bind(_flag(), _cited())
    assert b1.content_hash == b2.content_hash
    assert len(b1.content_hash) == 64  # sha256 hexdigest


@pytest.mark.integration
def test_bind_hash_matches_shared_helper(session: Session) -> None:
    """bind uses content_hash_for — ledger and non-ledger paths produce same hash."""
    flag = _flag()
    cited = _cited()
    ledger = EvidenceLedger(session)
    bundle = ledger.bind(flag, cited)

    expected_hash = content_hash_for(
        list(flag.evidence.comparator_nct_versions),
        cited,
        dict(flag.evidence.cost_mapping),
    )
    assert bundle.content_hash == expected_hash


@pytest.mark.integration
def test_sign_run_is_reproducible(session: Session) -> None:
    ledger = EvidenceLedger(session)
    m1 = ledger.sign_run("rp-1.0", "model-1.0", "snap-1")
    m2 = ledger.sign_run("rp-1.0", "model-1.0", "snap-1")
    m3 = ledger.sign_run("rp-1.0", "model-1.0", "snap-2")
    assert m1.signature == m2.signature
    assert m1.signature != m3.signature
    assert m1.rule_pack_version == "rp-1.0"
    assert m1.corpus_snapshot_id == "snap-1"


@pytest.mark.integration
def test_verify_links_true_then_false_on_broken_link(session: Session) -> None:
    ledger = EvidenceLedger(session)
    bundle = ledger.bind(_flag(), _cited())
    assert ledger.verify_links() is True

    # Deliberately break the stored link: corrupt the persisted hash.
    # Table name is evidence_row (singular) as per R15 / seam #5.
    session.execute(
        text("UPDATE evidence_row SET content_hash = :h WHERE flag_id = :f"),
        {"h": "deadbeef", "f": "flag-soa-1"},
    )
    session.commit()
    assert bundle.content_hash != "deadbeef"
    assert ledger.verify_links() is False
