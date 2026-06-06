"""Tests for ClaimSlot builder (Stage-2 Task 5) — TDD: tests written before implementation.

All tests are hermetic (pure Python, no LLM, no network).
"""

from __future__ import annotations

from datetime import date

import pytest

from axentra.types import (
    AmendmentEvent,
    ChangeCategory,
    CitedPassage,
    ComparatorCohort,
    ComparatorTrial,
    EvidenceBundle,
    FlagCandidate,
    RiskCategory,
)

# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------


def _make_amendment_event(nct_id: str) -> AmendmentEvent:
    return AmendmentEvent(
        nct_id=nct_id,
        from_version="1",
        to_version="2",
        submitted_date=date(2023, 6, 1),
        changed_fields=["eligibility"],
        category=ChangeCategory.ELIGIBILITY,
        is_substantial=True,
    )


def _make_comparator(nct_id: str, *, amended: bool) -> ComparatorTrial:
    events = [_make_amendment_event(nct_id)] if amended else []
    return ComparatorTrial(
        nct_id=nct_id,
        version="1",
        similarity=0.9,
        amended=amended,
        amendment_events=events,
    )


def _make_cohort(n_amended: int, n_total: int) -> ComparatorCohort:
    members = [_make_comparator(f"NCT{i:08d}", amended=(i < n_amended)) for i in range(n_total)]
    return ComparatorCohort(query_fingerprint="fp_test", members=members)


def _make_cited_passage(locator: str, text: str = "supporting text") -> CitedPassage:
    return CitedPassage(
        source_system="pubmed",
        source_doc_id="doc_001",
        passage_locator=locator,
        text=text,
    )


def _make_evidence(
    cohort: ComparatorCohort,
    *,
    cited_passages: list[CitedPassage] | None = None,
    cost_mapping: dict[str, float] | None = None,
    content_hash: str = "deadbeef" * 8,
) -> EvidenceBundle:
    return EvidenceBundle(
        comparator_nct_versions=[(m.nct_id, m.version) for m in cohort.members],
        cited_passages=cited_passages if cited_passages is not None else [],
        cost_mapping=cost_mapping if cost_mapping is not None else {},
        content_hash=content_hash,
    )


def _make_flag(
    *,
    cohort: ComparatorCohort,
    effect_size: float = 0.62,
    calibrated_probability: float | None = 0.78,
    time_to_amendment_days: float | None = 180.0,
    cited_passages: list[CitedPassage] | None = None,
    cost_mapping: dict[str, float] | None = None,
) -> FlagCandidate:
    evidence = _make_evidence(
        cohort,
        cited_passages=cited_passages,
        cost_mapping=cost_mapping,
    )
    return FlagCandidate(
        flag_id="eligibility_restrictiveness_001",
        category=RiskCategory.ELIGIBILITY_RESTRICTIVENESS,
        rule_or_model_id="elg_restrict_v1",
        comparators=cohort,
        effect_size=effect_size,
        calibrated_probability=calibrated_probability,
        time_to_amendment_days=time_to_amendment_days,
        evidence=evidence,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestBuildClaimSlots:
    """build_claim_slots produces pre-formatted, passage-locator-tagged slots."""

    def test_full_flag_has_expected_slot_ids(self) -> None:
        """All non-None slots are present for a fully-populated FlagCandidate."""
        from axentra.explain.claims import build_claim_slots

        cohort = _make_cohort(n_amended=15, n_total=24)
        passages = [
            _make_cited_passage("p::0", "amendment rate evidence"),
            _make_cited_passage("p::1", "cost evidence"),
        ]
        flag = _make_flag(
            cohort=cohort,
            effect_size=0.84,
            calibrated_probability=0.72,
            time_to_amendment_days=180.0,
            cited_passages=passages,
            cost_mapping={"biopsy": 12500.0, "mri": 8000.0},
        )

        slots = build_claim_slots(flag)
        slot_ids = {s.slot_id for s in slots}

        assert "amendment_rate" in slot_ids
        assert "support_n" in slot_ids
        assert "effect_size" in slot_ids
        assert "calibrated_probability" in slot_ids
        assert "time_to_amendment" in slot_ids

    def test_amendment_rate_value_matches_engine_formula(self) -> None:
        """amendment_rate slot value == formatted _cohort_amendment_rate(cohort)."""
        from axentra.explain.claims import build_claim_slots
        from axentra.risk.rules.engine import _cohort_amendment_rate

        # 15 of 24 amended  ->  62.5%
        cohort = _make_cohort(n_amended=15, n_total=24)
        flag = _make_flag(cohort=cohort, cited_passages=[_make_cited_passage("p::0")])

        slots = build_claim_slots(flag)
        rate_slot = next(s for s in slots if s.slot_id == "amendment_rate")

        expected_rate = _cohort_amendment_rate(cohort)
        expected_pct = round(expected_rate * 100)
        assert rate_slot.value == f"{expected_pct}%", (
            f"Expected '{expected_pct}%', got '{rate_slot.value}'"
        )

    def test_support_n_value_format(self) -> None:
        """support_n slot encodes member count as '<n> comparable trials'."""
        from axentra.explain.claims import build_claim_slots

        cohort = _make_cohort(n_amended=6, n_total=24)
        flag = _make_flag(cohort=cohort, cited_passages=[_make_cited_passage("p::0")])

        slots = build_claim_slots(flag)
        support_slot = next(s for s in slots if s.slot_id == "support_n")

        assert support_slot.value == "24 comparable trials"

    def test_effect_size_value_format(self) -> None:
        """effect_size slot is formatted as a 2-decimal float string."""
        from axentra.explain.claims import build_claim_slots

        cohort = _make_cohort(n_amended=3, n_total=10)
        flag = _make_flag(
            cohort=cohort,
            effect_size=0.84,
            cited_passages=[_make_cited_passage("p::0")],
        )

        slots = build_claim_slots(flag)
        es_slot = next(s for s in slots if s.slot_id == "effect_size")

        assert es_slot.value == "0.84"

    def test_calibrated_probability_value_format(self) -> None:
        """calibrated_probability slot is formatted as a percent."""
        from axentra.explain.claims import build_claim_slots

        cohort = _make_cohort(n_amended=3, n_total=10)
        flag = _make_flag(
            cohort=cohort,
            calibrated_probability=0.72,
            cited_passages=[_make_cited_passage("p::0")],
        )

        slots = build_claim_slots(flag)
        cp_slot = next(s for s in slots if s.slot_id == "calibrated_probability")

        assert cp_slot.value == "72%"

    def test_time_to_amendment_value_format(self) -> None:
        """time_to_amendment slot is formatted as '<n> days'."""
        from axentra.explain.claims import build_claim_slots

        cohort = _make_cohort(n_amended=3, n_total=10)
        flag = _make_flag(
            cohort=cohort,
            time_to_amendment_days=180.0,
            cited_passages=[_make_cited_passage("p::0")],
        )

        slots = build_claim_slots(flag)
        ttoa_slot = next(s for s in slots if s.slot_id == "time_to_amendment")

        assert ttoa_slot.value == "180 days"

    def test_calibrated_probability_none_omits_slot(self) -> None:
        """When calibrated_probability is None, no calibrated_probability slot is emitted.

        Zero-fabrication: we must never assert an abstained probability.
        """
        from axentra.explain.claims import build_claim_slots

        cohort = _make_cohort(n_amended=3, n_total=10)
        flag = _make_flag(
            cohort=cohort,
            calibrated_probability=None,
            cited_passages=[_make_cited_passage("p::0")],
        )

        slots = build_claim_slots(flag)
        slot_ids = {s.slot_id for s in slots}

        assert "calibrated_probability" not in slot_ids

    def test_time_to_amendment_none_omits_slot(self) -> None:
        """When time_to_amendment_days is None, no time_to_amendment slot is emitted."""
        from axentra.explain.claims import build_claim_slots

        cohort = _make_cohort(n_amended=3, n_total=10)
        flag = _make_flag(
            cohort=cohort,
            time_to_amendment_days=None,
            cited_passages=[_make_cited_passage("p::0")],
        )

        slots = build_claim_slots(flag)
        slot_ids = {s.slot_id for s in slots}

        assert "time_to_amendment" not in slot_ids

    def test_every_slot_has_a_passage_locator(self) -> None:
        """Every returned ClaimSlot must carry a non-empty passage_locator."""
        from axentra.explain.claims import build_claim_slots

        cohort = _make_cohort(n_amended=10, n_total=20)
        flag = _make_flag(
            cohort=cohort,
            cited_passages=[_make_cited_passage("p::0"), _make_cited_passage("p::1")],
        )

        slots = build_claim_slots(flag)

        for slot in slots:
            assert slot.passage_locator, f"Slot '{slot.slot_id}' has an empty passage_locator"

    def test_cost_slots_produced_when_cost_mapping_populated(self) -> None:
        """A populated cost_mapping yields cost_* slots formatted as currency."""
        from axentra.explain.claims import build_claim_slots

        cohort = _make_cohort(n_amended=3, n_total=10)
        flag = _make_flag(
            cohort=cohort,
            cited_passages=[_make_cited_passage("p::0")],
            cost_mapping={"biopsy": 12500.0, "mri": 8000.0},
        )

        slots = build_claim_slots(flag)
        slot_ids = {s.slot_id for s in slots}

        # At least one cost slot must exist
        cost_slot_ids = {sid for sid in slot_ids if sid.startswith("cost_")}
        assert cost_slot_ids, "Expected at least one cost_* slot"

        # Each cost slot value must look like currency (starts with "$" or "~$")
        cost_slots = [s for s in slots if s.slot_id.startswith("cost_")]
        for cs in cost_slots:
            assert "$" in cs.value, f"Cost slot '{cs.slot_id}' value '{cs.value}' missing '$'"

    def test_no_cost_slots_when_cost_mapping_empty(self) -> None:
        """When cost_mapping is empty, no cost_* slots are emitted."""
        from axentra.explain.claims import build_claim_slots

        cohort = _make_cohort(n_amended=3, n_total=10)
        flag = _make_flag(
            cohort=cohort,
            cited_passages=[_make_cited_passage("p::0")],
            cost_mapping={},
        )

        slots = build_claim_slots(flag)
        cost_slot_ids = [s.slot_id for s in slots if s.slot_id.startswith("cost_")]
        assert cost_slot_ids == []

    def test_slots_use_first_cited_passage_as_fallback_locator(self) -> None:
        """When multiple passages exist, non-specific slots fall back to first passage's locator."""
        from axentra.explain.claims import build_claim_slots

        cohort = _make_cohort(n_amended=3, n_total=10)
        passages = [
            _make_cited_passage("p::0", "first"),
            _make_cited_passage("p::1", "second"),
        ]
        flag = _make_flag(cohort=cohort, cited_passages=passages)

        slots = build_claim_slots(flag)

        # All passage_locators come from the evidence's cited_passages
        valid_locators = {p.passage_locator for p in passages}
        # sentinel based on content_hash is also acceptable
        valid_locators.add(flag.evidence.content_hash)
        for slot in slots:
            assert slot.passage_locator in valid_locators, (
                f"Slot '{slot.slot_id}' locator '{slot.passage_locator}' not in valid locators"
            )

    def test_sentinel_locator_when_no_cited_passages(self) -> None:
        """When cited_passages is empty, slots use content_hash as sentinel locator."""
        from axentra.explain.claims import build_claim_slots

        cohort = _make_cohort(n_amended=3, n_total=10)
        flag = _make_flag(cohort=cohort, cited_passages=[])

        slots = build_claim_slots(flag)

        for slot in slots:
            assert slot.passage_locator == flag.evidence.content_hash, (
                f"Slot '{slot.slot_id}' should use content_hash sentinel, "
                f"got '{slot.passage_locator}'"
            )

    def test_claim_slot_is_frozen(self) -> None:
        """ClaimSlot must be immutable (frozen dataclass)."""
        from axentra.explain.claims import ClaimSlot

        slot = ClaimSlot(slot_id="test", value="42%", passage_locator="p::0")
        with pytest.raises((AttributeError, TypeError)):
            slot.value = "changed"  # type: ignore[misc]

    def test_amendment_rate_slot_value_is_integer_percent_not_float(self) -> None:
        """amendment_rate must round to nearest integer %, not show decimals.

        This prevents the LLM from ever seeing raw floats that could leak
        into explanations.
        """
        from axentra.explain.claims import build_claim_slots

        # 7 of 20 = 35.0% — already an integer, but checks the format
        cohort = _make_cohort(n_amended=7, n_total=20)
        flag = _make_flag(cohort=cohort, cited_passages=[_make_cited_passage("p::0")])

        slots = build_claim_slots(flag)
        rate_slot = next(s for s in slots if s.slot_id == "amendment_rate")

        # Must end with "%" and have no decimal point
        assert rate_slot.value.endswith("%")
        assert "." not in rate_slot.value

    def test_all_slot_ids_are_unique(self) -> None:
        """build_claim_slots must not return duplicate slot_ids."""
        from axentra.explain.claims import build_claim_slots

        cohort = _make_cohort(n_amended=5, n_total=10)
        flag = _make_flag(
            cohort=cohort,
            calibrated_probability=0.5,
            time_to_amendment_days=90.0,
            cited_passages=[_make_cited_passage("p::0")],
            cost_mapping={"ecg": 500.0},
        )

        slots = build_claim_slots(flag)
        slot_ids = [s.slot_id for s in slots]
        assert len(slot_ids) == len(set(slot_ids)), "Duplicate slot_ids found"
