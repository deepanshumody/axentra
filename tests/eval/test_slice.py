from __future__ import annotations

from datetime import date

import pytest

from axentra.cto.schema import (
    Arm,
    Biomarker,
    CanonicalTrialObject,
    EligibilityCriterion,
    Endpoint,
    Indication,
    ScheduleOfAssessments,
    Sponsor,
    StudyDesign,
    Visit,
)
from axentra.eval.backtest import temporal_backtest
from axentra.eval.slice import (
    SliceFn,
    slice_by_biomarker_family,
    slice_by_therapeutic_area,
)
from axentra.types import (
    Abstention,
    AmendmentEvent,
    ChangeCategory,
    ComparatorCohort,
    EvidenceBundle,
    FlagCandidate,
    Phase,
    ProvenanceRef,
    RiskCategory,
)


def _provenance() -> dict[str, ProvenanceRef]:
    from axentra.types import ApprovalStatus

    ref = ProvenanceRef(
        source_system="ctgov",
        source_doc_id="NCT-TEST",
        source_version="1",
        passage_locator="protocolSection",
        extractor="test",
        extractor_version="0.1",
        confidence=1.0,
        approval_status=ApprovalStatus.UNREVIEWED,
    )
    return {"root": ref}


def _make_cto(
    nct_id: str,
    therapeutic_area: str,
    design_date: date | None = date(2021, 1, 1),
) -> CanonicalTrialObject:
    return CanonicalTrialObject(
        nct_id=nct_id,
        phase=Phase.PHASE_2,
        indication=Indication(text="Disease", mesh_id="D000001"),
        biomarkers=[Biomarker(symbol="EGFR", hgnc_id="HGNC:3236")],
        design=StudyDesign(randomized=True, blinding="double", n_arms=2, planned_enrollment=120),
        arms=[
            Arm(name="A", arm_type="experimental"),
            Arm(name="B", arm_type="comparator"),
        ],
        endpoints=[Endpoint(name="ORR", kind="response", is_primary=True)],
        eligibility=[
            EligibilityCriterion(text="Age >= 18", is_inclusion=True, structured=None),
        ],
        soa=ScheduleOfAssessments(
            visits=[Visit(name="C1D1", day=1, window_days=1, procedures=["labs"])]
        ),
        sponsor=Sponsor(name="Acme", sponsor_class="industry"),
        geographies=["US"],
        therapeutic_area=therapeutic_area,
        design_date=design_date,
        provenance=_provenance(),
    )


def _make_flag(category: RiskCategory, prob: float = 0.9) -> FlagCandidate:
    return FlagCandidate(
        flag_id="test-flag",
        category=category,
        rule_or_model_id="test-rule",
        comparators=ComparatorCohort(query_fingerprint="fp", members=[]),
        effect_size=prob,
        calibrated_probability=prob,
        time_to_amendment_days=None,
        evidence=EvidenceBundle(
            comparator_nct_versions=[],
            cited_passages=[],
            cost_mapping={},
            content_hash="deadbeef",
        ),
    )


class _FakeEngine:
    """Flags ``flagged`` NCTs with ``flag_category``; abstains otherwise."""

    def __init__(self, flagged: frozenset[str], flag_category: RiskCategory) -> None:
        self._flagged = flagged
        self._category = flag_category

    def assess(
        self,
        cto: CanonicalTrialObject,
        as_of: date | None = None,
    ) -> list[FlagCandidate | Abstention]:
        out: list[FlagCandidate | Abstention] = []
        for cat in RiskCategory:
            if cat == self._category and cto.nct_id in self._flagged:
                out.append(_make_flag(cat))
            else:
                out.append(Abstention(category=cat, reason="test-abstain", support=0))
        return out


_CAT = RiskCategory.ELIGIBILITY_RESTRICTIVENESS
_TRAIN = date(2022, 1, 1)
_WINDOW = (date(2022, 1, 1), date(2023, 1, 1))


def _amendment_for(nct_id: str) -> AmendmentEvent:
    return AmendmentEvent(
        nct_id=nct_id,
        from_version="1",
        to_version="2",
        submitted_date=date(2022, 6, 1),
        changed_fields=["eligibility"],
        category=ChangeCategory.ELIGIBILITY,
        is_substantial=True,
    )


def test_slice_by_therapeutic_area_returns_area() -> None:
    cto = _make_cto("NCT-1", "oncology")
    assert slice_by_therapeutic_area(cto) == "oncology"


def test_slice_by_biomarker_family_maps_via_lookup() -> None:
    lookup = {"NCT-1": "EGFR_ALK_NSCLC", "NCT-2": "HER2"}
    fn: SliceFn = slice_by_biomarker_family(lookup)
    assert fn(_make_cto("NCT-1", "oncology")) == "EGFR_ALK_NSCLC"
    assert fn(_make_cto("NCT-2", "oncology")) == "HER2"


def test_slice_by_biomarker_family_unknown_nct_is_unknown() -> None:
    fn = slice_by_biomarker_family({"NCT-1": "HER2"})
    # An NCT not in the lookup (or None) buckets to the literal "UNKNOWN".
    assert fn(_make_cto("NCT-MISSING", "oncology")) == "UNKNOWN"


def test_temporal_backtest_slices_by_biomarker_family() -> None:
    """With slice_by_biomarker_family the BacktestResult.slice is the family,
    and families outside the therapeutic-area whitelist are NOT dropped."""
    trials = [
        _make_cto("NCT-EGFR-TP", "oncology"),
        _make_cto("NCT-HER2-FP", "oncology"),
    ]
    family_lookup = {"NCT-EGFR-TP": "EGFR_ALK_NSCLC", "NCT-HER2-FP": "HER2"}
    engine = _FakeEngine(
        flagged=frozenset({"NCT-EGFR-TP", "NCT-HER2-FP"}),
        flag_category=_CAT,
    )
    # Only the EGFR trial was actually amended in-window.
    ground_truth: dict[str, list[AmendmentEvent]] = {
        "NCT-EGFR-TP": [_amendment_for("NCT-EGFR-TP")],
    }

    results = temporal_backtest(
        engine,  # type: ignore[arg-type]
        trials,
        ground_truth,
        train_cutoff=_TRAIN,
        test_window=_WINDOW,
        slice_of=slice_by_biomarker_family(family_lookup),
    )

    slices = {r.slice for r in results}
    assert "EGFR_ALK_NSCLC" in slices
    assert "HER2" in slices
    # No therapeutic-area whitelist applied for a custom slicer.
    assert "oncology" not in slices

    egfr = [r for r in results if r.slice == "EGFR_ALK_NSCLC" and r.category == _CAT]
    her2 = [r for r in results if r.slice == "HER2" and r.category == _CAT]
    assert len(egfr) == 1 and len(her2) == 1
    # EGFR: one flagged + amended -> TP -> precision 1.0
    assert egfr[0].precision == pytest.approx(1.0)
    assert egfr[0].n == 1
    # HER2: one flagged + NOT amended -> FP -> precision 0.0
    assert her2[0].precision == pytest.approx(0.0)
    assert her2[0].n == 1


def test_temporal_backtest_default_slicer_preserves_area_behavior() -> None:
    """Omitting slice_of keeps the Phase-1 therapeutic-area slice axis."""
    trials = [_make_cto("NCT-ONC", "oncology")]
    engine = _FakeEngine(flagged=frozenset({"NCT-ONC"}), flag_category=_CAT)
    ground_truth = {"NCT-ONC": [_amendment_for("NCT-ONC")]}
    results = temporal_backtest(
        engine,  # type: ignore[arg-type]
        trials,
        ground_truth,
        train_cutoff=_TRAIN,
        test_window=_WINDOW,
    )
    assert {r.slice for r in results} == {"oncology"}
