from __future__ import annotations

from datetime import date

from axentra.cto.feature_view import TrialFeatureView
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
from axentra.risk.rules.engine import Rule
from axentra.risk.rules.packs.immunology import immunology_rules
from axentra.risk.rules.packs.oncology import oncology_rules
from axentra.types import Phase, RiskCategory


def _cto(
    *,
    n_inclusion: int,
    n_exclusion: int,
    min_window: int,
    biomarkers: list[Biomarker],
    endpoints: list[Endpoint],
    therapeutic_area: str = "oncology",
) -> CanonicalTrialObject:
    eligibility: list[EligibilityCriterion] = []
    for i in range(n_inclusion):
        eligibility.append(
            EligibilityCriterion(text=f"inc {i}", is_inclusion=True, structured=None)
        )
    for i in range(n_exclusion):
        eligibility.append(
            EligibilityCriterion(text=f"exc {i}", is_inclusion=False, structured=None)
        )
    visits = [
        Visit(name="v1", day=0, window_days=min_window, procedures=["ecg"]),
        Visit(name="v2", day=14, window_days=min_window + 5, procedures=["labs"]),
    ]
    return CanonicalTrialObject(
        nct_id="NCT00000002",
        phase=Phase.PHASE_2,
        indication=Indication(text="indication", mesh_id=None),
        biomarkers=biomarkers,
        design=StudyDesign(randomized=True, blinding="open", n_arms=2, planned_enrollment=80),
        arms=[Arm(name="a", arm_type="experimental")],
        endpoints=endpoints,
        eligibility=eligibility,
        soa=ScheduleOfAssessments(visits=visits),
        sponsor=Sponsor(name="S", sponsor_class="INDUSTRY"),
        geographies=["US"],
        therapeutic_area=therapeutic_area,
        design_date=date(2023, 1, 1),
        provenance={},
    )


def _find(rules: list[Rule], rule_id: str) -> Rule:
    for r in rules:
        if r.id == rule_id:
            return r
    raise AssertionError(f"rule {rule_id} not found")


def test_oncology_pack_has_at_least_three_rules() -> None:
    rules = oncology_rules()
    assert len(rules) >= 3
    ids = {r.id for r in rules}
    assert "onc_over_restrictive_eligibility" in ids
    assert "onc_aggressive_visit_window" in ids
    assert "onc_endpoint_biomarker_mismatch" in ids


def test_over_restrictive_eligibility_fires_when_many_exclusions() -> None:
    rule = _find(oncology_rules(), "onc_over_restrictive_eligibility")
    high = _cto(
        n_inclusion=2,
        n_exclusion=12,
        min_window=30,
        biomarkers=[],
        endpoints=[Endpoint(name="OS", kind="survival", is_primary=True)],
    )
    low = _cto(
        n_inclusion=2,
        n_exclusion=2,
        min_window=30,
        biomarkers=[],
        endpoints=[Endpoint(name="OS", kind="survival", is_primary=True)],
    )
    assert rule.category is RiskCategory.ELIGIBILITY_RESTRICTIVENESS
    assert rule.predicate(TrialFeatureView(high)) is True
    assert rule.predicate(TrialFeatureView(low)) is False


def test_aggressive_visit_window_fires_at_or_below_14_days() -> None:
    rule = _find(oncology_rules(), "onc_aggressive_visit_window")
    tight = _cto(
        n_inclusion=2,
        n_exclusion=2,
        min_window=14,
        biomarkers=[],
        endpoints=[Endpoint(name="OS", kind="survival", is_primary=True)],
    )
    loose = _cto(
        n_inclusion=2,
        n_exclusion=2,
        min_window=21,
        biomarkers=[],
        endpoints=[Endpoint(name="OS", kind="survival", is_primary=True)],
    )
    assert rule.category is RiskCategory.VISIT_WINDOW_AGGRESSIVENESS
    assert rule.predicate(TrialFeatureView(tight)) is True
    assert rule.predicate(TrialFeatureView(loose)) is False


def test_endpoint_biomarker_mismatch_fires_when_biomarker_endpoint_present_no_biomarker() -> None:
    rule = _find(oncology_rules(), "onc_endpoint_biomarker_mismatch")
    mismatch = _cto(
        n_inclusion=2,
        n_exclusion=2,
        min_window=30,
        biomarkers=[],
        endpoints=[Endpoint(name="PD-L1 expression", kind="biomarker", is_primary=True)],
    )
    consistent = _cto(
        n_inclusion=2,
        n_exclusion=2,
        min_window=30,
        biomarkers=[Biomarker(symbol="CD274", hgnc_id="HGNC:17635")],
        endpoints=[Endpoint(name="PD-L1 expression", kind="biomarker", is_primary=True)],
    )
    assert rule.category is RiskCategory.ENDPOINT_BIOMARKER_MISMATCH
    assert rule.predicate(TrialFeatureView(mismatch)) is True
    assert rule.predicate(TrialFeatureView(consistent)) is False


def test_immunology_pack_has_at_least_two_rules() -> None:
    rules = immunology_rules()
    assert len(rules) >= 2
    ids = {r.id for r in rules}
    assert "imm_over_restrictive_eligibility" in ids
    assert "imm_aggressive_visit_window" in ids


def test_immunology_over_restrictive_eligibility_predicate() -> None:
    rule = _find(immunology_rules(), "imm_over_restrictive_eligibility")
    high = _cto(
        n_inclusion=2,
        n_exclusion=10,
        min_window=30,
        biomarkers=[],
        endpoints=[Endpoint(name="ACR20", kind="response", is_primary=True)],
        therapeutic_area="immunology",
    )
    assert rule.category is RiskCategory.ELIGIBILITY_RESTRICTIVENESS
    assert rule.predicate(TrialFeatureView(high)) is True


def test_immunology_over_restrictive_eligibility_does_not_fire_when_few_exclusions() -> None:
    # Threshold is >=8; use 3 exclusions — well below the threshold.
    rule = _find(immunology_rules(), "imm_over_restrictive_eligibility")
    low = _cto(
        n_inclusion=2,
        n_exclusion=3,
        min_window=30,
        biomarkers=[],
        endpoints=[Endpoint(name="ACR20", kind="response", is_primary=True)],
        therapeutic_area="immunology",
    )
    assert rule.predicate(TrialFeatureView(low)) is False


def test_immunology_aggressive_visit_window_predicate() -> None:
    rule = _find(immunology_rules(), "imm_aggressive_visit_window")
    tight = _cto(
        n_inclusion=2,
        n_exclusion=2,
        min_window=10,
        biomarkers=[],
        endpoints=[Endpoint(name="ACR20", kind="response", is_primary=True)],
        therapeutic_area="immunology",
    )
    assert rule.category is RiskCategory.VISIT_WINDOW_AGGRESSIVENESS
    assert rule.predicate(TrialFeatureView(tight)) is True


def test_immunology_aggressive_visit_window_does_not_fire_when_window_is_wide() -> None:
    # Threshold is <=14; use 21 days — comfortably above the threshold.
    rule = _find(immunology_rules(), "imm_aggressive_visit_window")
    loose = _cto(
        n_inclusion=2,
        n_exclusion=2,
        min_window=21,
        biomarkers=[],
        endpoints=[Endpoint(name="ACR20", kind="response", is_primary=True)],
        therapeutic_area="immunology",
    )
    assert rule.predicate(TrialFeatureView(loose)) is False
