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
from axentra.types import Phase


def _crafted_cto() -> CanonicalTrialObject:
    return CanonicalTrialObject(
        nct_id="NCT09999999",
        phase=Phase.PHASE_2,
        indication=Indication(text="Non-small cell lung cancer", mesh_id="D002289"),
        biomarkers=[Biomarker(symbol="EGFR", hgnc_id="HGNC:3236")],
        design=StudyDesign(randomized=True, blinding="double", n_arms=2, planned_enrollment=120),
        arms=[
            Arm(name="Experimental", arm_type="experimental"),
            Arm(name="Control", arm_type="active_comparator"),
        ],
        endpoints=[
            Endpoint(name="ORR", kind="response", is_primary=True),
            Endpoint(name="OS", kind="survival", is_primary=False),
        ],
        eligibility=[
            EligibilityCriterion(text="Age >= 18", is_inclusion=True, structured=None),
            EligibilityCriterion(text="ECOG 0-1", is_inclusion=True, structured=None),
            EligibilityCriterion(
                text="No prior chemo", is_inclusion=False, structured={"prior_lines": 0}
            ),
        ],
        soa=ScheduleOfAssessments(
            visits=[
                Visit(name="Screening", day=-14, window_days=7, procedures=["labs", "ecg"]),
                Visit(
                    name="Cycle 1 Day 1",
                    day=1,
                    window_days=3,
                    procedures=["labs", "mri", "ecg", "pk"],
                ),
                Visit(name="EOT", day=84, window_days=5, procedures=["labs"]),
            ]
        ),
        sponsor=Sponsor(name="Acme Oncology", sponsor_class="INDUSTRY"),
        geographies=["US", "EU"],
        therapeutic_area="oncology",
        design_date=date(2021, 1, 1),
        provenance={},
    )


def test_feature_view_counts_and_windows() -> None:
    fv = TrialFeatureView(_crafted_cto())
    assert fv.n_inclusion_criteria() == 2
    assert fv.n_exclusion_criteria() == 1
    assert fv.min_visit_window_days() == 3
    assert fv.max_visit_density() == 4
    assert fv.has_biomarker() is True
    assert fv.n_primary_endpoints() == 1
    assert [e.name for e in fv.primary_endpoints()] == ["ORR"]
    assert fv.planned_enrollment() == 120
    assert fv.therapeutic_area() == "oncology"


def test_feature_view_empty_soa_returns_none() -> None:
    cto = _crafted_cto()
    cto = cto.model_copy(update={"soa": ScheduleOfAssessments(visits=[])})
    fv = TrialFeatureView(cto)
    assert fv.min_visit_window_days() is None
    assert fv.max_visit_density() == 0


def test_feature_view_exposes_cto_property() -> None:
    # R13: public read-only .cto property.
    cto = _crafted_cto()
    fv = TrialFeatureView(cto)
    assert fv.cto is cto
    assert [b.symbol for b in fv.cto.biomarkers] == ["EGFR"]
