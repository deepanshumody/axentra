from datetime import date

from axentra.cto.schema import (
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
from axentra.ingest.diff import diff_versions
from axentra.types import AmendmentEvent, ChangeCategory, Phase


def _base_cto() -> CanonicalTrialObject:
    return CanonicalTrialObject(
        nct_id="NCT01000001",
        phase=Phase.PHASE_2,
        indication=Indication(text="NSCLC", mesh_id="D002289"),
        biomarkers=[],
        design=StudyDesign(randomized=True, blinding="DOUBLE", n_arms=2, planned_enrollment=240),
        arms=[],
        endpoints=[Endpoint(name="OS", kind="SURVIVAL", is_primary=True)],
        eligibility=[
            EligibilityCriterion(text="Stage IV", is_inclusion=True, structured=None),
            EligibilityCriterion(text="ECOG 0-1", is_inclusion=True, structured=None),
        ],
        soa=ScheduleOfAssessments(
            visits=[
                Visit(name="Screening", day=-14, window_days=14, procedures=["Labs"]),
                Visit(name="C1D1", day=1, window_days=3, procedures=["Dosing"]),
            ]
        ),
        sponsor=Sponsor(name="Oncovera", sponsor_class="INDUSTRY"),
        geographies=["US"],
        therapeutic_area="oncology",
        design_date=date(2023, 3, 15),
        provenance={},
    )


def test_diff_eligibility_change_sets_version_labels_and_changed_fields() -> None:
    prev = _base_cto()
    # Build curr with an extra eligibility criterion via list construction (list is mutable).
    curr = prev.model_copy(
        update={
            "eligibility": [
                *prev.eligibility,
                EligibilityCriterion(
                    text="No prior immunotherapy", is_inclusion=False, structured=None
                ),
            ]
        }
    )

    event = diff_versions(prev, curr, "1", "2", date(2023, 9, 1))

    assert isinstance(event, AmendmentEvent)
    assert event.nct_id == "NCT01000001"
    assert event.from_version == "1"
    assert event.to_version == "2"
    assert event.submitted_date == date(2023, 9, 1)
    assert "eligibility" in event.changed_fields
    assert event.category == ChangeCategory.OTHER
    assert event.is_substantial is False


def test_diff_soa_change_detected() -> None:
    prev = _base_cto()
    # Visit is frozen — use model_copy to produce a modified visit.
    modified_screening = prev.soa.visits[0].model_copy(update={"window_days": 7})
    new_visits = [modified_screening, prev.soa.visits[1]]
    curr = prev.model_copy(update={"soa": ScheduleOfAssessments(visits=new_visits)})

    event = diff_versions(prev, curr, "1", "2", date(2023, 9, 1))

    assert "soa" in event.changed_fields
    assert "eligibility" not in event.changed_fields


def test_diff_noop_yields_empty_changed_fields() -> None:
    prev = _base_cto()
    curr = _base_cto()

    event = diff_versions(prev, curr, "1", "2", date(2023, 9, 1))

    assert event.changed_fields == []
    assert event.from_version == "1"
    assert event.to_version == "2"
    assert event.is_substantial is False


def test_diff_endpoint_change_detected() -> None:
    prev = _base_cto()
    curr = prev.model_copy(
        update={"endpoints": [Endpoint(name="PFS", kind="SURVIVAL", is_primary=True)]}
    )

    event = diff_versions(prev, curr, "1", "2", date(2023, 9, 1))

    assert "endpoint" in event.changed_fields


def test_diff_biomarker_change_detected() -> None:
    prev = _base_cto().model_copy(update={"biomarkers": [Biomarker(symbol="EGFR", hgnc_id="3236")]})
    curr = prev.model_copy(
        update={
            "biomarkers": [
                Biomarker(symbol="EGFR", hgnc_id="3236"),
                Biomarker(symbol="KRAS", hgnc_id="6407"),
            ]
        }
    )

    event = diff_versions(prev, curr, "1", "2", date(2023, 9, 1))

    assert "biomarkers" in event.changed_fields
    assert "eligibility" not in event.changed_fields


def test_diff_noop_biomarkers_not_flagged() -> None:
    prev = _base_cto().model_copy(update={"biomarkers": [Biomarker(symbol="EGFR", hgnc_id="3236")]})
    curr = prev.model_copy(update={"biomarkers": [Biomarker(symbol="EGFR", hgnc_id="3236")]})

    event = diff_versions(prev, curr, "1", "2", date(2023, 9, 1))

    assert event.changed_fields == []
