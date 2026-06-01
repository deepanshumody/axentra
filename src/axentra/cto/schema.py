from __future__ import annotations

from datetime import date

from pydantic import BaseModel

from axentra.types import Phase, ProvenanceRef


class Indication(BaseModel):
    text: str
    mesh_id: str | None


class Biomarker(BaseModel):
    symbol: str
    hgnc_id: str | None


class StudyDesign(BaseModel):
    randomized: bool
    blinding: str
    n_arms: int
    planned_enrollment: int | None


class Arm(BaseModel):
    name: str
    arm_type: str


class Endpoint(BaseModel):
    name: str
    kind: str
    is_primary: bool


class EligibilityCriterion(BaseModel):
    text: str
    is_inclusion: bool
    structured: dict[str, object] | None


class Visit(BaseModel):
    name: str
    day: int
    window_days: int
    procedures: list[str]


class ScheduleOfAssessments(BaseModel):
    visits: list[Visit]


class Sponsor(BaseModel):
    name: str
    sponsor_class: str


class CanonicalTrialObject(BaseModel):
    nct_id: str | None
    phase: Phase
    indication: Indication
    biomarkers: list[Biomarker]
    design: StudyDesign
    arms: list[Arm]
    endpoints: list[Endpoint]
    eligibility: list[EligibilityCriterion]
    soa: ScheduleOfAssessments
    sponsor: Sponsor
    geographies: list[str]
    therapeutic_area: str
    design_date: date | None
    provenance: dict[str, ProvenanceRef]
