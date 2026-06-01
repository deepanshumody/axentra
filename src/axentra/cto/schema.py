from __future__ import annotations

from datetime import date

from pydantic import BaseModel, ConfigDict, Field

from axentra.types import Phase, ProvenanceRef


class Indication(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    mesh_id: str | None


class Biomarker(BaseModel):
    model_config = ConfigDict(frozen=True)

    symbol: str
    hgnc_id: str | None


class StudyDesign(BaseModel):
    model_config = ConfigDict(frozen=True)

    randomized: bool
    blinding: str
    n_arms: int
    planned_enrollment: int | None


class Arm(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    arm_type: str


class Endpoint(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    kind: str
    is_primary: bool


class EligibilityCriterion(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    is_inclusion: bool
    structured: dict[str, object] | None


class Visit(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    day: int
    window_days: int = Field(ge=0)
    procedures: list[str]


class ScheduleOfAssessments(BaseModel):
    model_config = ConfigDict(frozen=True)

    visits: list[Visit]


class Sponsor(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    sponsor_class: str


class CanonicalTrialObject(BaseModel):
    model_config = ConfigDict(frozen=True)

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
