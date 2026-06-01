from __future__ import annotations

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, Field, model_validator


class Phase(StrEnum):
    PHASE_1 = "PHASE_1"
    PHASE_1_2 = "PHASE_1_2"
    PHASE_2 = "PHASE_2"
    PHASE_2_3 = "PHASE_2_3"
    PHASE_3 = "PHASE_3"
    PHASE_4 = "PHASE_4"
    NA = "NA"


class RiskCategory(StrEnum):
    ELIGIBILITY_RESTRICTIVENESS = "ELIGIBILITY_RESTRICTIVENESS"
    VISIT_WINDOW_AGGRESSIVENESS = "VISIT_WINDOW_AGGRESSIVENESS"
    ENDPOINT_BIOMARKER_MISMATCH = "ENDPOINT_BIOMARKER_MISMATCH"
    SOA_BURDEN = "SOA_BURDEN"
    UNDERPOWERED_ASSUMPTION = "UNDERPOWERED_ASSUMPTION"


class ChangeCategory(StrEnum):
    ELIGIBILITY = "ELIGIBILITY"
    ENDPOINT = "ENDPOINT"
    SOA = "SOA"
    ARMS = "ARMS"
    STATS = "STATS"
    ADMINISTRATIVE = "ADMINISTRATIVE"
    OTHER = "OTHER"


class ApprovalStatus(StrEnum):
    UNREVIEWED = "UNREVIEWED"
    CONFIRMED = "CONFIRMED"
    CORRECTED = "CORRECTED"


class ProvenanceRef(BaseModel):
    source_system: str
    source_doc_id: str
    source_version: str | None
    passage_locator: str | None
    extractor: str
    extractor_version: str
    confidence: float = Field(ge=0.0, le=1.0)
    approval_status: ApprovalStatus


class AmendmentEvent(BaseModel):
    nct_id: str
    from_version: str
    to_version: str
    submitted_date: date
    changed_fields: list[str]
    category: ChangeCategory
    is_substantial: bool


class ComparatorTrial(BaseModel):
    nct_id: str
    version: str
    similarity: float
    amended: bool
    amendment_events: list[AmendmentEvent]


class ComparatorCohort(BaseModel):
    query_fingerprint: str
    members: list[ComparatorTrial]
    support: int = 0

    @model_validator(mode="after")
    def _derive_support(self) -> ComparatorCohort:
        self.support = len(self.members)
        return self


class CitedPassage(BaseModel):
    source_system: str
    source_doc_id: str
    passage_locator: str
    text: str


class EvidenceBundle(BaseModel):
    comparator_nct_versions: list[tuple[str, str]]
    cited_passages: list[CitedPassage]
    cost_mapping: dict[str, float]
    content_hash: str


class FlagCandidate(BaseModel):
    flag_id: str
    category: RiskCategory
    rule_or_model_id: str
    comparators: ComparatorCohort
    effect_size: float
    calibrated_probability: float | None
    time_to_amendment_days: float | None
    evidence: EvidenceBundle


class Abstention(BaseModel):
    category: RiskCategory
    reason: str
    support: int


class RunManifest(BaseModel):
    rule_pack_version: str
    model_version: str
    corpus_snapshot_id: str
    signature: str


class BacktestResult(BaseModel):
    category: RiskCategory
    slice: str
    precision: float = Field(ge=0.0, le=1.0)
    fpr: float = Field(ge=0.0, le=1.0)
    ece: float = Field(ge=0.0, le=1.0)
    coverage: float = Field(ge=0.0, le=1.0)
    n: int
    passed: bool
