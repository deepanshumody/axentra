"""CT.gov v2 API client and CTO mapping.

Parses the nested CT.gov v2 schema (``protocolSection.*`` plus an
``axentraExtensions`` object carrying the structured fields Task 4 reads) into a
fully-populated :class:`CanonicalTrialObject` with provenance attached.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import httpx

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
from axentra.types import ApprovalStatus, Phase, ProvenanceRef

_EXTRACTOR_VERSION = "0.1.0"


@dataclass(frozen=True)
class CtGovRecord:
    """One CT.gov study payload at a single version label.

    All three fields are required: ``nct_id``, ``version`` (a label such as
    ``"1"``, ``"2"``), and ``raw`` (the nested CT.gov v2 JSON body).
    """

    nct_id: str
    version: str
    raw: dict[str, object]


class CtGovClient:
    """Async client over the CT.gov v2 ``/studies/{nct_id}`` endpoint."""

    def __init__(self, transport: httpx.AsyncClient) -> None:
        self._transport = transport

    async def fetch_study(self, nct_id: str) -> CtGovRecord:
        resp = await self._transport.get(f"/api/v2/studies/{nct_id}")
        resp.raise_for_status()
        raw: dict[str, object] = resp.json()
        return CtGovRecord(nct_id=nct_id, version="1", raw=raw)


def _protocol_section(record: CtGovRecord) -> dict[str, object]:
    section = record.raw.get("protocolSection")
    if not isinstance(section, dict):
        raise ValueError(f"{record.nct_id}: missing protocolSection")
    return section


def _extensions(section: dict[str, object]) -> dict[str, object]:
    ext = section.get("axentraExtensions")
    if not isinstance(ext, dict):
        raise ValueError("missing axentraExtensions")
    return ext


def _parse_indication(ext: dict[str, object]) -> Indication:
    ind = ext.get("indication")
    if not isinstance(ind, dict):
        return Indication(text="", mesh_id=None)
    mesh = ind.get("meshId")
    return Indication(
        text=str(ind.get("text", "")),
        mesh_id=str(mesh) if mesh is not None else None,
    )


def _parse_biomarkers(ext: dict[str, object]) -> list[Biomarker]:
    raw = ext.get("biomarkers")
    out: list[Biomarker] = []
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            hgnc = item.get("hgncId")
            out.append(
                Biomarker(
                    symbol=str(item.get("symbol", "")),
                    hgnc_id=str(hgnc) if hgnc is not None else None,
                )
            )
    return out


def _parse_design(ext: dict[str, object]) -> StudyDesign:
    raw = ext.get("design")
    if not isinstance(raw, dict):
        return StudyDesign(randomized=False, blinding="NONE", n_arms=0, planned_enrollment=None)
    enrollment = raw.get("plannedEnrollment")
    return StudyDesign(
        randomized=bool(raw.get("randomized", False)),
        blinding=str(raw.get("blinding", "NONE")),
        n_arms=int(raw.get("nArms", 0)),
        planned_enrollment=int(enrollment) if enrollment is not None else None,
    )


def _parse_arms(ext: dict[str, object]) -> list[Arm]:
    raw = ext.get("arms")
    out: list[Arm] = []
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            out.append(Arm(name=str(item.get("name", "")), arm_type=str(item.get("armType", ""))))
    return out


def _parse_endpoints(ext: dict[str, object]) -> list[Endpoint]:
    raw = ext.get("endpoints")
    out: list[Endpoint] = []
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            out.append(
                Endpoint(
                    name=str(item.get("name", "")),
                    kind=str(item.get("kind", "")),
                    is_primary=bool(item.get("isPrimary", False)),
                )
            )
    return out


def _parse_eligibility(ext: dict[str, object]) -> list[EligibilityCriterion]:
    raw = ext.get("eligibility")
    out: list[EligibilityCriterion] = []
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            structured = item.get("structured")
            structured_dict: dict[str, object] | None = (
                structured if isinstance(structured, dict) else None
            )
            out.append(
                EligibilityCriterion(
                    text=str(item.get("text", "")),
                    is_inclusion=bool(item.get("isInclusion", False)),
                    structured=structured_dict,
                )
            )
    return out


def _parse_soa(ext: dict[str, object]) -> ScheduleOfAssessments:
    raw = ext.get("visits")
    visits: list[Visit] = []
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            procedures_raw = item.get("procedures")
            procedures = (
                [str(p) for p in procedures_raw] if isinstance(procedures_raw, list) else []
            )
            visits.append(
                Visit(
                    name=str(item.get("name", "")),
                    day=int(item.get("day", 0)),
                    window_days=int(item.get("windowDays", 0)),
                    procedures=procedures,
                )
            )
    return ScheduleOfAssessments(visits=visits)


def _parse_sponsor(section: dict[str, object]) -> Sponsor:
    module = section.get("sponsorCollaboratorsModule")
    if isinstance(module, dict):
        lead = module.get("leadSponsor")
        if isinstance(lead, dict):
            return Sponsor(
                name=str(lead.get("name", "")),
                sponsor_class=str(lead.get("class", "")),
            )
    return Sponsor(name="", sponsor_class="")


def _parse_geographies(ext: dict[str, object]) -> list[str]:
    raw = ext.get("geographies")
    return [str(g) for g in raw] if isinstance(raw, list) else []


def _parse_design_date(ext: dict[str, object]) -> date | None:
    raw = ext.get("designDate")
    return date.fromisoformat(str(raw)) if raw is not None else None


def to_cto(record: CtGovRecord) -> CanonicalTrialObject:
    """Map a :class:`CtGovRecord` to a fully-populated CTO.

    Keys off ``record.version`` for provenance; reads the nested CT.gov v2
    camelCase shape (``protocolSection`` + ``axentraExtensions``).
    """
    section = _protocol_section(record)
    ext = _extensions(section)

    provenance = ProvenanceRef(
        source_system="ctgov_v2",
        source_doc_id=record.nct_id,
        source_version=record.version,
        passage_locator="protocolSection",
        extractor="to_cto",
        extractor_version=_EXTRACTOR_VERSION,
        confidence=0.95,
        approval_status=ApprovalStatus.UNREVIEWED,
    )

    return CanonicalTrialObject(
        nct_id=record.nct_id,
        phase=Phase(str(ext.get("phase", "NA"))),
        indication=_parse_indication(ext),
        biomarkers=_parse_biomarkers(ext),
        design=_parse_design(ext),
        arms=_parse_arms(ext),
        endpoints=_parse_endpoints(ext),
        eligibility=_parse_eligibility(ext),
        soa=_parse_soa(ext),
        sponsor=_parse_sponsor(section),
        geographies=_parse_geographies(ext),
        therapeutic_area=str(ext.get("therapeuticArea", "")),
        design_date=_parse_design_date(ext),
        provenance={"cto": provenance},
    )
