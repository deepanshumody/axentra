"""Map a REAL ClinicalTrials.gov v2 ``protocolSection`` to a frozen CTO.

Phase-1 :func:`axentra.ingest.ctgov.to_cto` reads ``protocolSection
['axentraExtensions']`` — a SYNTHETIC block present only in our own fixtures.
A genuine CT.gov record has NO such block, so ``to_cto`` raises
``ValueError("missing axentraExtensions")`` on every real study. This module is
the adapter from the GENUINE module shape into the SAME frozen
:class:`CanonicalTrialObject`, constructed in ONE call, with provenance marked
``source_system="ctgov_real"``.

CT.gov has no structured schedule-of-assessments, so ``soa`` is always empty.
``therapeutic_area`` is fixed to ``"oncology"`` for this corpus.
"""

from __future__ import annotations

from datetime import date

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
)
from axentra.ingest.ctgov import CtGovRecord, _protocol_section
from axentra.types import ApprovalStatus, CitedPassage, Phase, ProvenanceRef

_EXTRACTOR_VERSION = "0.2.0"

# CT.gov designModule.phases tokens -> our Phase enum.
_PHASE_MAP: dict[str, Phase] = {
    "EARLY_PHASE1": Phase.PHASE_1,
    "PHASE1": Phase.PHASE_1,
    "PHASE1/PHASE2": Phase.PHASE_1_2,
    "PHASE2": Phase.PHASE_2,
    "PHASE2/PHASE3": Phase.PHASE_2_3,
    "PHASE3": Phase.PHASE_3,
    "PHASE4": Phase.PHASE_4,
    "NA": Phase.NA,
}

# Gene symbols we recognise from conditions/keywords for biomarker tagging.
_KNOWN_BIOMARKERS: tuple[str, ...] = (
    "EGFR",
    "ALK",
    "ROS1",
    "KRAS",
    "BRAF",
    "MEK",
    "HER2",
    "ERBB2",
    "PD-L1",
    "PDL1",
    "MET",
    "RET",
    "NTRK",
)


def _module(section: dict[str, object], name: str) -> dict[str, object]:
    mod = section.get(name)
    return mod if isinstance(mod, dict) else {}


def _str(value: object, default: str = "") -> str:
    return str(value) if value is not None else default


def _nct_id(section: dict[str, object]) -> str:
    ident = _module(section, "identificationModule")
    return _str(ident.get("nctId"))


def _parse_phase(section: dict[str, object]) -> Phase:
    design = _module(section, "designModule")
    phases = design.get("phases")
    if isinstance(phases, list) and phases:
        token = str(phases[0]).upper().replace(" ", "")
        return _PHASE_MAP.get(token, Phase.NA)
    return Phase.NA


def _parse_indication(section: dict[str, object]) -> Indication:
    conditions = _module(section, "conditionsModule").get("conditions")
    if isinstance(conditions, list) and conditions:
        text = "; ".join(str(c) for c in conditions if c is not None)
        return Indication(text=text, mesh_id=None)
    return Indication(text="", mesh_id=None)


def _condition_keyword_tokens(section: dict[str, object]) -> list[str]:
    cond_mod = _module(section, "conditionsModule")
    tokens: list[str] = []
    for key in ("conditions", "keywords"):
        raw = cond_mod.get(key)
        if isinstance(raw, list):
            tokens.extend(str(t) for t in raw if t is not None)
    return tokens


def _parse_biomarkers(section: dict[str, object]) -> list[Biomarker]:
    tokens = " ".join(_condition_keyword_tokens(section)).upper()
    seen: list[str] = []
    out: list[Biomarker] = []
    for symbol in _KNOWN_BIOMARKERS:
        if symbol in tokens and symbol not in seen:
            seen.append(symbol)
            out.append(Biomarker(symbol=symbol, hgnc_id=None))
    return out


def _parse_design(section: dict[str, object]) -> StudyDesign:
    design = _module(section, "designModule")
    info = design.get("designInfo")
    info_dict: dict[str, object] = info if isinstance(info, dict) else {}

    allocation = str(info_dict.get("allocation", "")).upper()
    randomized = allocation == "RANDOMIZED"

    masking_info = info_dict.get("maskingInfo")
    blinding = "NONE"
    if isinstance(masking_info, dict):
        blinding = str(masking_info.get("masking", "NONE")).upper() or "NONE"

    planned: int | None = None
    enrollment_info = design.get("enrollmentInfo")
    if isinstance(enrollment_info, dict):
        count = enrollment_info.get("count")
        if count is not None:
            planned = int(count)

    arms_mod = _module(section, "armsInterventionsModule")
    arm_groups = arms_mod.get("armGroups")
    n_arms = len(arm_groups) if isinstance(arm_groups, list) else 0

    return StudyDesign(
        randomized=randomized,
        blinding=blinding,
        n_arms=n_arms,
        planned_enrollment=planned,
    )


def _parse_arms(section: dict[str, object]) -> list[Arm]:
    arm_groups = _module(section, "armsInterventionsModule").get("armGroups")
    out: list[Arm] = []
    if isinstance(arm_groups, list):
        for item in arm_groups:
            if not isinstance(item, dict):
                continue
            out.append(
                Arm(
                    name=_str(item.get("label")),
                    arm_type=_str(item.get("type")),
                )
            )
    return out


def _parse_endpoints(section: dict[str, object]) -> list[Endpoint]:
    outcomes = _module(section, "outcomesModule")
    out: list[Endpoint] = []
    for key, is_primary in (("primaryOutcomes", True), ("secondaryOutcomes", False)):
        raw = outcomes.get(key)
        if not isinstance(raw, list):
            continue
        for item in raw:
            if not isinstance(item, dict):
                continue
            out.append(
                Endpoint(
                    name=_str(item.get("measure")),
                    kind="",
                    is_primary=is_primary,
                )
            )
    return out


def _split_eligibility(text: str) -> list[EligibilityCriterion]:
    """Parse the free-text ``eligibilityCriteria`` block into criteria.

    CT.gov ships eligibility as one prose blob with "Inclusion Criteria:" and
    "Exclusion Criteria:" headers and bullet lines. We split on those headers
    and emit one criterion per non-empty bullet/line, tagging inclusion vs
    exclusion from the active header.
    """
    out: list[EligibilityCriterion] = []
    is_inclusion = True
    for raw_line in text.splitlines():
        line = raw_line.strip().lstrip("*-•").strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith("inclusion criteria"):
            is_inclusion = True
            continue
        if low.startswith("exclusion criteria"):
            is_inclusion = False
            continue
        out.append(EligibilityCriterion(text=line, is_inclusion=is_inclusion, structured=None))
    return out


def _parse_eligibility(section: dict[str, object]) -> list[EligibilityCriterion]:
    elig_mod = _module(section, "eligibilityModule")
    criteria = elig_mod.get("eligibilityCriteria")
    if isinstance(criteria, str) and criteria.strip():
        return _split_eligibility(criteria)
    return []


def _parse_sponsor(section: dict[str, object]) -> Sponsor:
    lead = _module(section, "sponsorCollaboratorsModule").get("leadSponsor")
    if isinstance(lead, dict):
        return Sponsor(
            name=_str(lead.get("name")),
            sponsor_class=_str(lead.get("class")),
        )
    return Sponsor(name="", sponsor_class="")


def _parse_design_date(section: dict[str, object]) -> date | None:
    status = _module(section, "statusModule")
    raw = status.get("studyFirstSubmitDate")
    if raw is None:
        raw = status.get("lastUpdateSubmitDate")
    if isinstance(raw, str) and raw.strip():
        return date.fromisoformat(raw)
    return None


def real_to_cto(
    record: CtGovRecord,
    biomarker_family: str | None = None,
) -> CanonicalTrialObject:
    """Map a REAL CT.gov ``protocolSection`` to a frozen CTO in ONE call.

    ``biomarker_family`` is accepted for caller bookkeeping (it is the search
    family the NCT came from); biomarkers themselves are inferred from the
    conditions/keywords. SoA is always empty (CT.gov has no structured SoA).
    """
    section = _protocol_section(record)
    nct_id = _nct_id(section) or record.nct_id

    provenance = ProvenanceRef(
        source_system="ctgov_real",
        source_doc_id=nct_id,
        source_version=record.version,
        passage_locator="protocolSection",
        extractor="real_to_cto",
        extractor_version=_EXTRACTOR_VERSION,
        confidence=0.90,
        approval_status=ApprovalStatus.UNREVIEWED,
    )

    return CanonicalTrialObject(
        nct_id=nct_id,
        phase=_parse_phase(section),
        indication=_parse_indication(section),
        biomarkers=_parse_biomarkers(section),
        design=_parse_design(section),
        arms=_parse_arms(section),
        endpoints=_parse_endpoints(section),
        eligibility=_parse_eligibility(section),
        soa=ScheduleOfAssessments(visits=[]),
        sponsor=_parse_sponsor(section),
        geographies=[],
        therapeutic_area="oncology",
        design_date=_parse_design_date(section),
        provenance={"cto": provenance},
    )


def real_cited_passages(record: CtGovRecord) -> list[CitedPassage]:
    """Return GENUINE eligibility + outcome prose as cited passages.

    Each passage's ``text`` is the real free-text from the source record;
    ``passage_locator`` is the field path it was lifted from.
    """
    section = _protocol_section(record)
    nct_id = _nct_id(section) or record.nct_id
    out: list[CitedPassage] = []

    elig_mod = _module(section, "eligibilityModule")
    criteria = elig_mod.get("eligibilityCriteria")
    if isinstance(criteria, str) and criteria.strip():
        out.append(
            CitedPassage(
                source_system="ctgov",
                source_doc_id=nct_id,
                passage_locator="eligibilityModule.eligibilityCriteria",
                text=criteria.strip(),
            )
        )

    outcomes = _module(section, "outcomesModule")
    for key in ("primaryOutcomes", "secondaryOutcomes"):
        raw = outcomes.get(key)
        if not isinstance(raw, list):
            continue
        for idx, item in enumerate(raw):
            if not isinstance(item, dict):
                continue
            description = item.get("description")
            measure = item.get("measure")
            text = _str(description) or _str(measure)
            if not text.strip():
                continue
            out.append(
                CitedPassage(
                    source_system="ctgov",
                    source_doc_id=nct_id,
                    passage_locator=f"outcomesModule.{key}[{idx}].description",
                    text=text.strip(),
                )
            )
    return out
