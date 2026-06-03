from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class _TenantMixin:
    tenant_id: Mapped[str] = mapped_column(String, nullable=False, default="public")
    consent_flag: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)


class ProvenanceRecord(Base, _TenantMixin):
    __tablename__ = "provenance_record"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_system: Mapped[str] = mapped_column(String, nullable=False)
    source_doc_id: Mapped[str] = mapped_column(String, nullable=False)
    source_version: Mapped[str | None] = mapped_column(String, nullable=True)
    passage_locator: Mapped[str | None] = mapped_column(String, nullable=True)
    extractor: Mapped[str] = mapped_column(String, nullable=False)
    extractor_version: Mapped[str] = mapped_column(String, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    approval_status: Mapped[str] = mapped_column(String, nullable=False)


class Study(Base, _TenantMixin):
    __tablename__ = "study"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    nct_id: Mapped[str] = mapped_column(String, unique=True, nullable=False)
    sponsor_name: Mapped[str] = mapped_column(String, nullable=False)
    sponsor_class: Mapped[str] = mapped_column(String, nullable=False)
    indication_text: Mapped[str] = mapped_column(String, nullable=False)
    indication_mesh_id: Mapped[str | None] = mapped_column(String, nullable=True)
    therapeutic_area: Mapped[str] = mapped_column(String, nullable=False)
    biomarker_family: Mapped[str | None] = mapped_column(String, nullable=True)


class StudyVersion(Base, _TenantMixin):
    __tablename__ = "study_version"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    study_id: Mapped[int] = mapped_column(ForeignKey("study.id"), nullable=False)
    version_label: Mapped[str] = mapped_column(String, nullable=False)
    phase: Mapped[str] = mapped_column(String, nullable=False)
    design_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    cto_json: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False)
    provenance_id: Mapped[int] = mapped_column(ForeignKey("provenance_record.id"), nullable=False)
    valid_from: Mapped[date | None] = mapped_column(Date, nullable=True)
    valid_to: Mapped[date | None] = mapped_column(Date, nullable=True)
    system_from: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    system_to: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class StudyAmendment(Base, _TenantMixin):
    __tablename__ = "study_amendment"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    study_id: Mapped[int] = mapped_column(ForeignKey("study.id"), nullable=False)
    nct_id: Mapped[str] = mapped_column(String, nullable=False)
    from_version: Mapped[str] = mapped_column(String, nullable=False)
    to_version: Mapped[str] = mapped_column(String, nullable=False)
    submitted_date: Mapped[date] = mapped_column(Date, nullable=False)
    changed_fields: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False)
    category: Mapped[str] = mapped_column(String, nullable=False)
    is_substantial: Mapped[bool] = mapped_column(Boolean, nullable=False)
    provenance_id: Mapped[int] = mapped_column(ForeignKey("provenance_record.id"), nullable=False)


class EligibilityRow(Base, _TenantMixin):
    __tablename__ = "eligibility_row"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    study_version_id: Mapped[int] = mapped_column(ForeignKey("study_version.id"), nullable=False)
    text: Mapped[str] = mapped_column(String, nullable=False)
    is_inclusion: Mapped[bool] = mapped_column(Boolean, nullable=False)
    structured: Mapped[dict[str, object] | None] = mapped_column(JSONB, nullable=True)
    provenance_id: Mapped[int] = mapped_column(ForeignKey("provenance_record.id"), nullable=False)


class EndpointRow(Base, _TenantMixin):
    __tablename__ = "endpoint_row"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    study_version_id: Mapped[int] = mapped_column(ForeignKey("study_version.id"), nullable=False)
    name: Mapped[str] = mapped_column(String, nullable=False)
    kind: Mapped[str] = mapped_column(String, nullable=False)
    is_primary: Mapped[bool] = mapped_column(Boolean, nullable=False)
    provenance_id: Mapped[int] = mapped_column(ForeignKey("provenance_record.id"), nullable=False)


class VisitRow(Base, _TenantMixin):
    __tablename__ = "visit_row"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    study_version_id: Mapped[int] = mapped_column(ForeignKey("study_version.id"), nullable=False)
    name: Mapped[str] = mapped_column(String, nullable=False)
    day: Mapped[int] = mapped_column(Integer, nullable=False)
    window_days: Mapped[int] = mapped_column(Integer, nullable=False)
    provenance_id: Mapped[int] = mapped_column(ForeignKey("provenance_record.id"), nullable=False)


class EvidenceRow(Base, _TenantMixin):
    """Evidence rows ARE the provenance record for a flag — intentionally NO provenance_id FK."""

    __tablename__ = "evidence_row"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    flag_id: Mapped[str] = mapped_column(String, nullable=False)
    content_hash: Mapped[str] = mapped_column(String, nullable=False)
    payload: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False)
