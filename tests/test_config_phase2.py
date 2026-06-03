"""Tests for the Phase-2 additions to ``Settings`` (additive, env-overridable)."""

from __future__ import annotations

import pytest

from axentra.config import Settings


def test_phase2_defaults() -> None:
    s = Settings()
    assert s.bedrock_region == "us-east-1"
    assert s.embedding_provider == "bedrock"
    assert s.real_embedding_dim == 1024
    assert s.corpus_raw_dir == "data/corpus/raw"
    assert s.scrape_max_rpm == 45
    assert s.scrape_max_connections == 4


def test_phase2_model_id_defaults_are_nonempty() -> None:
    s = Settings()
    assert s.extraction_model_id
    assert s.explanation_model_id
    assert s.judge_model_id
    assert s.embedding_model_id


def test_biomarker_families_default_shape() -> None:
    s = Settings()
    fams = s.biomarker_families
    # The four contract families must be present, each mapping to search terms.
    assert set(fams) == {"EGFR_ALK_NSCLC", "HER2", "PD_L1_IO", "BRAF_MEK_MELANOMA"}
    for terms in fams.values():
        assert isinstance(terms, list)
        assert terms
        assert all(isinstance(t, str) for t in terms)


def test_phase1_fields_preserved() -> None:
    # Additive change must not disturb Phase-1 fields.
    s = Settings()
    assert s.embedding_dim == 16
    assert s.min_support == 20
    assert s.use_bedrock is False


def test_env_override_scalar(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AXENTRA_BEDROCK_REGION", "eu-west-1")
    monkeypatch.setenv("AXENTRA_SCRAPE_MAX_RPM", "10")
    s = Settings()
    assert s.bedrock_region == "eu-west-1"
    assert s.scrape_max_rpm == 10


def test_env_override_real_embedding_dim(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AXENTRA_REAL_EMBEDDING_DIM", "256")
    s = Settings()
    assert s.real_embedding_dim == 256
