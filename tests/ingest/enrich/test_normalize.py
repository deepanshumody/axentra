from __future__ import annotations

from axentra.cto.schema import Biomarker, Indication
from axentra.ingest.enrich.normalize import (
    FakeVocab,
    normalize_biomarker,
    normalize_indication,
)


def test_normalize_indication_uses_vocab() -> None:
    vocab = FakeVocab(
        mesh_map={"non-small cell lung cancer": "D002289"},
        hgnc_map={},
    )
    ind = normalize_indication("Non-Small Cell Lung Cancer", vocab)
    assert isinstance(ind, Indication)
    assert ind.text == "Non-Small Cell Lung Cancer"
    assert ind.mesh_id == "D002289"


def test_normalize_indication_unmapped_is_none() -> None:
    vocab = FakeVocab(mesh_map={}, hgnc_map={})
    ind = normalize_indication("Rare unknown condition", vocab)
    assert ind.mesh_id is None


def test_normalize_biomarker_uses_vocab() -> None:
    vocab = FakeVocab(mesh_map={}, hgnc_map={"EGFR": "HGNC:3236"})
    bm = normalize_biomarker("egfr", vocab)
    assert isinstance(bm, Biomarker)
    assert bm.symbol == "EGFR"
    assert bm.hgnc_id == "HGNC:3236"


def test_normalize_biomarker_unmapped_is_none() -> None:
    vocab = FakeVocab(mesh_map={}, hgnc_map={})
    bm = normalize_biomarker("ZZZ9", vocab)
    assert bm.symbol == "ZZZ9"
    assert bm.hgnc_id is None


def test_fakevocab_satisfies_protocol() -> None:
    from axentra.ingest.enrich.normalize import VocabLookup

    vocab: VocabLookup = FakeVocab(mesh_map={}, hgnc_map={})
    assert vocab.mesh("anything") is None
    assert vocab.hgnc("ANY") is None
