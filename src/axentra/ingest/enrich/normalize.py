from __future__ import annotations

from typing import Protocol, runtime_checkable

from axentra.cto.schema import Biomarker, Indication


@runtime_checkable
class VocabLookup(Protocol):
    """Controlled-vocabulary resolver.

    Phase 1 supports MeSH (indications) and HGNC (gene symbols) only.
    MedDRA and RxNorm are explicitly DEFERRED (spec section 12); the Protocol
    is kept intentionally narrow but extensible so later phases can add
    ``meddra()`` / ``rxnorm()`` methods without breaking existing callers.
    """

    def mesh(self, text: str) -> str | None: ...

    def hgnc(self, symbol: str) -> str | None: ...


def normalize_indication(text: str, vocab: VocabLookup) -> Indication:
    """Resolve a free-text indication to an :class:`Indication` with a MeSH id.

    The original surface text is preserved verbatim; only ``mesh_id`` is
    resolved (and may be ``None`` when unmapped).
    """
    mesh_id = vocab.mesh(text.strip().lower())
    return Indication(text=text, mesh_id=mesh_id)


def normalize_biomarker(symbol: str, vocab: VocabLookup) -> Biomarker:
    """Resolve a gene/biomarker symbol to a :class:`Biomarker` with an HGNC id.

    The symbol is upper-cased to the conventional HGNC form before lookup and
    storage.
    """
    canonical = symbol.strip().upper()
    hgnc_id = vocab.hgnc(canonical)
    return Biomarker(symbol=canonical, hgnc_id=hgnc_id)


class FakeVocab:
    """Deterministic in-memory :class:`VocabLookup` double for hermetic tests."""

    def __init__(
        self,
        mesh_map: dict[str, str],
        hgnc_map: dict[str, str],
    ) -> None:
        self._mesh_map = mesh_map
        self._hgnc_map = hgnc_map

    def mesh(self, text: str) -> str | None:
        return self._mesh_map.get(text)

    def hgnc(self, symbol: str) -> str | None:
        return self._hgnc_map.get(symbol)
