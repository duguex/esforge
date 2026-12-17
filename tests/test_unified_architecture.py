"""Guardrails enforcing the core + thin codes/<name> architecture."""

from __future__ import annotations

from pathlib import Path

from dft_utils.elements import ATOMIC_NUMBERS
from dft_utils.search import SQLiteEmbeddingBackend, SQLiteFts5Backend


def test_shared_elements_table_has_all_118_elements():
    assert len(ATOMIC_NUMBERS) == 118
    assert ATOMIC_NUMBERS["H"] == 1
    assert ATOMIC_NUMBERS["Fe"] == 26
    assert ATOMIC_NUMBERS["Og"] == 118


def test_orca_preflight_reuses_shared_elements_table():
    src = (Path(__file__).resolve().parent.parent / "orca_qc/preflight.py").read_text(encoding="utf-8")
    assert "from dft_utils.elements import ATOMIC_NUMBERS" in src
    assert "_ATOMIC_NUMBERS = {" not in src


def test_omx_search_delegates_to_shared_sqlite_backends():
    from omx_tools.search import _OmxFts5Backend, _OmxSemanticBackend

    assert issubclass(_OmxFts5Backend, SQLiteFts5Backend)
    assert issubclass(_OmxSemanticBackend, SQLiteEmbeddingBackend)


def test_codes_namespace_exposes_all_three_adapters():
    import codes
    from codes import openmx, orca_qc, vasp

    assert vasp.PLUGIN.name == "vasp"
    assert openmx.PLUGIN.name == "omx"
    assert orca_qc.PLUGIN.name == "orca_qc"
    assert callable(codes.kb_search)


def test_kb_search_returns_bounded_snippets():
    import codes

    for code, query in (("vasp", "ENCUT"), ("omx", "Hubbard U"), ("orca_qc", "B2PLYP")):
        hits = codes.kb_search(code, query, limit=2, max_chars=220)
        assert hits, f"no hits for {code}:{query}"
        for hit in hits:
            assert "snippet" in hit and hit["snippet"]
            assert len(hit["snippet"]) <= 220
