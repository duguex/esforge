"""Relocated workspace path contract for example corpus and VASP testsuite helpers."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(relative: str):
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_openmx_examples_root_defaults_to_relocated_path(monkeypatch):
    monkeypatch.delenv("OPENMX_CONTAINER_WORK", raising=False)
    mod = _load("scripts/index_omx_examples.py")
    expected = (
        Path.home() / "defect_research" / "repos" / "openmx_container" / "openmx4.0" / "work"
    )
    assert mod.default_root() == expected


def test_openmx_examples_root_honors_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENMX_CONTAINER_WORK", str(tmp_path))
    mod = _load("scripts/index_omx_examples.py")
    assert mod.default_root() == tmp_path


def test_vasp_testsuite_root_defaults_to_relocated_path(monkeypatch):
    monkeypatch.delenv("VASP_TESTSUITE_ROOT", raising=False)
    cross = _load("scripts/cross_engine_examples.py")
    engine = _load("scripts/run_official_engine_tests.py")
    expected = Path.home() / "defect_research" / "repos" / "hack_vasp" / "testsuite"
    assert cross.default_vasp_suite_root() == expected
    assert engine.DEFAULT_VASP_SUITE_HOST == expected


def test_vasp_testsuite_root_honors_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("VASP_TESTSUITE_ROOT", str(tmp_path))
    cross = _load("scripts/cross_engine_examples.py")
    engine = _load("scripts/run_official_engine_tests.py")
    assert cross.default_vasp_suite_root() == tmp_path
    assert engine.DEFAULT_VASP_SUITE_HOST == tmp_path


def test_cache_bootstrap_help_uses_shell_expandable_install_path(monkeypatch, capsys):
    mod = _load("scripts/cache_bootstrap_openmx.py")
    monkeypatch.setattr(sys, "argv", ["cache_bootstrap_openmx.py", "--help"])
    with pytest.raises(SystemExit) as excinfo:
        mod.main()
    assert excinfo.value.code == 0
    help_text = capsys.readouterr().out
    assert 'pip install -e "$HOME/agent_tools/esforge[all]"' in help_text
    assert 'pip install -e "~/agent_tools/esforge[all]"' not in help_text
