"""ORCA 7 code-plugin registration (package name: ``orca_qc``)."""

from pathlib import Path

from dft_utils.protocol import CodePlugin, register

_PKG = Path(__file__).resolve().parent

plugin = CodePlugin(
    name="orca_qc",
    display_name="ORCA 7",
    description="ORCA 7 input parsing, deterministic compilation, physical preflight and local FTS5 manual search",
    version="0.1.0",
    package_dir=_PKG,
    skills=[],
    cli_module="orca_qc.search",
    decompiler_module="orca_qc.parser",
    compiler_module="orca_qc.compiler",
    preflight_module="orca_qc.preflight",
)
register(plugin)
