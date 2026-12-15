"""VASP DFT code plugin registration."""

from pathlib import Path

from dft_utils.protocol import CodePlugin, register

_PKG = Path(__file__).resolve().parent

plugin = CodePlugin(
    name="vasp",
    display_name="VASP",
    description="VASP INCAR parameter knowledge base — tag lookup, hybrid search, INCAR statistics, co-occurrence analysis, light INCAR generation",
    version="0.3.0",
    package_dir=_PKG,
    skills=[_PKG.parent / "skills" / "vasp-query" / "SKILL.md"],
    cli_module="vasp_query.query",
    generators=["vasp-gen"],
    generator_module="vasp_query.generator",
    compiler_module="vasp_guard.compiler",
    decompiler_module="vasp_guard.decompiler",
    preflight_module="vasp_guard.preflight",
    verify_module="vasp_guard.verify",
    converters=[("vasp", "omx")],
    converter_modules=["omx_tools.vasp2omx"],
)
register(plugin)
