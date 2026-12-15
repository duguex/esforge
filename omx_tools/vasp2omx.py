"""vasp2omx — Convert VASP INCAR to OpenMX .dat input file.

Translates VASP calculation intent and parameters into an equivalent
OpenMX .dat input via the v0.4 CalcIR compiler.  The conversion never silently
substitutes PBEsol with GGA-PBE and preserves DFT+U, MAGMOM and SIGMA.

Usage:
    vasp2omx INCAR POSCAR [-o output.dat] [-t template] [--dry-run] [-v]
"""

import argparse
import json
import sys
from pathlib import Path

from dft_utils.ir import CalcIR, DftUSpec, KpointsSpec

from omx_tools.mapping import (
    expand_per_species_value,
    parse_ldau_params,
    parse_magmom_spec,
)
from omx_tools.parsers.vasp import (
    compute_charge_from_nelect,
    parse_incar,
)
from omx_tools.semantic import decode_omx, encode_vasp
from omx_tools.compiler import compile as compile_omx
from omx_tools.compiler import load_structure

PKG_DIR = Path(__file__).resolve().parent


def _find_potcar(incar_path: str) -> str | None:
    """Look for POTCAR alongside the INCAR file."""
    incar_dir = Path(incar_path).parent
    potcar_path = incar_dir / "POTCAR"
    if potcar_path.is_file():
        return str(potcar_path)
    return None


def _warn(code: str, message: str, **evidence) -> dict:
    return {
        "severity": "warning",
        "code": code,
        "message": message,
        "evidence": evidence,
    }


def _build_calc_ir(
    params: dict,
    sem_ir,
    structure_path: str,
    template: str | None,
) -> tuple[CalcIR, list[dict]]:
    """Bridge parsed INCAR + SemanticIR into CalcIR with structured axes."""
    calc_ir = CalcIR.from_semantic_v03(sem_ir)
    extra_warnings: list[dict] = []

    structure = load_structure(structure_path)
    species_order = structure["species"]
    symbols = structure["symbols"]
    upper_params = {str(k).upper(): v for k, v in params.items()}

    if template:
        calc_ir.openmx_template = template

    # Warnings captured by encode_vasp (e.g. GGA=PS PBEsol).
    for note in sem_ir.provenance.notes:
        if note.startswith("WARN "):
            code, _, msg = note[5:].partition(": ")
            if code == "XC_PBESOL_UNSUPPORTED":
                # Compiler emits the canonical PBEsol warning; keep one copy.
                continue
            extra_warnings.append(_warn(code, msg))

    # Structured DFT+U axis (positional VASP arrays → per-species dicts).
    ldau = parse_ldau_params(upper_params)
    if ldau is not None:
        extra_warnings.extend(ldau["warnings"])
        spec = ldau["spec"]
        if spec.get("enabled"):
            n_sp = len(species_order)
            l_list = expand_per_species_value(spec.get("l_values"), n_sp)
            u_list = expand_per_species_value(spec.get("u_values"), n_sp)
            j_list = expand_per_species_value(spec.get("j_values"), n_sp, default=0.0)
            if l_list is None or u_list is None or j_list is None:
                extra_warnings.append(_warn(
                    "LDAU_UNREPRESENTABLE",
                    f"LDAUL/LDAUU/LDAUJ cannot be aligned with {n_sp} species "
                    f"{species_order}",
                ))
            else:
                try:
                    l_map = {sp: int(v) for sp, v in zip(species_order, l_list)}
                    u_map = {sp: float(v) for sp, v in zip(species_order, u_list)}
                    j_map = {sp: float(v) for sp, v in zip(species_order, j_list)}
                    ldautype = int(spec.get("ldautype", 2))
                except (TypeError, ValueError) as exc:
                    extra_warnings.append(_warn(
                        "LDAU_UNREPRESENTABLE",
                        f"LDAU values unparsable: {exc}",
                    ))
                else:
                    calc_ir.physics.dft_u = DftUSpec(
                        ldautype=ldautype,
                        u_values=u_map,
                        j_values=j_map,
                        l_values=l_map,
                    )

    # Structured MAGMOM axis (per-atom moments → per-species lists).
    if "MAGMOM" in upper_params:
        raw_mag = upper_params["MAGMOM"]
        moments = parse_magmom_spec(raw_mag)
        if moments is None:
            extra_warnings.append(_warn(
                "MAGMOM_UNREPRESENTABLE",
                f"MAGMOM={raw_mag!r} could not be parsed as per-atom moments",
                value=str(raw_mag),
            ))
        elif len(moments) != len(symbols):
            extra_warnings.append(_warn(
                "MAGMOM_UNREPRESENTABLE",
                f"MAGMOM has {len(moments)} moments but structure has "
                f"{len(symbols)} atoms",
                magmom_count=len(moments),
                n_atoms=len(symbols),
            ))
        else:
            by_species: dict[str, list[float]] = {}
            for sp, moment in zip(symbols, moments):
                by_species.setdefault(sp, []).append(float(moment))
            calc_ir.physics.spin.init_magmom = by_species

    return calc_ir, extra_warnings


def cli():
    """Command-line entry point for vasp2omx."""
    parser = argparse.ArgumentParser(
    )
    parser.add_argument("incar", help="Path to VASP INCAR file")
    parser.add_argument("structure", help="Path to structure file (POSCAR/CIF/XYZ)")
    parser.add_argument("-o", "--output", help="Output .dat path (default: <stem>.dat)")
    parser.add_argument("-t", "--template",
                        help="Override auto-detected template name")
    parser.add_argument("-d", "--dry-run", action="store_true",
                        help="Print .dat to stdout instead of writing")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Show parameter mapping details on stderr")
    parser.add_argument("--kspacing", type=float, default=0.33,
                        help="k-point spacing in 1/Å (default: 0.33)")
    parser.add_argument("--charge", type=float, default=None,
                        help="Override charge state (auto-detected from NELECT+POTCAR)")

    args = parser.parse_args()

    # ── Step 1: Read INCAR ──────────────────────────────────────────────
    incar_path = args.incar
    if not Path(incar_path).is_file():
        err = {"error": f"INCAR file not found: {incar_path}",
               "suggestion": "Check the path and try again"}
        print(json.dumps(err))
        sys.exit(1)

    try:
        params = parse_incar(incar_path)
    except Exception as exc:
        err = {"error": f"Failed to parse INCAR: {exc}",
               "suggestion": "Ensure the file is a valid VASP INCAR"}
        print(json.dumps(err))
        sys.exit(1)

    if args.verbose:
        print(f"[INFO] Parsed {len(params)} parameters from {incar_path}",
              file=sys.stderr)

    # ── Step 2: Semantic IR (encode VASP → CalcIR → OpenMX compiler) ────
    template_override = args.template
    try:
        sem_ir = encode_vasp(
            params,
            structure_path=args.structure,
            template=template_override,
        )
        calc_ir, extra_warnings = _build_calc_ir(
            params, sem_ir, args.structure, template_override,
        )
    except Exception as exc:
        err = {"error": f"Failed to parse structure or build CalcIR: {exc}",
               "suggestion": "Check the structure file (POSCAR/CIF/XYZ) and INCAR"}
        print(json.dumps(err))
        sys.exit(1)

    if args.verbose:
        print(
            f"[INFO] IR calc_class={sem_ir.calc_class} "
            f"template={calc_ir.openmx_template}",
            file=sys.stderr,
        )
        if sem_ir.provenance.dropped:
            for item in sem_ir.provenance.dropped:
                print(
                    f"[WARN] {item.get('tag')} — {item.get('reason')}",
                    file=sys.stderr,
                )
        if sem_ir.provenance.unmapped:
            print(
                f"[WARN] unmapped tags: {', '.join(sem_ir.provenance.unmapped)}",
                file=sys.stderr,
            )

    template, overrides = decode_omx(sem_ir)
    if template_override:
        template = template_override
        calc_ir.openmx_template = template_override

    # ── Step 5a: Auto-detect charge from NELECT + POTCAR ─────────────────
    nelect = params.get("NELECT")
    if nelect is not None and args.charge is None:
        potcar_path = _find_potcar(incar_path)
        if potcar_path:
            try:
                charge = compute_charge_from_nelect(
                    float(nelect), args.structure, potcar_path,
                )
                if charge != float(nelect):
                    calc_ir.physics.charge_q = charge
                    overrides["scf_system_charge"] = charge
                    if args.verbose:
                        print(
                            f"[INFO] NELECT={nelect} → charge={charge:.1f} "
                            f"(auto-detected from POTCAR)",
                            file=sys.stderr,
                        )
                else:
                    if args.verbose:
                        print(
                            f"[WARN] Could not compute charge from NELECT={nelect}",
                            file=sys.stderr,
                        )
            except Exception as exc:
                if args.verbose:
                    print(f"[WARN] Failed to parse POTCAR: {exc}",
                          file=sys.stderr)
        else:
            if args.verbose:
                print(
                    f"[WARN] No POTCAR found near INCAR, NELECT={nelect} "
                    f"not converted to charge. Use --charge FLOAT to set manually.",
                    file=sys.stderr,
                )

    # ── Step 5b: Apply --charge override ─────────────────────────────────
    if args.charge is not None:
        calc_ir.physics.charge_q = float(args.charge)
        overrides["scf_system_charge"] = args.charge
        if args.verbose:
            print(
                f"[INFO] --charge={args.charge}: overrides NELECT mapping",
                file=sys.stderr,
            )

    calc_ir.kpoints = KpointsSpec(kspacing=args.kspacing)

    if args.verbose:
        print(f"[INFO] OpenMX overrides: {len(overrides)} keys", file=sys.stderr)
        print(f"Reading structure: {args.structure}", file=sys.stderr)
        print(f"Using template: {template} —", file=sys.stderr)
        for key, value in overrides.items():
            print(f"  Override: {key} = {value}", file=sys.stderr)

    # ── Step 6: Compile deterministic .dat ──────────────────────────────
    if args.output:
        out_path = Path(args.output).expanduser()
        if not out_path.is_absolute():
            out_path = Path.cwd() / out_path
    else:
        out_path = Path.cwd() / f"{Path(args.structure).stem}.dat"
    out_path = out_path.resolve()

    try:
        result = compile_omx(
            calc_ir,
            out_path.parent,
            output_path=out_path,
            dry_run=args.dry_run,
            template=template_override,
            kspacing=args.kspacing,
            write_manifest=False,
            run_preflight_check=True,
        )
    except Exception as exc:
        err = {"error": f"Failed to generate OpenMX input: {exc}",
               "suggestion": "Check the structure file and template"}
        print(json.dumps(err))
        sys.exit(1)

    # Fatal environment errors match the historical converter contract.
    fatal_codes = {"DATA_PATH_MISSING", "DATA_PATH_NOT_FOUND", "VPS_DIR_NOT_FOUND"}
    fatal = [e for e in result.get("errors") or [] if e.get("code") in fatal_codes]
    if fatal:
        err = {
            "error": fatal[0].get("message", "OpenMX data path invalid"),
            "suggestion": "Set OPENMX_DFT_DATA_PATH to your DFT_DATA19 directory "
                          "(e.g. /mnt/shared/DFT_DATA19).",
        }
        print(json.dumps(err))
        sys.exit(1)

    all_warnings = list(result.get("warnings") or []) + list(extra_warnings)
    seen: set[tuple[str, str]] = set()
    for w in all_warnings:
        code = str(w.get("code", "WARNING"))
        msg = str(w.get("message", ""))
        key = (code, msg)
        if key in seen:
            continue
        seen.add(key)
        print(f"[WARN] {code}: {msg}", file=sys.stderr)

    if args.dry_run:
        sys.stdout.write(result["dat_text"])
        if args.verbose:
            print("(dry-run: printed to stdout)", file=sys.stderr)
    else:
        if args.verbose:
            print(f"Written: {out_path}", file=sys.stderr)


# ── Converter registration ───────────────────────────────────────────


def _convert_vasp_to_omx(input_path: str, structure_path: str = "", **kwargs) -> str:
    """Convert VASP INCAR to OpenMX .dat.  Returns output path."""
    old = sys.argv[:]
    argv = ["vasp2omx", input_path, structure_path]
    if kwargs.get("output"):
        argv += ["-o", kwargs["output"]]
    if kwargs.get("template"):
        argv += ["-t", kwargs["template"]]
    if kwargs.get("dry_run"):
        argv += ["--dry-run"]
    sys.argv = argv
    try:
        cli()
    except SystemExit:
        pass
    finally:
        sys.argv = old
    # Return guessed output path
    return kwargs.get("output", "") or Path(input_path).stem + ".omx.dat"


try:
    from dft_utils.convert import register
    register("vasp", "omx", _convert_vasp_to_omx,
             "VASP INCAR → OpenMX .dat")
except ImportError:
    pass


if __name__ == "__main__":
    cli()
