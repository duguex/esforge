"""Zero-dependency stdlib parsers for VASP INCAR, POSCAR, POTCAR, KPOINTS, and OUTCAR."""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

# Precompiled OUTCAR field patterns. parse_outcar scans many thousands of
# lines; avoiding re's per-call pattern-cache lookup keeps the hot loop lean
# without changing what any pattern matches.
_OUTCAR_NUM = r"([-+]?[0-9]*\.?[0-9]+(?:[Ee][-+]?[0-9]+)?)"
_RE_NELECT = re.compile(r"NELECT\s*=\s*" + _OUTCAR_NUM)
_RE_ENCUT = re.compile(r"ENCUT\s*=\s*" + _OUTCAR_NUM)
_RE_ISPIN = re.compile(r"ISPIN\s*=\s*(\d+)")
_RE_LSORBIT = re.compile(r"LSORBIT\s*=\s*([TFtf])")
_RE_LNONCOLLINEAR = re.compile(r"LNONCOLLINEAR\s*=\s*([TFtf])")
_RE_LDAU = re.compile(r"LDAU\s*=\s*([TFtf])")
_RE_ISYM = re.compile(r"ISYM\s*=\s*(-?\d+)")
_RE_LHFCALC = re.compile(r"LHFCALC\s*=\s*([TFtf])")
_RE_NSW = re.compile(r"NSW\s*=\s*(\d+)")
_RE_IBRION = re.compile(r"IBRION\s*=\s*(-?\d+)")
_RE_NELM = re.compile(r"NELM\s*=\s*(\d+)")
_RE_NIONS = re.compile(r"NIONS\s*=\s*(\d+)")
_RE_NKPTS = re.compile(r"NKPTS\s*=\s*(\d+)")
_RE_TOTEN = re.compile(r"TOTEN\s*=\s*" + _OUTCAR_NUM)
_RE_E0 = re.compile(r"energy\(sigma->0\)\s*=\s*" + _OUTCAR_NUM)


def _strip_comment(line: str) -> str:
    for sep in ("#", "!"):
        if sep in line:
            line = line.split(sep, 1)[0]
    return line.strip()


def parse_fortran_bool(val: str | None) -> bool | None:
    if val is None:
        return None
    s = val.strip().upper().strip(".")
    if s in ("T", "TRUE", "1"):
        return True
    if s in ("F", "FALSE", "0"):
        return False
    return None


def expand_vasp_list(raw: str) -> list[str]:
    """Expand VASP shorthand like '4*0.0 2*5.0' into individual token strings."""
    tokens: list[str] = []
    for part in raw.strip().split():
        if "*" in part:
            left, right = part.split("*", 1)
            try:
                count = int(left)
                if count >= 0:
                    tokens.extend([right] * count)
                    continue
            except ValueError:
                pass
        tokens.append(part)
    return tokens


def parse_incar(path: Path) -> dict[str, Any]:
    """Parse INCAR into uppercase tag map plus duplicate-key tracking."""
    text = path.read_text(encoding="utf-8", errors="replace")
    tags: dict[str, str] = {}
    duplicates: list[dict[str, str]] = []
    lines = text.splitlines()

    for lineno, raw_line in enumerate(lines, start=1):
        clean = _strip_comment(raw_line)
        if not clean:
            continue
        # INCAR supports ';' as inline statement separator
        for stmt in clean.split(";"):
            stmt = stmt.strip()
            if "=" in stmt:
                key, val = stmt.split("=", 1)
            else:
                parts = stmt.split(None, 1)
                if len(parts) != 2:
                    continue
                key, val = parts
            key = key.strip().upper()
            val = val.strip()
            if not key:
                continue
            if key in tags and tags[key].strip().upper() != val.strip().upper():
                duplicates.append(
                    {
                        "tag": key,
                        "previous": tags[key],
                        "new": val,
                        "line": str(lineno),
                    }
                )
            tags[key] = val

    return {
        "path": str(path),
        "tags": tags,
        "duplicates": duplicates,
    }


def canonical_element(symbol: str) -> str:
    """Normalize POTCAR/POSCAR element label like 'Ca_pv', 'Ga_d', 'H.5' -> 'Ca', 'Ga', 'H'."""
    s = symbol.strip()
    if "_" in s:
        s = s.split("_", 1)[0]
    if "." in s:
        s = s.split(".", 1)[0]
    m = re.match(r"^([A-Za-z]{1,2})", s)
    return m.group(1).capitalize() if m else s


def _mat_det3(m: list[list[float]]) -> float:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _mat_inv3(m: list[list[float]]) -> list[list[float]] | None:
    det = _mat_det3(m)
    if abs(det) < 1e-12:
        return None
    inv_det = 1.0 / det
    return [
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv_det,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv_det,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv_det,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv_det,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv_det,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv_det,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv_det,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv_det,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv_det,
        ],
    ]


def _frac_to_cart(f: list[float], lat: list[list[float]]) -> tuple[float, float, float]:
    return (
        f[0] * lat[0][0] + f[1] * lat[1][0] + f[2] * lat[2][0],
        f[0] * lat[0][1] + f[1] * lat[1][1] + f[2] * lat[2][1],
        f[0] * lat[0][2] + f[1] * lat[1][2] + f[2] * lat[2][2],
    )


def _cart_to_frac(c: list[float], lat_inv: list[list[float]]) -> list[float]:
    # c = f @ lat  =>  f = c @ lat_inv
    return [
        c[0] * lat_inv[0][0] + c[1] * lat_inv[1][0] + c[2] * lat_inv[2][0],
        c[0] * lat_inv[0][1] + c[1] * lat_inv[1][1] + c[2] * lat_inv[2][1],
        c[0] * lat_inv[0][2] + c[1] * lat_inv[1][2] + c[2] * lat_inv[2][2],
    ]


def _min_periodic_distance(
    frac_coords: list[list[float]],
    lat: list[list[float]],
    species_per_atom: list[str],
    max_atoms_exact: int = 250,
) -> dict[str, Any]:
    """Compute minimum periodic interatomic distance (Angstrom) via wrapped fractional MIC."""
    n = len(frac_coords)
    if n < 2:
        return {"min_distance": None, "pair": None, "skipped": False}
    if n > max_atoms_exact:
        return {"min_distance": None, "pair": None, "skipped": True, "reason": f"n_atoms={n}>{max_atoms_exact}"}

    wrapped = [[x - math.floor(x) for x in f] for f in frac_coords]
    a0, a1, a2 = lat[0]
    b0, b1, b2 = lat[1]
    c0, c1, c2 = lat[2]

    min_d2 = float("inf")
    best_pair: tuple[int, int] | None = None

    for i in range(n):
        fi0, fi1, fi2 = wrapped[i]
        for j in range(i + 1, n):
            df0 = wrapped[j][0] - fi0
            df1 = wrapped[j][1] - fi1
            df2 = wrapped[j][2] - fi2
            if df0 > 0.5:
                df0 -= 1.0
            elif df0 < -0.5:
                df0 += 1.0
            if df1 > 0.5:
                df1 -= 1.0
            elif df1 < -0.5:
                df1 += 1.0
            if df2 > 0.5:
                df2 -= 1.0
            elif df2 < -0.5:
                df2 += 1.0
            dx = df0 * a0 + df1 * b0 + df2 * c0
            dy = df0 * a1 + df1 * b1 + df2 * c1
            dz = df0 * a2 + df1 * b2 + df2 * c2
            d2 = dx * dx + dy * dy + dz * dz
            if d2 < min_d2:
                min_d2 = d2
                best_pair = (i, j)

    if best_pair is None:
        return {"min_distance": None, "pair": None, "skipped": False}
    i, j = best_pair
    el_i = species_per_atom[i] if i < len(species_per_atom) else "?"
    el_j = species_per_atom[j] if j < len(species_per_atom) else "?"
    return {
        "min_distance": round(math.sqrt(min_d2), 4),
        "pair": [i + 1, j + 1],
        "elements": [el_i, el_j],
        "skipped": False,
    }



def _compute_vacuum_gaps(frac_coords: list[list[float]], lat_lengths: list[float]) -> list[float]:
    """Compute maximum periodic gap (in Angstrom) along each lattice axis a, b, c."""
    if not frac_coords:
        return [0.0, 0.0, 0.0]
    gaps: list[float] = []
    for axis in range(3):
        vals = sorted((c[axis] - math.floor(c[axis])) for c in frac_coords)
        if len(vals) == 1:
            max_frac_gap = 1.0
        else:
            diffs = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
            diffs.append((vals[0] + 1.0) - vals[-1])
            max_frac_gap = max(diffs)
        gaps.append(round(max_frac_gap * lat_lengths[axis], 3))
    return gaps


def parse_poscar(path: Path) -> dict[str, Any]:
    """Parse VASP 4 or VASP 5 POSCAR/CONTCAR."""
    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    lines = [ln.rstrip() for ln in raw_lines]
    if len(lines) < 8:
        raise ValueError(f"POSCAR too short ({len(lines)} lines)")

    comment = lines[0].strip()
    scale_tokens = lines[1].split()
    if len(scale_tokens) == 1:
        scale_val = float(scale_tokens[0])
        scale_vec = None
    elif len(scale_tokens) == 3:
        scale_val = 1.0
        scale_vec = [float(x) for x in scale_tokens]
    else:
        raise ValueError(f"Invalid POSCAR scaling line: {lines[1]!r}")

    raw_lat = [[float(x) for x in lines[i].split()[:3]] for i in (2, 3, 4)]
    if scale_vec is not None:
        lat = [[raw_lat[r][c] * scale_vec[c] for c in range(3)] for r in range(3)]
    elif scale_val < 0:
        target_vol = abs(scale_val)
        cur_vol = abs(_mat_det3(raw_lat))
        if cur_vol <= 1e-12:
            raise ValueError("POSCAR lattice has zero volume")
        factor = (target_vol / cur_vol) ** (1.0 / 3.0)
        lat = [[x * factor for x in row] for row in raw_lat]
    else:
        lat = [[x * scale_val for x in row] for row in raw_lat]

    volume = abs(_mat_det3(lat))
    if volume <= 1e-12:
        raise ValueError("POSCAR lattice has zero volume")

    # Line 5 (0-indexed) is either species symbols (VASP 5) or integer counts (VASP 4)
    line5_tokens = lines[5].split()
    try:
        counts = [int(x) for x in line5_tokens]
        vasp_format = 4
        species: list[str] = []
        idx = 6
    except ValueError:
        vasp_format = 5
        species = line5_tokens
        counts = [int(x) for x in lines[6].split()]
        idx = 7

    if vasp_format == 5 and len(species) != len(counts):
        raise ValueError(
            f"POSCAR species count ({len(species)}) != atom counts length ({len(counts)})"
        )

    n_atoms = sum(counts)
    selective = False
    if idx < len(lines) and lines[idx].strip()[:1].lower() == "s":
        selective = True
        idx += 1

    if idx >= len(lines):
        raise ValueError("POSCAR missing coordinate mode line (Direct/Cartesian)")

    coord_mode_char = lines[idx].strip()[:1].lower()
    is_direct = coord_mode_char == "d"
    is_cart = coord_mode_char in ("c", "k")
    if not (is_direct or is_cart):
        raise ValueError(f"Unrecognized POSCAR coordinate mode: {lines[idx]!r}")
    idx += 1

    lat_inv = _mat_inv3(lat)
    frac_coords: list[list[float]] = []
    for k in range(n_atoms):
        if idx + k >= len(lines) or not lines[idx + k].strip():
            raise ValueError(f"POSCAR truncated: expected {n_atoms} atoms, found {k}")
        parts = lines[idx + k].split()
        vec = [float(parts[0]), float(parts[1]), float(parts[2])]
        if is_direct:
            frac_coords.append(vec)
        else:
            # In VASP Cartesian mode, positive scale factor multiplies coordinates too
            if scale_vec is not None:
                cvec = [vec[c] * scale_vec[c] for c in range(3)]
            elif scale_val > 0:
                cvec = [v * scale_val for v in vec]
            else:
                cur_vol = abs(_mat_det3(raw_lat))
                factor = (abs(scale_val) / cur_vol) ** (1.0 / 3.0)
                cvec = [v * factor for v in vec]
            assert lat_inv is not None
            frac_coords.append(_cart_to_frac(cvec, lat_inv))

    species_per_atom: list[str] = []
    for s_idx, cnt in enumerate(counts):
        el = canonical_element(species[s_idx]) if s_idx < len(species) else f"S{s_idx+1}"
        species_per_atom.extend([el] * cnt)

    min_dist_info = _min_periodic_distance(frac_coords, lat, species_per_atom)
    lat_lengths = [round(math.sqrt(sum(x * x for x in row)), 4) for row in lat]
    vacuum_gaps = _compute_vacuum_gaps(frac_coords, lat_lengths)

    return {
        "path": str(path),
        "comment": comment,
        "vasp_format": vasp_format,
        "species": species,
        "canonical_species": [canonical_element(s) for s in species],
        "counts": counts,
        "n_species": len(counts),
        "n_atoms": n_atoms,
        "selective_dynamics": selective,
        "coord_mode": "Direct" if is_direct else "Cartesian",
        "volume": round(volume, 4),
        "det_sign": 1 if _mat_det3(lat) > 0 else -1,
        "lattice": lat,
        "lattice_lengths": lat_lengths,
        "vacuum_gaps": vacuum_gaps,
        "min_distance_info": min_dist_info,
    }


def parse_potcar(path: Path) -> dict[str, Any]:
    """Parse POTCAR datasets, validating headers (detecting TITEL=-prefixed corruption)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    datasets: list[dict[str, Any]] = []
    corrupted_segments: list[dict[str, Any]] = []

    # Split into segments by 'End of Dataset'
    segments: list[list[str]] = []
    current: list[str] = []
    eod_count = 0
    for ln in lines:
        current.append(ln)
        if "End of Dataset" in ln:
            eod_count += 1
            segments.append(current)
            current = []
    # Check if there is trailing non-whitespace content without End of Dataset
    trailing_nonempty = [ln for ln in current if ln.strip()]

    titel_count = 0
    for seg_idx, seg in enumerate(segments):
        first_nonempty = next((ln.strip() for ln in seg if ln.strip()), "")
        titel_line = None
        zval = None
        enmax = None
        enmin = None

        for ln in seg:
            s = ln.strip()
            if s.startswith("TITEL") and "=" in s and titel_line is None:
                titel_line = s.split("=", 1)[1].strip()
                titel_count += 1
            elif "ZVAL" in s and zval is None:
                m = re.search(r"ZVAL\s*=\s*([-+]?[0-9]*\.?[0-9]+(?:[Ee][-+]?[0-9]+)?)", s)
                if m:
                    zval = float(m.group(1))
            elif "ENMAX" in s and enmax is None:
                m_max = re.search(r"ENMAX\s*=\s*([-+]?[0-9]*\.?[0-9]+(?:[Ee][-+]?[0-9]+)?)", s)
                if m_max:
                    enmax = float(m_max.group(1))
                m_min = re.search(r"ENMIN\s*=\s*([-+]?[0-9]*\.?[0-9]+(?:[Ee][-+]?[0-9]+)?)", s)
                if m_min:
                    enmin = float(m_min.group(1))

        # Check for TITEL=-prefixed corruption (missing PAW_PBE/PAW_GGA/PAW/US header before TITEL =)
        if first_nonempty.startswith("TITEL") or not re.match(
            r"^(PAW_PBE|PAW_GGA|PAW|US|LDA)\b", first_nonempty
        ):
            corrupted_segments.append(
                {
                    "segment_index": seg_idx,
                    "first_line": first_nonempty[:80],
                    "reason": "segment does not start with valid POTCAR header (e.g. PAW_PBE ...)",
                }
            )

        # Extract element from TITEL (e.g., "PAW_PBE Si 05Jan2001" -> "Si") or first line
        raw_symbol = ""
        src = titel_line or first_nonempty
        parts = src.split()
        if len(parts) >= 2:
            raw_symbol = parts[1]
        elif parts:
            raw_symbol = parts[0]

        datasets.append(
            {
                "index": seg_idx,
                "header": first_nonempty,
                "titel": titel_line,
                "raw_symbol": raw_symbol,
                "element": canonical_element(raw_symbol),
                "zval": zval,
                "enmax": enmax,
                "enmin": enmin,
            }
        )

    return {
        "path": str(path),
        "n_datasets": len(datasets),
        "eod_count": eod_count,
        "titel_count": titel_count,
        "has_trailing_truncated_data": len(trailing_nonempty) > 0,
        "corrupted_segments": corrupted_segments,
        "datasets": datasets,
        "elements": [d["element"] for d in datasets],
        "max_enmax": max((d["enmax"] for d in datasets if d["enmax"] is not None), default=None),
    }


def parse_kpoints(path: Path) -> dict[str, Any]:
    """Parse VASP KPOINTS (Automatic/Gamma/Monkhorst-Pack, Explicit, Line-mode)."""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()]
    nonempty = [ln for ln in lines if ln]
    if len(nonempty) < 3:
        raise ValueError(f"KPOINTS too short ({len(nonempty)} non-empty lines)")

    comment = nonempty[0]
    try:
        n_kpts = int(nonempty[1].split()[0])
    except ValueError as exc:
        raise ValueError(f"Invalid KPOINTS line 2: {nonempty[1]!r}") from exc

    mode_line = nonempty[2]
    mode_char = mode_line[:1].lower()

    if n_kpts == 0:
        if mode_char in ("g", "m"):
            mesh_tokens = nonempty[3].split()[:3] if len(nonempty) > 3 else []
            mesh = [int(x) for x in mesh_tokens]
            if len(mesh) != 3:
                raise ValueError(f"Invalid KPOINTS mesh line: {nonempty[3] if len(nonempty)>3 else ''!r}")
            total_mesh = mesh[0] * mesh[1] * mesh[2]
            is_gamma_only = mesh == [1, 1, 1]
            return {
                "path": str(path),
                "comment": comment,
                "mode": "Gamma" if mode_char == "g" else "Monkhorst-Pack",
                "mesh": mesh,
                "n_kpoints_est": total_mesh,
                "is_gamma_only": is_gamma_only,
            }
        if mode_char == "a":
            rk_len = float(nonempty[3].split()[0]) if len(nonempty) > 3 else 0.0
            return {
                "path": str(path),
                "comment": comment,
                "mode": "Auto",
                "mesh": None,
                "rk_length": rk_len,
                "n_kpoints_est": None,
                "is_gamma_only": rk_len <= 1.0,
            }
    if mode_char == "l":
        return {
            "path": str(path),
            "comment": comment,
            "mode": "Line-mode",
            "mesh": None,
            "n_kpoints_est": n_kpts,
            "is_gamma_only": False,
        }

    # Explicit k-points list
    explicit_pts: list[list[float]] = []
    for ln in nonempty[3 : 3 + n_kpts]:
        parts = ln.split()
        if len(parts) >= 3:
            try:
                explicit_pts.append([float(parts[0]), float(parts[1]), float(parts[2])])
            except ValueError:
                break
    is_gamma_only = (
        n_kpts == 1
        and len(explicit_pts) == 1
        and all(abs(c) < 1e-8 for c in explicit_pts[0])
    )
    return {
        "path": str(path),
        "comment": comment,
        "mode": "Explicit",
        "mesh": None,
        "n_kpoints_est": n_kpts,
        "is_gamma_only": is_gamma_only,
    }


def parse_outcar(path: Path) -> dict[str, Any]:
    """Parse key echo headers, convergence telemetry, and fatal errors from OUTCAR (fast head+tail for large files)."""
    size = path.stat().st_size
    if size <= 1_500_000:
        text = path.read_text(encoding="utf-8", errors="replace")
    else:
        with path.open("rb") as fh:
            head = fh.read(96_000)
            fh.seek(max(0, size - 256_000))
            tail = fh.read(256_000)
        text = head.decode("utf-8", errors="replace") + "\n" + tail.decode("utf-8", errors="replace")
    lines = text.splitlines()

    potcar_echo: list[str] = []
    titel_echo: list[str] = []
    nelect: float | None = None
    encut: float | None = None
    ispin: int | None = None
    lsorbit: bool | None = None
    lnoncollinear: bool | None = None
    ldau: bool | None = None
    isym: int | None = None
    lhfcalc: bool | None = None
    nsw: int | None = None
    ibrion: int | None = None
    nelm: int | None = None
    nions: int | None = None
    nkpts: int | None = None
    vasp_version: str | None = None

    totens: list[float] = []
    e0s: list[float] = []
    fatal_errors: list[str] = []
    warnings: list[str] = []
    reached_ionic_acc = False
    completed_cleanly = False
    dry_run_completed = False
    ediff_aborts = 0
    nelm_hits = 0

    fatal_patterns = [
        ("IERR=5", re.compile(r"IERR\s*=\s*5|Error reading item .* from file INCAR", re.I)),
        ("VERY_BAD_NEWS", re.compile(r"VERY BAD NEWS! internal error", re.I)),
        ("ZBRENT_FATAL", re.compile(r"ZBRENT:\s*fatal error", re.I)),
        ("EDDDAV_ERROR", re.compile(r"Error EDDDAV:", re.I)),
        ("TETRAHEDRON_ERROR", re.compile(r"tetrahedron method fails|k-points .* less than 4", re.I)),
        ("ISPIN_SOC_STOP", re.compile(r"ISPIN\s*=\s*2.*LNONCOLLINEAR|non-collinear.*ISPIN", re.I)),
        ("POTCAR_ERROR", re.compile(r"POTCAR.*incompatible|Error reading.*POTCAR", re.I)),
    ]

    for ln in lines:
        s = ln.strip()
        if vasp_version is None and s.startswith("vasp."):
            vasp_version = s.split()[0]

        if s.startswith("POTCAR:") and len(potcar_echo) < 64:
            val = s.split(":", 1)[1].strip()
            potcar_echo.append(val)
        elif s.startswith("TITEL") and "=" in s:
            titel_echo.append(s.split("=", 1)[1].strip())
        elif nelect is None and "NELECT =" in s:
            m = _RE_NELECT.search(s)
            if m:
                nelect = float(m.group(1))
        elif encut is None and "ENCUT  =" in s:
            m = _RE_ENCUT.search(s)
            if m:
                encut = float(m.group(1))
        elif ispin is None and "ISPIN  =" in s:
            m = _RE_ISPIN.search(s)
            if m:
                ispin = int(m.group(1))
        elif lsorbit is None and "LSORBIT =" in s:
            m = _RE_LSORBIT.search(s)
            if m:
                lsorbit = m.group(1).upper() == "T"
        elif lnoncollinear is None and "LNONCOLLINEAR =" in s:
            m = _RE_LNONCOLLINEAR.search(s)
            if m:
                lnoncollinear = m.group(1).upper() == "T"
        elif ldau is None and "LDAU   =" in s:
            m = _RE_LDAU.search(s)
            if m:
                ldau = m.group(1).upper() == "T"
        elif isym is None and "ISYM   =" in s:
            m = _RE_ISYM.search(s)
            if m:
                isym = int(m.group(1))
        elif lhfcalc is None and "LHFCALC =" in s:
            m = _RE_LHFCALC.search(s)
            if m:
                lhfcalc = m.group(1).upper() == "T"
        elif nsw is None and "NSW    =" in s:
            m = _RE_NSW.search(s)
            if m:
                nsw = int(m.group(1))
        elif ibrion is None and "IBRION =" in s:
            m = _RE_IBRION.search(s)
            if m:
                ibrion = int(m.group(1))
        elif nelm is None and "NELM   =" in s:
            m = _RE_NELM.search(s)
            if m:
                nelm = int(m.group(1))
        elif nions is None and "NIONS =" in s:
            m = _RE_NIONS.search(s)
            if m:
                nions = int(m.group(1))
        elif nkpts is None and "NKPTS =" in s:
            m = _RE_NKPTS.search(s)
            if m:
                nkpts = int(m.group(1))

        if "free  energy   TOTEN  =" in ln:
            m = _RE_TOTEN.search(ln)
            if m:
                totens.append(float(m.group(1)))
        elif "energy(sigma->0) =" in ln:
            m = _RE_E0.search(ln)
            if m:
                e0s.append(float(m.group(1)))
        elif "reached required accuracy" in ln:
            reached_ionic_acc = True
        elif "General timing and accounting informations" in ln:
            completed_cleanly = True
        elif "Dry run completed, exiting VASP" in ln:
            dry_run_completed = True
        elif "aborting loop because EDIFF is reached" in ln:
            ediff_aborts += 1
        elif "aborting loop EDIFF was not reached" in ln:
            nelm_hits += 1

        for label, pat in fatal_patterns:
            if pat.search(ln):
                if label not in fatal_errors:
                    fatal_errors.append(label)

        if "WARNING: Sub-Space-Matrix is not hermitian" in ln and "SUBSPACE_NOT_HERMITIAN" not in warnings:
            warnings.append("SUBSPACE_NOT_HERMITIAN")
        if "BRMIX: very serious problems" in ln and "BRMIX_SERIOUS" not in warnings:
            warnings.append("BRMIX_SERIOUS")

    # VASP prints POTCAR: twice (first pass header summary + second pass per dataset)
    if len(potcar_echo) >= 2 and len(potcar_echo) % 2 == 0:
        half = len(potcar_echo) // 2
        if potcar_echo[:half] == potcar_echo[half:]:
            potcar_echo = potcar_echo[:half]

    final_toten = totens[-1] if totens else None
    final_e0 = e0s[-1] if e0s else None
    toten_per_atom = (
        round(final_toten / nions, 4)
        if final_toten is not None and nions and nions > 0
        else None
    )

    return {
        "path": str(path),
        "vasp_version": vasp_version,
        "potcar_echo": potcar_echo,
        "titel_echo": titel_echo,
        "nelect": nelect,
        "encut": encut,
        "ispin": ispin,
        "lsorbit": lsorbit,
        "lnoncollinear": lnoncollinear,
        "ldau": ldau,
        "isym": isym,
        "lhfcalc": lhfcalc,
        "nsw": nsw,
        "ibrion": ibrion,
        "nelm": nelm,
        "nions": nions,
        "nkpts": nkpts,
        "ionic_steps": len(totens),
        "final_toten": final_toten,
        "final_e0": final_e0,
        "toten_per_atom": toten_per_atom,
        "reached_ionic_accuracy": reached_ionic_acc,
        "completed_cleanly": completed_cleanly,
        "dry_run_completed": dry_run_completed,
        "ediff_aborts": ediff_aborts,
        "nelm_hits": nelm_hits,
        "fatal_errors": fatal_errors,
        "outcar_warnings": warnings,
    }


def parse_vasprun_params(path: Path) -> dict[str, Any]:
    """Parse <incar> and <parameters> from vasprun.xml (supports truncated --dry-run files)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    m_inc = re.search(r"<incar>.*?</incar>", text, re.S)
    m_par = re.search(r"<parameters>.*?</parameters>", text, re.S)

    incar_map: dict[str, dict[str, str]] = {}
    params_map: dict[str, dict[str, str]] = {}

    if m_inc:
        inc_root = ET.fromstring(m_inc.group(0))
        for el in inc_root:
            if el.tag in ("i", "v") and "name" in el.attrib:
                name = el.attrib["name"].strip().upper()
                incar_map[name] = {
                    "type": el.attrib.get("type", "float"),
                    "kind": el.tag,
                    "raw": (el.text or "").strip(),
                }

    if m_par:
        par_root = ET.fromstring(m_par.group(0))
        for el in par_root.iter():
            if el.tag in ("i", "v") and "name" in el.attrib:
                name = el.attrib["name"].strip().upper()
                params_map[name] = {
                    "type": el.attrib.get("type", "float"),
                    "kind": el.tag,
                    "raw": (el.text or "").strip(),
                }

    return {
        "path": str(path),
        "has_incar": bool(m_inc),
        "has_parameters": bool(m_par),
        "incar": incar_map,
        "parameters": params_map,
    }
