"""Public VASP INCAR tag vocabulary with optional local truth overlay.

`vasp_guard` never ships commercial VASP source-derived data. If the
`VASP_TRUTH_JSON` environment variable points to a locally mounted truth file
containing `all_tags`, that local vocabulary is used; otherwise we degrade to
the public VASP Wiki tag index shipped in `vasp_query/data/` (or a small
built-in public tag set).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

TRUTH_ENV_VAR = "VASP_TRUTH_JSON"
_TAG_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")

# Minimal public VASP Wiki vocabulary used only when vasp_query/data is absent.
_BUILTIN_PUBLIC_TAGS: frozenset[str] = frozenset(
    {
        "ADDGRID",
        "AEXX",
        "AGGAC",
        "AGGAX",
        "ALDAC",
        "ALDAX",
        "ALGO",
        "AMIX",
        "AMIX_MAG",
        "BMIX",
        "BMIX_MAG",
        "CSHIFT",
        "DIPOL",
        "EDIFF",
        "EDIFFG",
        "EFERMI",
        "ENCUT",
        "ENMAX",
        "FDSTEP",
        "GGA",
        "HFSCREEN",
        "IBRION",
        "ICHARG",
        "ICHAIN",
        "IDIPOL",
        "IMAGES",
        "INVCURV",
        "IOPT",
        "ISIF",
        "ISMEAR",
        "ISPIN",
        "ISYM",
        "IVDW",
        "KBLOCK",
        "KGAMMA",
        "KPAR",
        "KSPACING",
        "LASPH",
        "LAUTOSCALE",
        "LCHARG",
        "LCLIMB",
        "LCALCEPS",
        "LCALCPOL",
        "LDAU",
        "LDAUJ",
        "LDAUL",
        "LDAUPRINT",
        "LDAUTYPE",
        "LDAUU",
        "LDIPOL",
        "LDMATRIX",
        "LELF",
        "LEPSILON",
        "LGLOBAL",
        "LHFCALC",
        "LHYPERFINE",
        "LLINEOPT",
        "LMAXMIX",
        "LMAXTAU",
        "LMONO",
        "LNONCOLLINEAR",
        "LOPTICS",
        "LORBIT",
        "LORBMOM",
        "LORBITALREAL",
        "LPEAD",
        "LPLANE",
        "LREAL",
        "LSCAAWARE",
        "LSCALAPACK",
        "LSCALU",
        "LSORBIT",
        "LSPIRAL",
        "LSUBROT",
        "LUSE_VDW",
        "LVHAR",
        "LVTOT",
        "LWAVE",
        "LZEROZ",
        "MAGMOM",
        "MAXMOVE",
        "MDALGO",
        "METAGGA",
        "NBLOCK",
        "NBANDS",
        "NCORE",
        "NELM",
        "NELMDL",
        "NELMIN",
        "NELECT",
        "NFREE",
        "NPAR",
        "NSIM",
        "NSW",
        "NUPDOWN",
        "NWRITE",
        "POTIM",
        "PREC",
        "PRECFOCK",
        "ROPT",
        "SAXIS",
        "SIGMA",
        "SMASS",
        "SPRING",
        "STOP_ON_ERROR",
        "SYMPREC",
        "SYSTEM",
        "TIME",
        "TIMESTEP",
        "VDW_A1",
        "VDW_A2",
        "VDW_C6",
        "VDW_R0",
        "VDW_S6",
        "VDW_S8",
        "VDW_SR",
    }
)


def truth_json_path() -> Path | None:
    """Return the local VASP_TRUTH_JSON path when mounted, else None."""
    raw = os.environ.get(TRUTH_ENV_VAR, "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    return path if path.is_file() else None


def load_truth_tags() -> set[str] | None:
    """Load `all_tags` from a locally mounted VASP_TRUTH_JSON file, if present."""
    path = truth_json_path()
    if path is None:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    all_tags = data.get("all_tags") if isinstance(data, dict) else None
    if not isinstance(all_tags, list):
        return None
    tags = {str(tag).strip().upper() for tag in all_tags if str(tag).strip()}
    return tags or None


def _load_public_wiki_tags() -> set[str]:
    data_dir = Path(__file__).resolve().parent.parent / "vasp_query" / "data"
    index_path = data_dir / "tag_index.json"
    if index_path.is_file():
        try:
            payload = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = None
        data = payload.get("data") if isinstance(payload, dict) else None
        if isinstance(data, dict):
            tags = {
                key.strip().upper()
                for key in data
                if _TAG_RE.match(key.strip().upper())
            }
            if tags:
                return tags

    meta_path = data_dir / "tag_meta.json"
    if meta_path.is_file():
        try:
            entries = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            entries = None
        if isinstance(entries, list):
            tags = set()
            for entry in entries:
                if isinstance(entry, dict):
                    title = str(entry.get("title", "")).strip().upper()
                    if _TAG_RE.match(title):
                        tags.add(title)
            if tags:
                return tags

    return set(_BUILTIN_PUBLIC_TAGS)


def load_valid_incar_tags() -> set[str]:
    """Return local truth tags if mounted, else the public VASP Wiki vocabulary."""
    truth = load_truth_tags()
    if truth:
        return truth
    return _load_public_wiki_tags()


def tag_vocab_source() -> str:
    """Return which vocabulary source is active (`local_truth` or `public_wiki`)."""
    return "local_truth" if truth_json_path() is not None else "public_wiki"
