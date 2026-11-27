#!/usr/bin/env python3
"""Build the durable bake-off corpus: INCAR->OpenMX conversions, labels, states.

v2 (2026-11-27): the judge states now come from the production module
``omx_tools.judge.states`` — the corpus exercises exactly the code that the
adapter will run. Functional and DFT+U are choice questions:

* VASP GGA=PS is PBEsol; OpenMX scf.XcType offers only LDA|LSDA-CA|LSDA-PW|
  GGA-PBE, so PBEsol has no equivalent (a silent PS->PBE conversion is a real
  mismatch, not a formatting detail).
* VASP LDAUTYPE=2 is Dudarev = OpenMX scf.DFTU.Type 1, effective U = LDAUU-LDAUJ.

Writes corpus_v2.jsonl; the 2026-11-27 corpus_bakeoff.jsonl stays frozen.

Run with a python that has pymatgen:
  python scripts/judge/build_corpus.py 200     (JUDGE_WORK defaults to ~/clef-work)
"""
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from omx_tools.judge.states import (  # noqa: E402
    KB_EV_PER_K, build_questions, parse_magmom_spec,
)
from omx_tools.parsers.openmx import parse_dat  # noqa: E402
from omx_tools.parsers.vasp import parse_incar  # noqa: E402

BASE = Path(os.environ.get("JUDGE_WORK", Path.home() / "clef-work"))
WORK = BASE / "work"
WORK.mkdir(parents=True, exist_ok=True)


def labels_and_states(incar_path, dat_path):
    """Labels = doc-derived reference verdicts; states = askable question states."""
    inc = parse_incar(incar_path)
    dat_text = Path(dat_path).read_text()
    dat = parse_dat(dat_path)
    labels, states = {}, {}
    for q in build_questions(inc, dat_text, dat):
        if q.reference is not None:
            labels[q.name] = bool(q.reference)
        if q.rubric is not None and q.askable:
            states[q.name] = q.state
    # NELM stays a noul presence label (not part of the choice protocol).
    if inc.get("NELM") is not None:
        mi = dat.get("scf_maxiter")
        labels["nelm_preserved"] = mi is not None and abs(float(mi) - float(inc["NELM"])) < 1e-9
    return labels, states


def mutate(t, kind, meta):
    if kind == "functional":
        # A different but *valid* OpenMX XcType: forces a categorical mismatch.
        return re.sub(r"(scf\.XcType\s+)GGA-PBE", r"\1LDA", t, count=1)
    if kind == "spin":
        if re.search(r"scf\.SpinPolarization\s+On", t):
            return re.sub(r"(scf\.SpinPolarization\s+)On", r"\1Off", t, count=1)
        return re.sub(r"(scf\.SpinPolarization\s+)Off", r"\1On", t, count=1)
    if kind == "magmom":
        targets = parse_magmom_spec(meta["MAGMOM"])
        m = re.search(r"(<Atoms\.SpeciesAndCoordinates[^\n]*\n)(.*?)(\n\s*Atoms\.SpeciesAndCoordinates>)", t, re.S)
        if not m or targets is None:
            return t

        def fix(block):
            lines = []
            for line in block.splitlines():
                f = line.split()
                if len(f) >= 5 and f[0].isdigit():
                    i = int(f[0]) - 1
                    if 0 <= i < len(targets):
                        v = targets[i]
                        up, dn = (4 + v) / 2, (4 - v) / 2
                        while len(f) < 7:
                            f.append("0.0")
                        f[5], f[6] = f"{up:.1f}", f"{dn:.1f}"
                        line = "    " + "  ".join(f[:7])
                lines.append(line)
            return "\n".join(lines)

        # Replace only the matched coordinate block; keep the rest of the file.
        return t[:m.start()] + m.group(1) + fix(m.group(2)) + m.group(3) + t[m.end():]
    if kind == "ldau":
        # Documented OpenMX representation (openmx.db §40.1.1): scf.Hubbard.U on,
        # scf.DFTU.Type 1 (Dudarev, matching VASP LDAUTYPE=2), U in eV per orbital.
        # Anchor on scf.XcType: the converter omits scf.SpinPolarization for ISPIN=1.
        u = float(meta.get("LDAUU", 4.0))
        block = ("scf.Hubbard.U     on\n"
                 "scf.DFTU.Type     1\n"
                 "<Hubbard.U.values\n"
                 f"Si  1s 0.0  2s 0.0  1p 0.0  2p 0.0  1d {u:.1f}\n"
                 "Hubbard.U.values>\n")
        return re.sub(r"(^scf\.XcType.*$)", lambda mm: mm.group(1) + "\n" + block,
                      t, count=1, flags=re.M)
    if kind == "sigma":
        val = f"{float(meta['SIGMA']) / KB_EV_PER_K:.6f}"
        if re.search(r"^scf\.ElectronicTemperature", t, re.M):
            return re.sub(r"(scf\.ElectronicTemperature\s+)\S+", r"\g<1>" + val, t, count=1, flags=re.M)
        return t + f"\nscf.ElectronicTemperature     {val}\n"
    if kind == "ediff":
        m = re.search(r"scf\.criterion\s+(\S+)", t)
        if not m:
            return t
        return t.replace(m.group(1), f"{float(m.group(1)) * 10:.10e}", 1)
    if kind == "nelm":
        return re.sub(r"(scf\.maxIter\s+)\S+", r"\g<1>50", t, count=1)
    return t


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    random.seed(42)
    env = dict(os.environ, OPENMX_DFT_DATA_PATH="/mnt/shared/DFT_DATA19",
               PYTHONPATH=REPO)
    poscar = WORK / "POSCAR"
    poscar.write_text("Si2\n1.0\n5.43 0.0 0.0\n0.0 5.43 0.0\n0.0 0.0 5.43\n2\nDirect\n0.0 0.0 0.0\n0.25 0.25 0.25\n")
    rows = []
    for i in range(n):
        lines = [f"SYSTEM = bake {i}", "ENCUT = 350", "NSW = 0", "IBRION = -1", "ISMEAR = 0"]
        meta = {}
        gga = random.choice(["PE", "PE", "PE", "PS", None])
        if gga:
            lines.append(f"GGA = {gga}")
            meta["GGA"] = gga
        ispin = random.choice([1, 2, 2])
        lines.append(f"ISPIN = {ispin}")
        meta["ISPIN"] = ispin
        if ispin == 2:
            mag = random.choice(["2*4.0", "2*2.0", "2*0.0", "2*-3.0"])
            lines.append(f"MAGMOM = {mag}")
            meta["MAGMOM"] = mag
        if random.random() < 0.35:
            lines += ["LDAU = T", "LDAUTYPE = 2", "LDAUL = 2", "LDAUU = 4.0", "LDAUJ = 0.0"]
            meta["LDAU"] = True
            meta["LDAUU"] = 4.0
            meta["LDAUJ"] = 0.0
        if random.random() < 0.6:
            sigma = random.choice([0.05, 0.1, 0.2])
            lines.append(f"SIGMA = {sigma}")
            meta["SIGMA"] = sigma
        if random.random() < 0.6:
            ediff = random.choice([1e-6, 1e-5, 1e-4])
            lines.append(f"EDIFF = {ediff:.1E}")
            meta["EDIFF"] = ediff
        if random.random() < 0.4:
            nelm = random.choice([60, 100, 200])
            lines.append(f"NELM = {nelm}")
            meta["NELM"] = nelm
        incar = WORK / f"INCAR_{i}"
        incar.write_text("\n".join(lines) + "\n")
        dat = WORK / f"out_{i}.dat"
        subprocess.run([sys.executable, "-m", "omx_tools.vasp2omx", str(incar), str(poscar), "-o", str(dat)],
                       env=env, capture_output=True, text=True)
        if not dat.exists():
            continue
        labs, sts = labels_and_states(incar, dat)
        rows.append({"id": i, "incar": str(incar), "dat": str(dat), "labels": labs, "states": sts})
        # paired mutations: every applicable kind, so each question's positives
        # are not starved by the random single-kind draw
        applicable = [k for k in ("functional", "spin", "magmom", "ldau", "sigma", "ediff", "nelm")
                      if (k in ("functional", "spin") or meta.get(k.upper()) is not None)]
        for kind in applicable:
            raw = dat.read_text()
            mut = mutate(raw, kind, meta)
            # Guard against destructive mutations (a truncated .dat must never
            # become a "record"): require the core keys to survive.
            if mut != raw and "scf.XcType" in mut and len(mut) >= 0.8 * len(raw):
                mp = WORK / f"out_{i}_{kind}.dat"
                mp.write_text(mut)
                mlabs, msts = labels_and_states(incar, mp)
                rows.append({"id": f"{i}_{kind}", "incar": str(incar), "dat": str(mp),
                             "labels": mlabs, "states": msts})
            elif mut != raw:
                print(f"SKIP destructive {kind} mutation for record {i}", flush=True)
        if (i + 1) % 25 == 0:
            print(f"built {i+1}/{n} (records {len(rows)})", flush=True)
    out = BASE / "corpus_v2.jsonl"
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"done: {len(rows)} records -> {out}")


if __name__ == "__main__":
    main()
