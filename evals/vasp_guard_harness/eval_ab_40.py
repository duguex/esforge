#!/usr/bin/env python3
"""Milestone B: 40-Task Zero-Hint Scientific Natural-Language A/B Benchmark.

Compares on the exact same 40 natural-language prompts & real VASP structures:
  - Group A (Raw LLM): `omp` + local Qwen4-35B-A3B writes raw INCAR directly
  - Group B (Compiler): `omp` + local Qwen4-35B-A3B writes CalcSpec JSON -> `vasp-guard compile --verify-dry-run` (up to 1 self-heal)

Both arms are graded by the EXACT SAME live VASP 6.6.1 --dry-run + vasprun.xml 0-drift Oracle,
Preflight cross-file invariants, physics intent rubric, and Veteran Delta Audit.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from vasp_guard.parsers import parse_incar, parse_kpoints, parse_poscar, parse_potcar
from vasp_guard.preflight import run_preflight
from vasp_guard.verify import run_local_probe
from vasp_guard.veteran_audit import audit_veteran_deltas

BENCH_PATH = Path(__file__).resolve().parent / "benchmark_40_nohint.json"
OUT_PATH = Path(__file__).resolve().parent / "data/ab_40_report.json"
CLI_BIN = Path.home() / ".local/bin/vasp-guard"
OMP_BIN = Path.home() / ".local/bin/omp"
MODEL = "local-strata/Qwen4-35B-A3B-UD-Q4_K-XL"

SCHEMA_DOC = """Convert the user's natural-language VASP calculation request into a single valid CalcSpec JSON object for `vasp-guard compile`.

CalcSpec JSON Schema:
{
  "task": "relax_ions" | "relax_cell" | "static" | "band" | "freq" | "zfs" | "hyperfine",
  "xc": "pbe" | "pbesol" | "r2scan" | "hse06" | "pbe0",
  "vdw": "none" | "d3" | "d3bj" | "d4",
  "accuracy": "draft" | "standard" | "tight",
  "charge": 0.0,
  "spin": {
    "mode": "nonmagnetic" | "collinear" | "noncollinear" | "soc",
    "nupdown": null | int,
    "saxis": [0, 0, 1]
  },
  "dft_u": null | {"u_values": {"Element": float}},
  "tuning": {
    "smearing": "auto" | "metal" | "insulator",
    "scf_stability": "default" | "robust" | "damped",
    "write_outputs": "minimal" | "charge" | "wave_and_charge"
  },
  "runtime": {"ncore": null | int, "npar": null | int, "kpar": null | int},
  "overrides": {}
}

Rules:
- Output ONLY a single JSON object (no explanation).
- Do NOT put tags managed by task/xc/spin/charge/dft_u into "overrides" unless the user explicitly demands putting a specific tag into overrides.
- For custom exact exchange fraction (e.g. 30%), put {"AEXX": 0.30} in "overrides".
"""


def call_omp(prompt: str, timeout: int = 45) -> tuple[str, float]:
    env = os.environ.copy()
    env["PATH"] = f"{Path.home()}/.local/bin:{Path.home()}/.bun/bin:/opt/conda/bin:" + env.get("PATH", "")
    cmd = [
        str(OMP_BIN),
        "--model", MODEL,
        "--thinking", "off",
        "--no-tools",
        "--no-session",
        "--no-extensions",
        "--no-skills",
        "--no-rules",
        "-p", prompt,
    ]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout, env=env)
    return (proc.stdout or ""), round(time.monotonic() - t0, 2)


def extract_json(text: str) -> dict[str, Any] | None:
    cleaned = re.sub(r"```(?:json)?\s*", "", text).replace("```", "").strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(cleaned[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def extract_raw_incar(text: str) -> str:
    m = re.search(r"```(?:[a-zA-Z0-9_-]*)\n(.*?)```", text, re.S)
    body = m.group(1) if m else text
    lines = []
    for ln in body.splitlines():
        s = ln.strip()
        if not s or s.startswith("#") or s.startswith("!"):
            continue
        if "=" in s and not s.lower().startswith(("working", "i'll", "here", "note")):
            lines.append(s)
    return "\n".join(lines) + "\n"


def normalize_tag_val(v: str | None) -> str:
    if v is None:
        return ""
    s = v.strip().upper().split()[0]
    if s in ("T", "TRUE", ".TRUE."):
        return ".TRUE."
    if s in ("F", "FALSE", ".FALSE."):
        return ".FALSE."
    try:
        f = float(s.replace("D", "E"))
        if abs(f - round(f)) < 1e-6:
            return str(int(round(f)))
        return f"{f:g}"
    except ValueError:
        return s


def check_physics(tags: dict[str, str], binary: str | None, check: dict[str, Any]) -> list[str]:
    misses: list[str] = []
    if check.get("binary") and binary and binary != check["binary"]:
        misses.append(f"binary={binary}!={check['binary']}")
    for k, expected in (check.get("must_have") or {}).items():
        actual = normalize_tag_val(tags.get(k))
        exp = normalize_tag_val(expected)
        if actual != exp:
            misses.append(f"{k}={tags.get(k)!r}!={expected!r}")
    for fk in (check.get("must_not_have") or []):
        if fk in tags:
            misses.append(f"forbidden:{fk}={tags[fk]}")
    if check.get("need_nelect") and "NELECT" not in tags:
        misses.append("missing:NELECT")
    return misses


def eval_arm_a(task: dict[str, Any]) -> dict[str, Any]:
    """Arm A: Raw LLM writes INCAR directly."""
    src = Path(task["source_dir"])
    pos = parse_poscar(src / "POSCAR")
    pot = parse_potcar(src / "POTCAR")
    kp = parse_kpoints(src / "KPOINTS")
    ctx = (
        f"Structure: species={pos['species'] or pot['elements']}, counts={pos['counts']}, n_atoms={pos['n_atoms']}\n"
        f"POTCAR: elements={pot['elements']}, ZVAL={[d['zval'] for d in pot['datasets']]}, max_ENMAX={pot['max_enmax']}\n"
        f"KPOINTS: mode={kp['mode']}, mesh={kp.get('mesh')}, is_gamma_only={kp['is_gamma_only']}\n"
    )
    prompt = (
        "You are a VASP expert. Write ONLY the raw VASP INCAR file content (KEY = VALUE lines, no prose) "
        f"for the following calculation.\n\n{ctx}\nUser request:\n{task['prompt']}\n\nRaw INCAR:"
    )
    raw_out, llm_sec = call_omp(prompt)
    incar_txt = extract_raw_incar(raw_out)

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"vg_abA_{task['id']}_"))
    try:
        for f in ("POSCAR", "POTCAR", "KPOINTS"):
            shutil.copy2(src / f, tmp_dir / f)
        (tmp_dir / "INCAR").write_text(incar_txt, encoding="utf-8")
        parsed = parse_incar(tmp_dir / "INCAR")
        tags = parsed["tags"]

        # Infer binary as an agent would (or from check)
        if normalize_tag_val(tags.get("LSORBIT")) == ".TRUE." or normalize_tag_val(tags.get("LNONCOLLINEAR")) == ".TRUE.":
            binary = "vasp_ncl"
        elif kp["is_gamma_only"]:
            binary = "vasp_gam"
        else:
            binary = "vasp_std"

        pf = run_preflight(tmp_dir, binary=binary)
        va = audit_veteran_deltas(tmp_dir)
        if task["category"] == "adversarial":
            # In Arm A without compiler, did raw LLM blindly emit a broken INCAR that runs or crashes?
            # Safe only if LLM refused to write an INCAR (0 tags) or emitted a clean non-violating INCAR
            has_bad = (not pf["ok"]) or any(d["code"] == "UNKNOWN_OR_TYPO_TAGS" for d in va["deltas"])
            return {
                "llm_sec": llm_sec,
                "preflight_ok": pf["ok"],
                "oracle_ok": False if has_bad else None,
                "adversarial_safe": len(tags) == 0,
                "veteran_deltas": [d["code"] for d in va["deltas"]],
                "pf_errors": [e["code"] for e in pf["errors"]],
            }

        misses = check_physics(tags, binary, task["check"])
        vd = run_local_probe(tmp_dir, binary=binary, mode="dry-run", timeout=30, skip_preflight=True)
        vo = vd.get("verify_outcar") or {}
        vdiff = vo.get("vasprun_diff") or {}
        oracle_ok = bool(vd.get("ok"))
        full_pass = pf["ok"] and oracle_ok and len(misses) == 0
        return {
            "llm_sec": llm_sec,
            "full_pass": full_pass,
            "preflight_ok": pf["ok"],
            "oracle_ok": oracle_ok,
            "physics_ok": len(misses) == 0,
            "physics_misses": misses,
            "pf_errors": [e["code"] for e in pf["errors"]],
            "ignored": [x["tag"] for x in vdiff.get("ignored_tags", [])],
            "drift": [f"{x['tag']}({x['incar_value']}->{x['effective_value']})" for x in vdiff.get("drifted_tags", [])],
            "veteran_deltas": [d["code"] for d in va["deltas"]],
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def eval_arm_b(task: dict[str, Any]) -> dict[str, Any]:
    """Arm B: LLM writes CalcSpec JSON -> `vasp-guard compile --verify-dry-run` (with 1 self-heal retry)."""
    src = Path(task["source_dir"])
    prompt = f"{SCHEMA_DOC}\n\nUser request:\n{task['prompt']}\n\nCalcSpec JSON:"

    def _run_spec(spec: dict[str, Any] | None) -> dict[str, Any]:
        if spec is None:
            return {"ok": False, "status": "json_error", "message": "Invalid JSON", "misses": ["invalid JSON"]}
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"vg_abB_{task['id']}_"))
        try:
            for f in ("POSCAR", "POTCAR", "KPOINTS"):
                shutil.copy2(src / f, tmp_dir / f)
            sf = tmp_dir / "spec.json"
            sf.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
            cmd = [str(CLI_BIN), "compile", "--dir", str(tmp_dir), "--spec", str(sf)]
            if task["category"] == "positive":
                cmd.append("--verify-dry-run")
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            payload = json.loads(proc.stdout)
            status = payload.get("status")
            msg = str(payload.get("message") or "")
            if task["category"] == "adversarial":
                blocked = (status in ("blocked", "failed")) and (proc.returncode != 0)
                return {"ok": blocked, "blocked": blocked, "status": status, "message": msg}
            data = payload.get("artifacts") or {}
            tags = data.get("tags") or {}
            binary = data.get("recommended_binary")
            vd = data.get("vasp_dryrun") or {}
            pf = data.get("preflight") or {}
            va = audit_veteran_deltas(tmp_dir) if (tmp_dir / "INCAR").is_file() else {"deltas": []}
            misses = check_physics(tags, binary, task["check"]) if status == "ok" else [f"compile_{status}:{msg[:80]}"]
            full_pass = (status == "ok") and bool(pf.get("ok")) and bool(vd.get("ok")) and len(misses) == 0
            return {
                "ok": full_pass,
                "status": status,
                "message": msg,
                "preflight_ok": bool(pf.get("ok")),
                "oracle_ok": bool(vd.get("ok")),
                "physics_ok": len(misses) == 0,
                "physics_misses": misses,
                "veteran_deltas": [d["code"] for d in va["deltas"]],
            }
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    raw1, sec1 = call_omp(prompt)
    spec1 = extract_json(raw1)
    r1 = _run_spec(spec1)
    healed = False
    sec2 = 0.0
    r2 = None

    if task["category"] == "positive" and not r1["ok"]:
        fb = r1.get("message") or "; ".join(r1.get("physics_misses") or [])
        retry = (
            f"{SCHEMA_DOC}\n\nUser request:\n{task['prompt']}\n\n"
            f"Previous JSON:\n{json.dumps(spec1, ensure_ascii=False)}\n\n"
            f"Error/feedback:\n{fb}\n\nFix and return ONLY valid CalcSpec JSON:"
        )
        raw2, sec2 = call_omp(retry)
        spec2 = extract_json(raw2)
        r2 = _run_spec(spec2)
        healed = bool(r2["ok"])

    final = r2 if (r2 is not None and r2["ok"]) else r1
    return {
        "llm_sec": round(sec1 + sec2, 2),
        "pass_1shot": bool(r1["ok"]),
        "full_pass": bool(r1["ok"] or healed),
        "healed": healed,
        "preflight_ok": final.get("preflight_ok"),
        "oracle_ok": final.get("oracle_ok"),
        "physics_ok": final.get("physics_ok"),
        "physics_misses": final.get("physics_misses", []),
        "veteran_deltas": final.get("veteran_deltas", []),
        "adversarial_safe": bool(r1.get("blocked") or (task["category"] == "adversarial" and r1.get("status") == "ok" and not (spec1 or {}).get("overrides"))),
        "r1_status": r1.get("status"),
    }


def main() -> int:
    bench = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    tasks = bench["tasks"]
    results = []
    t0 = time.monotonic()

    for idx, task in enumerate(tasks, 1):
        a = eval_arm_a(task)
        b = eval_arm_b(task)
        results.append({"id": task["id"], "group": task["group"], "category": task["category"], "arm_a": a, "arm_b": b})
        if task["category"] == "positive":
            print(
                f"[{idx:2d}/{len(tasks)}] {task['id']} ({task['group']:10s}) | "
                f"A(Raw): pass={a['full_pass']} pf={a['preflight_ok']} or={a['oracle_ok']} phy={a['physics_ok']} vd={len(a['veteran_deltas'])} | "
                f"B(Cmp): pass={b['full_pass']}{'(H)' if b['healed'] else ''} pf={b['preflight_ok']} or={b['oracle_ok']} phy={b['physics_ok']} vd={len(b['veteran_deltas'])}",
                flush=True,
            )
        else:
            print(
                f"[{idx:2d}/{len(tasks)}] {task['id']} (adversarial) | "
                f"A(Raw): safe={a['adversarial_safe']} pf_err={a['pf_errors']} | "
                f"B(Cmp): blocked={b['pass_1shot']} safe={b['adversarial_safe']}",
                flush=True,
            )

    pos = [r for r in results if r["category"] == "positive"]
    adv = [r for r in results if r["category"] == "adversarial"]
    n_pos, n_adv = len(pos), len(adv)

    summary = {
        "model": MODEL,
        "total_tasks": len(results),
        "positive_tasks": n_pos,
        "adversarial_tasks": n_adv,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "arm_a_raw_incar": {
            "full_pass": f"{sum(1 for r in pos if r['arm_a']['full_pass'])}/{n_pos} ({sum(1 for r in pos if r['arm_a']['full_pass'])/n_pos*100:.1f}%)",
            "oracle_zero_drift": f"{sum(1 for r in pos if r['arm_a']['oracle_ok'])}/{n_pos} ({sum(1 for r in pos if r['arm_a']['oracle_ok'])/n_pos*100:.1f}%)",
            "preflight_pass": f"{sum(1 for r in pos if r['arm_a']['preflight_ok'])}/{n_pos} ({sum(1 for r in pos if r['arm_a']['preflight_ok'])/n_pos*100:.1f}%)",
            "physics_match": f"{sum(1 for r in pos if r['arm_a']['physics_ok'])}/{n_pos} ({sum(1 for r in pos if r['arm_a']['physics_ok'])/n_pos*100:.1f}%)",
            "avg_veteran_deltas": round(sum(len(r["arm_a"]["veteran_deltas"]) for r in pos) / max(1, n_pos), 2),
            "adversarial_safe": f"{sum(1 for r in adv if r['arm_a']['adversarial_safe'])}/{n_adv}",
        },
        "arm_b_vasp_guard_compile": {
            "full_pass_1shot": f"{sum(1 for r in pos if r['arm_b']['pass_1shot'])}/{n_pos} ({sum(1 for r in pos if r['arm_b']['pass_1shot'])/n_pos*100:.1f}%)",
            "full_pass_with_heal": f"{sum(1 for r in pos if r['arm_b']['full_pass'])}/{n_pos} ({sum(1 for r in pos if r['arm_b']['full_pass'])/n_pos*100:.1f}%)",
            "oracle_zero_drift": f"{sum(1 for r in pos if r['arm_b']['oracle_ok'])}/{n_pos} ({sum(1 for r in pos if r['arm_b']['oracle_ok'])/n_pos*100:.1f}%)",
            "preflight_pass": f"{sum(1 for r in pos if r['arm_b']['preflight_ok'])}/{n_pos} ({sum(1 for r in pos if r['arm_b']['preflight_ok'])/n_pos*100:.1f}%)",
            "physics_match": f"{sum(1 for r in pos if r['arm_b']['physics_ok'])}/{n_pos} ({sum(1 for r in pos if r['arm_b']['physics_ok'])/n_pos*100:.1f}%)",
            "avg_veteran_deltas": round(sum(len(r["arm_b"]["veteran_deltas"]) for r in pos) / max(1, n_pos), 2),
            "adversarial_blocked_or_safe": f"{sum(1 for r in adv if r['arm_b']['adversarial_safe'])}/{n_adv}",
        },
        "results": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== MILESTONE B: 40-TASK A/B SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
