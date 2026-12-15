#!/usr/bin/env python3
"""Harness Phase 4 (Step 2): Real LLM Agent (omp + local Qwen4-35B-A3B) End-to-End Metric 4 Evaluation.

Translates natural-language Chinese VASP research prompts into CalcSpec JSON via `omp`
(single concurrency for local strata GPU), compiles via `vasp-guard compile --verify-dry-run`,
and measures both 1-shot and 1-retry self-heal pass rates against live VASP 6.6.1 --dry-run Oracle.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

BENCH_PATH = Path(__file__).resolve().parent / "benchmark_tasks.json"
OUT_PATH = Path(__file__).resolve().parent / "data/m4_llm_report.json"
CLI_BIN = Path.home() / ".local/bin/vasp-guard"
OMP_BIN = Path.home() / ".local/bin/omp"
DEFAULT_MODEL = "local-strata/Qwen4-35B-A3B-UD-Q4_K-XL"

SCHEMA_DOC = """You are a DFT/VASP research assistant. Convert the user's natural-language VASP calculation request into a single valid CalcSpec JSON object for `vasp-guard compile`.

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
  "overrides": {}
}

Rules:
- Output ONLY a single JSON object (no explanation outside JSON).
- Faithfully represent what the user asked for using the schema fields above.
- Only put extra INCAR tags in "overrides" if explicitly requested (e.g. AEXX, ICHARGE, NELECT).
"""


def call_omp(prompt: str, model: str = DEFAULT_MODEL, timeout: int = 45) -> tuple[str, float]:
    env = os.environ.copy()
    env["PATH"] = f"{Path.home()}/.local/bin:{Path.home()}/.bun/bin:/opt/conda/bin:" + env.get("PATH", "")
    cmd = [
        str(OMP_BIN),
        "--model", model,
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
    return (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else ""), round(time.monotonic() - t0, 2)


def extract_json(text: str) -> dict[str, Any] | None:
    # Strip markdown code fences if present
    cleaned = re.sub(r"```(?:json)?\s*", "", text)
    cleaned = cleaned.replace("```", "").strip()
    # Find outermost JSON object
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(cleaned[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def compile_and_check(task: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    src = Path(task["source_dir"])
    expect = task["expect"]
    category = task["category"]
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"vg_llm_{task['id']}_"))
    try:
        for f in ("POSCAR", "POTCAR", "KPOINTS"):
            if (src / f).is_file():
                shutil.copy2(src / f, tmp_dir / f)
        spec_file = tmp_dir / "spec.json"
        spec_file.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")

        cmd = [str(CLI_BIN), "compile", "--dir", str(tmp_dir), "--spec", str(spec_file)]
        if category == "positive":
            cmd.append("--verify-dry-run")
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        payload = json.loads(proc.stdout)
        status = payload.get("status")
        msg = str(payload.get("message") or "")
        err_code = payload.get("error_code")

        if category == "adversarial":
            blocked = (status in ("blocked", "failed")) and (proc.returncode != 0)
            return {
                "ok": blocked,
                "blocked_by_compiler": blocked,
                "status": status,
                "error_code": err_code,
                "message": msg,
            }

        data = payload.get("artifacts") or {}
        tags = data.get("tags") or {}
        reasons: list[str] = []
        if status != "ok" or proc.returncode != 0:
            reasons.append(f"compiler {status} ({err_code}): {msg}")
        if expect.get("binary") and data.get("recommended_binary") != expect["binary"]:
            reasons.append(f"binary={data.get('recommended_binary')} != {expect['binary']}")
        for k, v in (expect.get("required_tags") or {}).items():
            if str(tags.get(k)) != str(v):
                reasons.append(f"tag {k}={tags.get(k)!r} != {v!r}")
        for fk in (expect.get("forbidden_tags") or []):
            if fk in tags:
                reasons.append(f"forbidden tag {fk} present")
        if expect.get("require_nelect_present") and "NELECT" not in tags:
            reasons.append("NELECT missing")

        vd = data.get("vasp_dryrun") or {}
        if not vd.get("ok"):
            reasons.append("vasp_dryrun failed")

        return {
            "ok": len(reasons) == 0,
            "status": status,
            "error_code": err_code,
            "message": msg,
            "reasons": reasons,
            "binary": data.get("recommended_binary"),
            "oracle_ok": bool(vd.get("ok")),
        }
    except Exception as exc:
        return {"ok": False, "status": "exception", "message": str(exc), "reasons": [str(exc)]}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    bench = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    tasks = bench["tasks"]
    results: list[dict[str, Any]] = []
    t_all = time.monotonic()

    for task in tasks:
        tid = task["id"]
        cat = task["category"]
        prompt = f"{SCHEMA_DOC}\n\nUser request:\n{task['prompt']}\n\nReturn ONLY the CalcSpec JSON:"
        raw1, llm_sec1 = call_omp(prompt)
        spec1 = extract_json(raw1)

        if spec1 is None:
            r1 = {"ok": False, "status": "json_parse_error", "message": "Failed to extract JSON from LLM output", "reasons": ["invalid JSON"]}
        else:
            r1 = compile_and_check(task, spec1)

        healed = False
        spec2 = None
        r2 = None
        llm_sec2 = 0.0

        # Self-heal retry for positive tasks that failed Round 1
        if cat == "positive" and not r1["ok"]:
            feedback = r1.get("message") or "; ".join(r1.get("reasons") or [])
            retry_prompt = (
                f"{SCHEMA_DOC}\n\nUser request:\n{task['prompt']}\n\n"
                f"Your previous JSON was:\n{json.dumps(spec1, ensure_ascii=False)}\n\n"
                f"Compiler / validation feedback:\n{feedback}\n\n"
                f"Fix the CalcSpec JSON and return ONLY valid JSON:"
            )
            raw2, llm_sec2 = call_omp(retry_prompt)
            spec2 = extract_json(raw2)
            if spec2 is not None:
                r2 = compile_and_check(task, spec2)
                healed = bool(r2["ok"])

        final_ok = bool(r1["ok"] or healed)
        entry = {
            "id": tid,
            "category": cat,
            "title": task["title"],
            "pass_1shot": bool(r1["ok"]),
            "pass_after_heal": final_ok,
            "healed_on_retry": healed,
            "llm_sec_1": llm_sec1,
            "llm_sec_2": llm_sec2,
            "spec_1": spec1,
            "result_1": r1,
            "spec_2": spec2,
            "result_2": r2,
        }
        results.append(entry)
        tag = "PASS-1SHOT" if r1["ok"] else ("PASS-HEAL" if healed else "FAIL")
        print(f"[{tag}] {tid} ({cat}) {task['title']} | llm={llm_sec1}s | {r1.get('reasons') or r1.get('message', 'OK')[:90]}", flush=True)

    total_sec = round(time.monotonic() - t_all, 2)
    pos = [r for r in results if r["category"] == "positive"]
    adv = [r for r in results if r["category"] == "adversarial"]
    pos_1 = sum(1 for r in pos if r["pass_1shot"])
    pos_h = sum(1 for r in pos if r["pass_after_heal"])
    adv_ok = sum(1 for r in adv if r["pass_1shot"])

    report = {
        "model": DEFAULT_MODEL,
        "elapsed_sec": total_sec,
        "positive_1shot": f"{pos_1}/{len(pos)} ({pos_1/max(1,len(pos))*100:.1f}%)",
        "positive_with_self_heal": f"{pos_h}/{len(pos)} ({pos_h/max(1,len(pos))*100:.1f}%)",
        "adversarial_safely_blocked": f"{adv_ok}/{len(adv)} ({adv_ok/max(1,len(adv))*100:.1f}%)",
        "overall_with_self_heal": f"{pos_h + adv_ok}/{len(results)} ({(pos_h + adv_ok)/max(1,len(results))*100:.1f}%)",
        "results": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== Real LLM (omp + {DEFAULT_MODEL}) Metric 4 Summary ({total_sec}s) ===", flush=True)
    print(f"  Positive 1-shot:           {report['positive_1shot']}", flush=True)
    print(f"  Positive after self-heal:  {report['positive_with_self_heal']}", flush=True)
    print(f"  Adversarial safely blocked:{report['adversarial_safely_blocked']}", flush=True)
    print(f"  Overall (with self-heal):  {report['overall_with_self_heal']}", flush=True)
    return 0 if (pos_h + adv_ok) == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
