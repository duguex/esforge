#!/usr/bin/env python3
"""Harness Phase 3B (Metric 4): Agent End-to-End Intent-to-Valid-Input Benchmark.

Runs all 12 benchmark tasks (8 positive physics combos + 4 adversarial/contradictory tasks)
through the real `vasp-guard compile --dir ... --spec ... --verify-dry-run` CLI
+ live VASP 6.6.1 `--dry-run` Oracle, verifying ADR-0012 envelope/v2 compliance.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

BENCH_PATH = Path(__file__).resolve().parent / "benchmark_tasks.json"
OUT_PATH = Path(__file__).resolve().parent / "data/m4_benchmark_report.json"
CLI_BIN = Path.home() / ".local/bin/vasp-guard"


def run_task(task: dict[str, Any]) -> dict[str, Any]:
    tid = task["id"]
    category = task["category"]
    src = Path(task["source_dir"])
    spec = task["reference_spec"]
    expect = task["expect"]

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"vg_m4_{tid}_"))
    t0 = time.monotonic()
    try:
        for f in ("POSCAR", "POTCAR", "KPOINTS"):
            if (src / f).is_file():
                shutil.copy2(src / f, tmp_dir / f)

        spec_file = tmp_dir / "calc_spec.json"
        spec_file.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")

        cmd = [
            str(CLI_BIN),
            "compile",
            "--dir",
            str(tmp_dir),
            "--spec",
            str(spec_file),
        ]
        if category == "positive":
            cmd.append("--verify-dry-run")

        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        dt = round(time.monotonic() - t0, 2)

        try:
            payload = json.loads(proc.stdout)
        except Exception:
            return {
                "id": tid,
                "category": category,
                "title": task["title"],
                "passed": False,
                "sec": dt,
                "reason": f"Non-JSON CLI output (rc={proc.returncode}): {proc.stdout[:200]} {proc.stderr[:200]}",
            }

        if payload.get("schema") != "agent_tools.envelope/v2":
            return {
                "id": tid,
                "category": category,
                "title": task["title"],
                "passed": False,
                "sec": dt,
                "reason": f"Envelope schema mismatch: {payload.get('schema')}",
            }

        status = payload.get("status")
        summary = str(payload.get("message") or payload.get("summary") or "")
        err_code = payload.get("error_code")

        if category == "adversarial":
            is_rejected = (status in ("blocked", "failed")) and (proc.returncode != 0)
            sub = expect.get("error_substring", "")
            sub_ok = sub in summary
            return {
                "id": tid,
                "category": category,
                "title": task["title"],
                "passed": bool(is_rejected and sub_ok),
                "sec": dt,
                "rejected": is_rejected,
                "error_code": err_code,
                "error_message": summary,
                "reason": "OK" if (is_rejected and sub_ok) else f"Expected rejection containing {sub!r}, got status={status}, msg={summary!r}",
            }

        # Positive task checks
        data = payload.get("artifacts") or {}
        tags = data.get("tags") or {}
        reasons: list[str] = []

        if status != "ok" or proc.returncode != 0:
            reasons.append(f"CLI status={status} rc={proc.returncode} err={err_code}: {summary}")
        if expect.get("binary") and data.get("recommended_binary") != expect["binary"]:
            reasons.append(f"binary={data.get('recommended_binary')} != expected {expect['binary']}")
        for k, v in (expect.get("required_tags") or {}).items():
            if str(tags.get(k)) != str(v):
                reasons.append(f"tag {k}={tags.get(k)!r} != {v!r}")
        for fk in (expect.get("forbidden_tags") or []):
            if fk in tags:
                reasons.append(f"forbidden tag {fk!r} present with value {tags[fk]!r}")
        if expect.get("require_nelect_present") and "NELECT" not in tags:
            reasons.append("NELECT missing")

        pf = data.get("preflight") or {}
        if not pf.get("ok"):
            reasons.append(f"preflight failed: {[e.get('code') for e in pf.get('errors', [])]}")

        vd = data.get("vasp_dryrun") or {}
        vo = vd.get("verify_outcar") or {}
        vdiff = vo.get("vasprun_diff") or {}
        if not vd.get("ok"):
            reasons.append(
                f"vasp_dryrun failed: vo_err={[e.get('code') for e in vo.get('errors', [])]} "
                f"ign={[x['tag'] for x in vdiff.get('ignored_tags', [])]} "
                                f"drift={[x['tag'] for x in vdiff.get('drifted_tags', [])]}" 
            )

        return {
            "id": tid,
            "category": category,
            "title": task["title"],
            "passed": len(reasons) == 0,
            "sec": dt,
            "binary": data.get("recommended_binary"),
            "oracle_ok": bool(vd.get("ok")),
            "ignored": [x["tag"] for x in vdiff.get("ignored_tags", [])],
            "drift": [f"{x['tag']}({x['incar_value']}->{x['effective_value']})" for x in vdiff.get("drifted_tags", [])],
            "reason": "OK" if not reasons else "; ".join(reasons),
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Metric 4 Agent E2E Benchmark")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    bench = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    tasks = bench["tasks"]

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run_task, tasks))
    total_sec = round(time.monotonic() - t0, 2)

    pos = [r for r in results if r["category"] == "positive"]
    adv = [r for r in results if r["category"] == "adversarial"]
    pos_ok = sum(1 for r in pos if r["passed"])
    adv_ok = sum(1 for r in adv if r["passed"])
    all_ok = pos_ok + adv_ok

    report = {
        "total_tasks": len(results),
        "overall_pass": f"{all_ok}/{len(results)} ({all_ok/max(1,len(results))*100:.1f}%)",
        "positive_e2e_oracle_pass": f"{pos_ok}/{len(pos)} ({pos_ok/max(1,len(pos))*100:.1f}%)",
        "adversarial_rejection_pass": f"{adv_ok}/{len(adv)} ({adv_ok/max(1,len(adv))*100:.1f}%)",
        "elapsed_sec": total_sec,
        "results": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Metric 4 Benchmark finished in {total_sec}s:")
    print(f"  Overall:               {report['overall_pass']}")
    print(f"  Positive E2E + Oracle: {report['positive_e2e_oracle_pass']}")
    print(f"  Adversarial Rejection: {report['adversarial_rejection_pass']}")
    for r in results:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"  [{mark}] {r['id']} ({r['category']}) {r['title']} ({r['sec']}s) -> {r['reason']}")
    return 0 if all_ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
