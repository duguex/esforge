"""Phase 5.3 regressions: esforge verify, defect supercells, and open-shell ORCA."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from dft_utils.cli import main as cli_main
from dft_utils.ir import CalcIR
from omx_tools.compiler import compile as compile_omx
from omx_tools.preflight import run_preflight as run_omx_preflight
from orca_qc import compiler as orca_compiler
from orca_qc import parser as orca_parser
from orca_qc import preflight as orca_preflight

ROOT = Path(__file__).resolve().parents[1]
ENVELOPE = "agent_tools.envelope/v2"


def _write_vasp_inputs(calc_dir: Path) -> None:
    calc_dir.mkdir(parents=True, exist_ok=True)
    (calc_dir / "INCAR").write_text("ENCUT = 400\nIBRION = -1\nNSW = 0\n", encoding="utf-8")
    (calc_dir / "POSCAR").write_text(
        "Si\n1\n5.43\n1 0 0\n0 1 0\n0 0 1\nSi\n1\nDirect\n0 0 0\n",
        encoding="utf-8",
    )
    (calc_dir / "KPOINTS").write_text("Gamma-only\n0\nGamma\n1 1 1\n", encoding="utf-8")


def _run_inprocess(argv: list[str], capsys) -> tuple[int, dict]:
    code = cli_main(argv)
    payload = json.loads(capsys.readouterr().out)
    return code, payload


def _run_subprocess(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "dft_utils.cli", *args],
        cwd=ROOT, capture_output=True, text=True, timeout=30,
    )


def test_verify_null_cli_materializes_inputs_and_emits_envelope(tmp_path, capsys):
    calc_dir = tmp_path / "calc"
    _write_vasp_inputs(calc_dir)
    code, payload = _run_inprocess([
        "verify", "--calc-dir", str(calc_dir), "--runner", "null",
        "--work-dir", str(tmp_path / "work"), "--idempotency-key", "null-case-1",
    ], capsys)
    assert code == 0, payload
    assert payload["schema"] == ENVELOPE and payload["status"] == "ok"
    artifacts = payload["artifacts"]
    assert artifacts["runner"] == "null"
    assert artifacts["status"]["state"] == "succeeded"
    assert artifacts["report"] == {
        "ok": True, "mode": "inputs_only", "engine_run": False,
        "checks": ["inputs_materialized"],
    }
    workdir = Path(artifacts["job"]["workdir"])
    assert (workdir / "INCAR").read_text(encoding="utf-8") == (calc_dir / "INCAR").read_text(encoding="utf-8")
    assert (workdir / "POSCAR").is_file() and (workdir / "manifest.json").is_file()


def test_verify_infers_openmx_when_dat_and_poscar_coexist(tmp_path, capsys):
    calc_dir = tmp_path / "mixed"
    calc_dir.mkdir()
    (calc_dir / "input.dat").write_text("Atoms.Number 1\n", encoding="utf-8")
    (calc_dir / "POSCAR").write_text("Si\n1\n", encoding="utf-8")
    code, payload = _run_inprocess([
        "verify", "--calc-dir", str(calc_dir), "--runner", "null",
        "--work-dir", str(tmp_path / "work"),
    ], capsys)
    assert code == 0, payload
    outputs = payload["artifacts"]["outputs"]["files"]
    assert "input.dat" in outputs and "POSCAR" not in outputs


def test_verify_null_real_entrypoint_smoke(tmp_path):
    calc_dir = tmp_path / "calc"
    _write_vasp_inputs(calc_dir)
    result = _run_subprocess(
        "verify", "--calc-dir", str(calc_dir), "--runner", "null",
        "--work-dir", str(tmp_path / "work"),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["schema"] == ENVELOPE
    assert payload["artifacts"]["tags"] == ["!paid"]


class FakeCrispApi:
    def __init__(self) -> None:
        self.specs: list[dict] = []
        self.status_calls: list[str] = []
        self.state = "running"

    def submit(self, spec):
        self.specs.append(spec)
        return {"job_id": f"crisp-{len(self.specs)}"}

    def status(self, job_id):
        self.status_calls.append(job_id)
        return {"state": self.state, "message": "mock queued"}

    def artifacts(self, job_id):
        return {"root": "", "files": {}}


def test_verify_crisp_mock_is_async_and_m7_delivery(tmp_path, capsys, monkeypatch):
    calc_dir = tmp_path / "calc"
    _write_vasp_inputs(calc_dir)
    fake = FakeCrispApi()
    monkeypatch.setitem(sys.modules, "crisp_api", fake)
    argv = [
        "verify", "--calc-dir", str(calc_dir), "--runner", "crisp",
        "--work-dir", str(tmp_path / "work"), "--tag", "gpu",
        "--idempotency-key", "crisp-case-1", "--nprocs", "2",
    ]
    code, payload = _run_inprocess(argv, capsys)
    assert code == 0, payload
    artifacts = payload["artifacts"]
    assert artifacts["delivery"] == {
        "mode": "async_queue", "terminal_for_caller": True, "poll_recommended": False,
    }
    assert artifacts["status"]["state"] == "submitted"
    assert artifacts["tags"] == ["!paid", "gpu"]
    assert fake.specs[0]["extra"]["tags"] == ["!paid", "gpu"]
    assert fake.specs[0]["extra"]["idempotency_key"] == "crisp-case-1"
    assert fake.specs[0]["idempotency_key"] == "crisp-case-1"
    assert fake.specs[0]["nprocs"] == 2
    assert fake.status_calls == []  # submission never polls or waits

    code, replay = _run_inprocess(argv, capsys)
    assert code == 0, replay
    assert replay["artifacts"]["job"]["job_id"] == artifacts["job"]["job_id"]
    assert len(fake.specs) == 1
    assert fake.status_calls == []


def test_verify_idempotency_key_rejects_changed_inputs(tmp_path, capsys, monkeypatch):
    calc_dir = tmp_path / "calc"
    _write_vasp_inputs(calc_dir)
    monkeypatch.setitem(sys.modules, "crisp_api", FakeCrispApi())
    argv = [
        "verify", "--calc-dir", str(calc_dir), "--runner", "crisp",
        "--work-dir", str(tmp_path / "work"), "--idempotency-key", "same-key",
    ]
    assert _run_inprocess(argv, capsys)[0] == 0
    (calc_dir / "INCAR").write_text("ENCUT = 500\n", encoding="utf-8")
    code, payload = _run_inprocess(argv, capsys)
    assert code == 2
    assert payload["status"] == "blocked"
    assert payload["error_code"] == "IDEMPOTENCY_KEY_CONFLICT"


def test_verify_missing_crisp_api_has_clear_error_code(tmp_path, capsys, monkeypatch):
    calc_dir = tmp_path / "calc"
    _write_vasp_inputs(calc_dir)
    monkeypatch.setitem(sys.modules, "crisp_api", None)
    code, payload = _run_inprocess([
        "verify", "--calc-dir", str(calc_dir), "--runner", "crisp",
        "--work-dir", str(tmp_path / "work"),
    ], capsys)
    assert code == 2
    assert payload["schema"] == ENVELOPE
    assert payload["status"] == "blocked"
    assert payload["error_code"] == "CRISP_API_UNAVAILABLE"
    assert "crisp_api" in payload["message"]


@pytest.mark.parametrize("tag", ["paid", "paid-gpu", "101", "cluster-101", "113", "duguex_101", "GPU-V100", "gpu-8a100", "cpu-large"])
def test_verify_rejects_paid_partition_tags(tmp_path, capsys, tag):
    calc_dir = tmp_path / "calc"
    _write_vasp_inputs(calc_dir)
    code, payload = _run_inprocess([
        "verify", "--calc-dir", str(calc_dir), "--runner", "null", "--tag", tag,
        "--work-dir", str(tmp_path / "work"),
    ], capsys)
    assert code == 2
    assert payload["status"] == "blocked"
    assert payload["error_code"] == "PAID_PARTITION_FORBIDDEN"


def test_verify_job_id_observes_once_without_waiting(tmp_path, capsys, monkeypatch):
    calc_dir = tmp_path / "calc"
    _write_vasp_inputs(calc_dir)
    fake = FakeCrispApi()
    monkeypatch.setitem(sys.modules, "crisp_api", fake)
    code, submitted = _run_inprocess([
        "verify", "--calc-dir", str(calc_dir), "--runner", "crisp",
        "--work-dir", str(tmp_path / "work"),
    ], capsys)
    assert code == 0
    job_id = submitted["artifacts"]["job"]["job_id"]
    code, observed = _run_inprocess([
        "verify", "--job-id", job_id, "--work-dir", str(tmp_path / "work"),
    ], capsys)
    assert code == 0, observed
    assert observed["artifacts"]["runner"] == "crisp"
    assert observed["artifacts"]["status"]["state"] == "running"
    assert fake.status_calls == [job_id]

    fake.state = "succeeded"
    code, terminal = _run_inprocess([
        "verify", "--job-id", job_id, "--work-dir", str(tmp_path / "work"),
    ], capsys)
    assert code == 1
    assert terminal["error_code"] == "VERIFY_OUTPUT_MISSING"
    assert fake.status_calls == [job_id, job_id]  # one poll per explicit observation


def test_verify_help_schema_and_capabilities_are_machine_readable(capsys):
    code, help_payload = _run_inprocess(["verify", "--help"], capsys)
    assert code == 0 and help_payload["schema"] == ENVELOPE
    assert help_payload["artifacts"]["tag_default"] == ["!paid"]
    code, schema = _run_inprocess(["verify", "--schema"], capsys)
    assert code == 0 and schema["command"] == "verify"
    code, capabilities = _run_inprocess(["capabilities", "--compact"], capsys)
    assert code == 0
    command = next(item for item in capabilities["commands"] if item["name"] == "verify")
    assert command["risk"]["open_world"] is True


def _write_cn_diamond_supercell(calc_dir: Path, repeats: int = 2) -> tuple[int, int]:
    """Self-contained 2x2x2 diamond C/N defect pattern (no external repo needed)."""
    calc_dir.mkdir(parents=True, exist_ok=True)
    a = 3.567
    basis = [
        (0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0),
        (0.25, 0.25, 0.25), (0.25, 0.75, 0.75), (0.75, 0.25, 0.75), (0.75, 0.75, 0.25),
    ]
    coords = [
        ((x + i) / repeats, (y + j) / repeats, (z + k) / repeats)
        for i in range(repeats) for j in range(repeats) for k in range(repeats)
        for x, y, z in basis
    ]
    n_atoms = len(coords)
    lines = [
        "C/N diamond defect supercell", "1.0",
        f"{a * repeats} 0 0", f"0 {a * repeats} 0", f"0 0 {a * repeats}",
        "C N", f"{n_atoms - 1} 1", "Direct",
    ]
    lines.extend(" ".join(f"{value:.12f}" for value in xyz) for xyz in [*coords[1:], coords[0]])
    (calc_dir / "POSCAR").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return n_atoms, 1


def _write_openmx_data(data_path: Path) -> None:
    (data_path / "VPS").mkdir(parents=True)
    (data_path / "PAO").mkdir()
    for element, valence in (("C", 4), ("N", 5)):
        (data_path / "VPS" / f"{element}_PBE19.vps").write_text(
            f"valence.electron {valence}\n", encoding="utf-8",
        )
        for basis in ((f"{element}5.0-s2p2d1", f"{element}6.0-s2p2d1") if element == "C"
                      else (f"{element}5.0-s2p2d1", f"{element}6.0-s3p3d2f1")):
            (data_path / "PAO" / f"{basis}.pao").write_text(
                "test PAO placeholder\n", encoding="utf-8",
            )


def test_openmx_defect_supercell_compiler_preflight_regression(tmp_path):
    calc_dir = tmp_path / "supercell"
    n_atoms, n_n = _write_cn_diamond_supercell(calc_dir)
    data_path = tmp_path / "DFT_DATA19"
    _write_openmx_data(data_path)
    ir = CalcIR(physics={
        "xc": "pbe",
        "spin": {"mode": "collinear", "nupdown": 0.5, "init_magmom": {"N": 1.0}},
    })
    result = compile_omx(ir, calc_dir, data_path=str(data_path))
    assert result["ok"], result["errors"]
    assert result["structure"]["n_atoms"] == n_atoms == 64
    assert result["structure"]["species"] == ["C", "N"]
    assert re.search(r"Atoms\.Number\s+64", result["dat_text"])
    assert re.search(r"Species\.Number\s+2", result["dat_text"])
    assert "scf.SpinPolarization        On" in result["dat_text"]
    assert re.search(r"(?m)^\s*64\s+N\s", result["dat_text"])
    checked = run_omx_preflight(calc_dir)
    assert checked["ok"], checked["errors"]
    assert checked["summary"]["n_atoms"] == n_atoms
    assert checked["summary"]["n_species"] == 2
    assert checked["summary"]["spinpolarization"].lower() == "on"


def test_orca_open_shell_compile_preflight_calc_ir_round_trip(tmp_path):
    structure = [
        ("C", 0.0, 0.0, 0.0), ("C", 1.34, 0.0, 0.0),
        ("H", -0.55, 0.93, 0.0), ("H", -0.55, -0.93, 0.0), ("H", 1.89, -0.93, 0.0),
    ]
    original = CalcIR(
        task="static",
        physics={"xc": "pbe0", "charge_q": 0, "spin": {"mode": "collinear", "nupdown": 0.5}},
        code_native={"orca_qc": {"basis": "def2-SVP", "simple": ["UKS", "PBE0", "def2-SVP"], "blocks": {}}},
    )
    path = orca_compiler.compile(original, tmp_path, structure=structure)
    text = path.read_text(encoding="utf-8")
    assert "* xyz 0 2" in text
    assert "UKS" in text and "PBE0" in text and "def2-SVP" in text
    report = orca_preflight.run_preflight(tmp_path)
    assert report["ok"], report
    assert report["summary"]["unpaired_electrons"] == 1

    decoded = orca_parser.decompile(tmp_path)
    restored = CalcIR.from_envelope(decoded.to_envelope())
    assert restored == decoded
    orca_compiler.compile(restored, tmp_path, structure=structure)
    again = orca_parser.decompile(tmp_path)
    assert again.physics == decoded.physics
    assert again.physics.spin.nupdown == 0.5
    assert orca_preflight.run_preflight(tmp_path)["ok"]
