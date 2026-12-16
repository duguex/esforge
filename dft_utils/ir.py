"""Versioned semantic IR models (DFT calculation intermediate).

This is the neutral, cross-code intermediate representation shared by every
DFT code plugin (VASP, OpenMX, ...). It lives in ``dft_utils`` — the base
layer both ``vasp_query`` and ``omx_tools`` depend on — so no single code
package owns the canonical IR.

``omx_tools.semantic.ir`` re-exports everything here for backward
compatibility; new code should import from this module.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Literal, Mapping, Optional

from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator, model_validator

IR_SCHEMA = "dft_semantic_ir"
IR_VERSION = "0.3.0"

CalcClass = Literal["scf", "scf_metal", "relax", "band", "md", "unsupported"]
SpinKind = Literal["off", "collinear", "noncollinear"]
IonicMotion = Literal["fixed", "ions", "cell", "md", "unknown"]


class Smearing(BaseModel):
    method: Optional[str] = None  # gaussian | mp | tetrahedron | fermi | ...
    sigma_eV: Optional[float] = None
    ismear: Optional[int] = None  # raw VASP code when known


class Physics(BaseModel):
    xc: Optional[str] = None
    spin: Optional[SpinKind] = None
    ispin: Optional[int] = None
    nupdown: Optional[float] = None
    cutoff_eV: Optional[float] = None
    smearing: Smearing = Field(default_factory=Smearing)
    ediff_eV: Optional[float] = None
    max_scf: Optional[int] = None
    charge: Optional[float] = None

class Ionic(BaseModel):
    motion: Optional[IonicMotion] = None
    ibrion: Optional[int] = None
    max_steps: Optional[int] = None  # NSW
    force_crit_eV_A: Optional[float] = None  # signed EDIFFG convention
    isif: Optional[int] = None


class ElectronicsAlgo(BaseModel):
    vasp_algo: Optional[str] = None
    omx_eigenvalue_solver: Optional[str] = None


class CodeNative(BaseModel):
    vasp: dict[str, Any] = Field(default_factory=dict)
    openmx: dict[str, Any] = Field(default_factory=dict)


class Provenance(BaseModel):
    source_code: Optional[str] = None
    unmapped: list[str] = Field(default_factory=list)
    dropped: list[dict[str, str]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class SemanticIR(BaseModel):
    """Canonical intermediate representation for a DFT input."""

    schema_name: str = Field(default=IR_SCHEMA, alias="schema")
    version: str = Field(default=IR_VERSION)
    calc_class: CalcClass = "scf"
    structure_ref: Optional[str] = None
    physics: Physics = Field(default_factory=Physics)
    ionic: Ionic = Field(default_factory=Ionic)
    electronics_algo: ElectronicsAlgo = Field(default_factory=ElectronicsAlgo)
    code_native: CodeNative = Field(default_factory=CodeNative)
    provenance: Provenance = Field(default_factory=Provenance)
    # Adapter: ASE-keyed overrides for OpenMX writers (Phase 2 bridge)
    ase_params: dict[str, Any] = Field(default_factory=dict)
    openmx_template: Optional[str] = None

    model_config = {"populate_by_name": True}

    def to_envelope(self) -> dict[str, Any]:
        """JSON envelope for snapshots / persistence."""
        payload = self.model_dump(by_alias=True, exclude_none=False)
        return {"_version": self.version, "data": payload}

    @classmethod
    def from_envelope(cls, raw: dict[str, Any]) -> "SemanticIR":
        data = raw.get("data", raw)
        return cls.model_validate(data)


# Template ↔ calc_class tables
TEMPLATE_TO_CLASS: dict[str, CalcClass] = {
    "scf_band": "scf",
    "scf_cluster": "scf",
    "scf_band_metal": "scf_metal",
    "geom_opt": "relax",
    "band_dispersion": "band",
}

CLASS_TO_TEMPLATE: dict[str, str] = {
    "scf": "scf_band",
    "scf_metal": "scf_band_metal",
    "relax": "geom_opt",
    "band": "band_dispersion",
    "md": "scf_band",  # no dedicated template yet
    "unsupported": "scf_band",
}


def ismear_to_method(ismear: int | None) -> str | None:
    if ismear is None:
        return None
    table = {
        -5: "tetrahedron",
        -4: "tetrahedron_blochl",
        -1: "fermi",
        0: "gaussian",
        1: "mp",
        2: "mp2",
    }
    return table.get(int(ismear), f"ismear_{ismear}")


def method_to_ismear(method: str | None, fallback: int | None = None) -> int | None:
    if method is None:
        return fallback
    inv = {
        "tetrahedron": -5,
        "tetrahedron_blochl": -4,
        "fermi": -1,
        "gaussian": 0,
        "mp": 1,
        "mp2": 2,
    }
    m = method.lower()
    if m in inv:
        return inv[m]
    if m.startswith("ismear_"):
        try:
            return int(m.split("_", 1)[1])
        except ValueError:
            return fallback
    return fallback


def ispin_to_spin(ispin: int | None) -> SpinKind | None:
    if ispin is None:
        return None
    if int(ispin) == 1:
        return "off"
    if int(ispin) == 2:
        return "collinear"
    if int(ispin) == 3:
        return "noncollinear"
    return "off"


def spin_to_ispin(spin: SpinKind | None, fallback: int | None = None) -> int | None:
    if spin is None:
        return fallback
    return {"off": 1, "collinear": 2, "noncollinear": 3}.get(spin, fallback)


def ibrion_to_motion(ibrion: int | None, nsw: int | None) -> IonicMotion:
    if nsw is not None and int(nsw) == 0:
        return "fixed"
    if ibrion is None:
        return "unknown"
    b = int(ibrion)
    if b in (-1,):
        return "fixed"
    if b == 0:
        return "md"
    if b in (1, 2, 3):
        return "ions"
    return "unknown"


def gga_to_xc(gga: Any) -> str | None:
    if gga is None:
        return None
    s = str(gga).upper()
    return {
        "PE": "PBE",
        "PBE": "PBE",
        "91": "PW91",
        "PW91": "PW91",
        "CA": "LDA",
        "LDA": "LDA",
        "PS": "PBE",  # common alias confusion; keep note in provenance if needed
    }.get(s, s)


def xc_to_gga(xc: str | None) -> str | None:
    if xc is None:
        return None
    s = xc.upper()
    return {
        "PBE": "PE",
        "GGA-PBE": "PE",
        "PBESOL": "PS",
        "PW91": "91",
        "GGA-PW91": "91",
        "LDA": "CA",
        "LDA-CA": "CA",
    }.get(s, s)


# ── CalcIR v0.4: cross-code calculation intent ──────────────────────────
#
# SemanticIR above remains the v0.3 wire format for the OpenMX semantic
# adapters. CalcIR is the new calculation-oriented format; the two formats
# are bridged explicitly rather than changing existing consumers in-place.

CALC_IR_SCHEMA = "dft_calc_ir"
CALC_IR_VERSION = "0.4.0"

TaskKind = Literal[
    "static", "relax_ions", "relax_cell", "band", "md",
    "freq", "zfs", "hyperfine", "dielectric", "optics", "unsupported",
]
SpinMode = Literal["off", "collinear", "noncollinear", "soc"]
AccuracyLevel = Literal["draft", "standard", "tight"]
VdwMethod = Literal["none", "d3", "d3bj", "d4"]


class SpinSpec(BaseModel):
    mode: SpinMode = "off"
    nupdown: float | None = None
    init_magmom: dict[str, float | list[float]] | None = None
    saxis: list[float] | None = None

    @model_validator(mode="before")
    @classmethod
    def normalize_legacy_modes(cls, value: Any) -> Any:
        if isinstance(value, str):
            return {"mode": _normalize_spin_mode(value)}
        if isinstance(value, dict):
            value = dict(value)
            if "mode" in value:
                value["mode"] = _normalize_spin_mode(value["mode"])
        return value


class DftUSpec(BaseModel):
    ldautype: int = 2
    u_values: dict[str, float] = Field(default_factory=dict)
    j_values: dict[str, float] = Field(default_factory=dict)
    l_values: dict[str, int] = Field(default_factory=dict)


class SmearingSpec(BaseModel):
    mode: Literal[
        "auto", "metal", "insulator", "gaussian", "mp", "fermi",
        "tetrahedron", "tetrahedron_blochl", "mp2",
    ] = "auto"
    sigma_eV: float | None = None


class PhysicsSpec(BaseModel):
    xc: str = "pbe"
    vdw: VdwMethod = "none"
    spin: SpinSpec = Field(default_factory=SpinSpec)
    dft_u: DftUSpec | None = None
    # Net charge q in units of e; NELECT is a different, absolute VASP count.
    charge_q: float = Field(default=0.0, validation_alias="charge_q")
    accuracy: AccuracyLevel = "standard"
    cutoff_eV: float | None = None
    ediff_eV: float | None = None
    max_scf: int | None = None
    smearing: SmearingSpec = Field(default_factory=SmearingSpec)
    # DFT+U printing is independent of whether any U value is active.
    ldauprint: int | None = None
    # Preserve VASP's GGA compatibility mode independently of the XC choice.
    gga_compat: bool | None = None
    force_crit_eV_A: float | None = None
    max_ionic_steps: int | None = None

    model_config = ConfigDict(populate_by_name=True)

    @model_validator(mode="before")
    @classmethod
    def normalize_calc_spec_physics(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        value = dict(value)
        if "charge" in value:
            if value["charge"] is not None:
                value.setdefault("charge_q", value["charge"])
            value.pop("charge")
        if "max_steps" in value:
            value.setdefault("max_ionic_steps", value["max_steps"])
        # A v0.3 Physics instance may be passed directly by an adapter.
        if isinstance(value.get("spin"), str):
            value["spin"] = _normalize_spin_mode(value["spin"])
        return value


class KpointsSpec(BaseModel):
    mode: Literal["auto", "gamma_mesh", "gamma_only", "kspacing", "line"] = "gamma_mesh"
    kspacing: float | None = None
    mesh: list[int] | None = None
    remove_kpoints_file: bool | None = None


class PseudoSpec(BaseModel):
    strategy: str = "mp_recommended"
    regenerate: bool = False
    overrides: dict[str, str] | None = None
    pot_dir: str | None = None


class TuningSpec(BaseModel):
    lreal: Literal["auto", "false", "true"] = "auto"
    scf_stability: Literal["default", "robust", "damped"] = "default"
    dipole_axis: Literal["auto", 1, 2, 3, 4] | None = None
    symmetry: Literal["auto", "off", "kpoints_only"] = "auto"
    write_outputs: Literal["minimal", "charge", "wave_and_charge"] = "minimal"
    # SCF mixing and minimum electronic-step controls (None = use VASP defaults).
    nelmin: int | None = None
    amix: float | None = None
    bmix: float | None = None
    amix_mag: float | None = None
    bmix_mag: float | None = None


class RuntimeSpec(BaseModel):
    ncore: int | None = None
    npar: int | None = None
    kpar: int | None = None
    nsim: int | None = None


class WorkflowSpec(BaseModel):
    from_dir: str | None = None
    inherit_structure: bool = False
    inherit_potcar: bool = False
    inherit_chgcar: bool = False
    inherit_wavecar: bool = False


class CalcCodeNative(BaseModel):
    """Read-only cross-code restoration snapshot, never compile overrides."""

    model_config = ConfigDict(frozen=True)

    vasp: Mapping[str, Any] = Field(default_factory=dict)
    openmx: Mapping[str, Any] = Field(default_factory=dict)
    # Same-code restoration data owned by the ORCA adapter. Other compilers
    # must ignore this entry just as the ORCA compiler ignores vasp/openmx.
    orca_qc: Mapping[str, Any] = Field(default_factory=dict)

    @field_validator("vasp", "openmx", "orca_qc")
    @classmethod
    def freeze_snapshot(cls, value: Mapping[str, Any]) -> Mapping[str, Any]:
        # Copy first so later mutations of the caller's dict cannot alter the
        # snapshot, then prevent mutation through this model's public API.
        return MappingProxyType(dict(value))

    @field_serializer("vasp", "openmx", "orca_qc")
    def serialize_snapshot(self, value: Mapping[str, Any]) -> dict[str, Any]:
        return dict(value)


def _normalize_spin_mode(mode: Any) -> str:
    normalized = str(mode).strip().lower()
    return {
        "nonmagnetic": "off",
        "non-magnetic": "off",
        "nm": "off",
        "collinear": "collinear",
        "noncollinear": "noncollinear",
        "non-collinear": "noncollinear",
        "ncl": "noncollinear",
        "soc": "soc",
    }.get(normalized, normalized)


def _xc_from_gga(gga: Any) -> str:
    if gga is None:
        return "pbe"
    return {
        "PE": "pbe", "PBE": "pbe",
        "PS": "pbesol", "PBESOL": "pbesol",
        "91": "pw91", "PW91": "pw91",
        "CA": "lda", "LDA": "lda",
    }.get(str(gga).strip().upper(), str(gga).strip().lower())


def _legacy_task(calc_class: str, ionic: dict[str, Any]) -> str:
    if calc_class == "scf_metal":
        return "static"
    if calc_class == "relax":
        return "relax_cell" if ionic.get("isif") == 3 else "relax_ions"
    if calc_class == "scf":
        return "static"
    if calc_class in {"band", "md", "unsupported"}:
        return calc_class
    return "static"


class CalcIR(BaseModel):
    """Typed calculation intent independent of a particular DFT code.

    ``code_native`` is a read-only source snapshot used only for provenance
    and same-code restoration. ``overrides`` is the separate, explicit escape
    hatch consumed by a target compiler after its protected-tag guard. The
    two dictionaries are never merged during conversion or serialization.
    """

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    schema_name: str = Field(default=CALC_IR_SCHEMA, alias="schema")
    version: str = CALC_IR_VERSION
    system: str | None = None
    task: TaskKind = "static"
    structure_ref: str | None = None
    physics: PhysicsSpec = Field(default_factory=PhysicsSpec)
    kpoints: KpointsSpec = Field(default_factory=KpointsSpec)
    pseudo: PseudoSpec = Field(default_factory=PseudoSpec)
    tuning: TuningSpec = Field(default_factory=TuningSpec)
    runtime: RuntimeSpec = Field(default_factory=RuntimeSpec)
    workflow: WorkflowSpec = Field(default_factory=WorkflowSpec)
    overrides: dict[str, Any] = Field(default_factory=dict)
    code_native: CalcCodeNative = Field(default_factory=CalcCodeNative)
    provenance: Provenance = Field(default_factory=Provenance)
    ase_params: dict[str, Any] = Field(default_factory=dict)
    openmx_template: str | None = None

    @model_validator(mode="before")
    @classmethod
    def migrate_v03_fields(cls, value: Any) -> Any:
        """Accept a v0.3 payload without retaining leaked fields in v0.4."""
        if not isinstance(value, dict):
            return value
        value = dict(value)
        if "calc_class" not in value:
            return value
        ionic = value.pop("ionic", None) or {}
        algo = value.pop("electronics_algo", None) or {}
        physics = value.pop("physics", None) or {}
        calc_class = value.pop("calc_class")
        value["task"] = _legacy_task(calc_class, ionic)
        value["physics"] = cls._migrate_v03_physics(physics)
        if physics.get("charge") is not None:
            # v0.3 overloaded physics.charge with an absolute NELECT count.
            value["physics"]["charge_q"] = 0.0
        if calc_class == "scf_metal":
            value["physics"].setdefault("smearing", {})["mode"] = "metal"
        value["physics"]["max_ionic_steps"] = ionic.get("max_steps")
        if ionic.get("force_crit_eV_A") is not None:
            value["physics"]["force_crit_eV_A"] = ionic["force_crit_eV_A"]
        native = dict(value.get("code_native") or {})
        vasp = dict(native.get("vasp") or {})
        old_smearing = physics.get("smearing") or {}
        if old_smearing.get("ismear") is not None:
            vasp.setdefault("ISMEAR", old_smearing["ismear"])
        for source, target in (
            (physics, ("ispin",)),
            (ionic, ("ibrion", "isif")),
            (algo, ("vasp_algo",)),
        ):
            for key in target:
                tag = "ALGO" if key == "vasp_algo" else key.upper()
                if source.get(key) is not None:
                    vasp.setdefault(tag, source[key])
        native["vasp"] = vasp
        value["code_native"] = native
        if value.get("physics", {}).get("xc"):
            value["physics"]["xc"] = str(value["physics"]["xc"]).lower()
        return value

    @staticmethod
    def _migrate_v03_physics(physics: dict[str, Any]) -> dict[str, Any]:
        physics = dict(physics)
        old_smearing = dict(physics.pop("smearing", None) or {})
        old_smearing.pop("ismear", None)
        if old_smearing.get("method"):
            old_smearing = dict(old_smearing)
            method = str(old_smearing["method"]).lower()
            if method in {"mp", "mp2"}:
                old_smearing["mode"] = "metal"
            elif method in {"gaussian", "fermi", "tetrahedron", "tetrahedron_blochl"}:
                old_smearing["mode"] = method
        physics["smearing"] = old_smearing
        spin_mode = physics.pop("spin", None) or "off"
        nupdown = physics.pop("nupdown", None)
        spin: dict[str, Any] = {"mode": _normalize_spin_mode(spin_mode)}
        if nupdown is not None:
            spin["nupdown"] = nupdown
        physics["spin"] = spin
        if physics.get("xc"):
            physics["xc"] = str(physics["xc"]).lower()
        elif "xc" in physics and physics["xc"] is None:
            physics.pop("xc")
        return physics

    def to_envelope(self) -> dict[str, Any]:
        """Serialize the v0.4 payload with its explicit version envelope."""
        return {
            "_version": self.version,
            "data": self.model_dump(by_alias=True, exclude_none=False),
        }

    @classmethod
    def from_envelope(cls, raw: dict[str, Any]) -> "CalcIR":
        data = raw.get("data", raw)
        version = raw.get("_version", data.get("version"))
        if version == "0.3.0" or data.get("schema") == IR_SCHEMA:
            return cls.from_semantic_v03(data)
        if version not in (None, CALC_IR_VERSION):
            raise ValueError(f"unsupported CalcIR version: {version!r}")
        return cls.model_validate(data)

    @classmethod
    def from_semantic_v03(cls, ir_v03: dict[str, Any]) -> "CalcIR":
        """Migrate the legacy SemanticIR model or its serialized payload."""
        if isinstance(ir_v03, SemanticIR):
            ir_v03 = ir_v03.model_dump(by_alias=True)
        data = dict(ir_v03)
        if data.get("schema") == CALC_IR_SCHEMA:
            return cls.model_validate(data)
        data["schema"] = CALC_IR_SCHEMA
        data["version"] = CALC_IR_VERSION
        data.setdefault("provenance", {})
        data["provenance"] = dict(data["provenance"])
        data["provenance"]["notes"] = list(data["provenance"].get("notes") or []) + [
            "migrated from SemanticIR v0.3.0"
        ]
        # v0.3 used NELECT in physics.charge: preserve it as native NELECT,
        # never reinterpret an absolute electron count as net charge.
        old_physics = data.get("physics") or {}
        if old_physics.get("charge") is not None:
            native = dict(data.get("code_native") or {})
            native["vasp"] = dict(native.get("vasp") or {})
            native["vasp"].setdefault("NELECT", old_physics["charge"])
            data["code_native"] = native
        return cls.model_validate(data)

    @classmethod
    def from_calc_spec(cls, spec: dict[str, Any]) -> "CalcIR":
        """Bridge a vasp_guard CalcSpec dict into code-neutral intent."""
        data = dict(spec)
        physics = dict(data.pop("physics", None) or {})
        for key in ("xc", "vdw", "spin", "dft_u", "charge", "accuracy",
                    "cutoff_eV", "ediff_eV", "max_scf", "smearing",
                    "ldauprint", "gga_compat"):
            if key in data:
                physics[key] = data.pop(key)
        # GGA aliases are accepted for INCAR-derived / bridge callers.
        if "gga" in data:
            physics["xc"] = _xc_from_gga(data.pop("gga"))
        elif "GGA" in data:
            physics["xc"] = _xc_from_gga(data.pop("GGA"))
        elif physics.get("xc") is not None:
            physics["xc"] = _xc_from_gga(physics["xc"])
        if "charge_q" in data:
            physics["charge_q"] = data.pop("charge_q")
        if "potcar" in data:
            data["pseudo"] = data.pop("potcar")
        native_vasp = dict((data.get("code_native") or {}).get("vasp") or {})
        smearing_cfg = physics.get("smearing")
        if isinstance(smearing_cfg, dict) and smearing_cfg.get("ismear") is not None:
            native_vasp["ISMEAR"] = smearing_cfg["ismear"]
            physics["smearing"] = dict(smearing_cfg)
            physics["smearing"].pop("ismear", None)
        if isinstance(data.get("smearing"), dict) and data["smearing"].get("ismear") is not None:
            native_vasp["ISMEAR"] = data["smearing"]["ismear"]
            data["smearing"] = dict(data["smearing"])
            data["smearing"].pop("ismear", None)
        if "nelect" in data:
            native_vasp["NELECT"] = data.pop("nelect")
        if "n elect" in data:
            native_vasp["NELECT"] = data.pop("n elect")
        if "NELECT" in data:
            native_vasp["NELECT"] = data.pop("NELECT")
        for leaked in ("ispin", "ibrion", "isif", "vasp_algo", "algo"):
            if leaked in data:
                tag = "ALGO" if leaked in {"vasp_algo", "algo"} else leaked.upper()
                native_vasp[tag] = data.pop(leaked)
        if native_vasp:
            native = dict(data.get("code_native") or {})
            native["vasp"] = native_vasp
            data["code_native"] = native
        data["physics"] = physics
        data.setdefault("provenance", {})
        data["provenance"] = dict(data["provenance"])
        data["provenance"].setdefault("source_code", "vasp")
        data["provenance"]["unmapped"] = list(data["provenance"].get("unmapped") or [])
        data["schema"] = CALC_IR_SCHEMA
        data["version"] = CALC_IR_VERSION
        # Unknown axes are recorded, not silently discarded or made overrides.
        known = {
            "schema", "version", "system", "task", "structure_ref", "physics",
            "kpoints", "pseudo", "tuning", "runtime", "workflow", "overrides",
            "code_native", "provenance", "ase_params", "openmx_template",
        }
        for key in list(data):
            if key not in known:
                data["provenance"].setdefault("unmapped", []).append(str(key))
                del data[key]
        return cls.model_validate(data)

    def to_calc_spec(self) -> dict[str, Any]:
        """Project back to a CalcSpec-shaped dict without merging snapshots.

        In particular, native NELECT is not converted into ``charge``: the
        neutral electron count is only knowable with the actual POTCAR set.
        """
        payload = self.model_dump(by_alias=True, exclude_none=True)
        payload.pop("schema")
        payload.pop("version")
        native = payload.pop("code_native")
        native_vasp = dict(native.get("vasp") or {})
        if "NELECT" in native_vasp:
            payload["nelect"] = native_vasp["NELECT"]
        # Native restoration context is explicitly separate from compile input.
        payload["code_native"] = native
        return payload
