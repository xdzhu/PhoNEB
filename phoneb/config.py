"""Configuration and calculator-free preparation for PhoNEB runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Mapping

import numpy as np
from ase.io import read, write

from .backends import get_backend_spec
from .path import interpolate, validate_path_geometry
from .band import CellBoundary, cell_options
from .epitaxial_boundary import _load_clamped_run_boundary, _validate_clamped_run_options
from .optimizer_registry import get_optimizer_spec
from .phonons import prepare_stages
from .provenance import endpoint_structure_record


def resolve_climb(climb, after):
    if climb is not None and type(climb) is not bool:
        raise ValueError("climb must be boolean")
    if after is not None:
        if type(after) is not int or after < 0:
            raise ValueError("climb_after must be a non-negative integer")
        if climb is False:
            raise ValueError("climb=False conflicts with climb_after")
        return True
    return bool(climb)


def _text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"config field {field_name!r} must be a non-empty string")
    return value


def _integer(value: object, field_name: str) -> int:
    if type(value) is not int:
        raise ValueError(f"config field {field_name!r} must be an integer")
    return value


def _number(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"config field {field_name!r} must be a number")
    try:
        return float(value)
    except OverflowError as exc:
        raise ValueError(f"config field {field_name!r} exceeds the numeric range") from exc


def _boolean(value: object, field_name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"config field {field_name!r} must be a boolean")
    return value


def _validate_calculator(calculator):
    if not isinstance(calculator, Mapping):
        raise ValueError("calculator must be a mapping")
    extra_calculator = set(calculator) - {
        "kind", "symbol", "parameters", "command", "factory_kwargs"
    }
    if extra_calculator:
        raise ValueError(
            f"unknown calculator field(s): {', '.join(sorted(extra_calculator))}"
        )
    for key in ("kind", "symbol"):
        if calculator.get(key) is not None:
            _text(calculator[key], f"calculator.{key}")
    if calculator.get("command") is not None and not isinstance(calculator["command"], str):
        raise ValueError("calculator.command must be a string")
    for key in ("parameters", "factory_kwargs"):
        if not isinstance(calculator.get(key, {}), dict):
            raise ValueError(f"calculator.{key} must be a mapping")


@dataclass(frozen=True)
class RunConfig:
    """Resolved run settings and the defaults shared by the file and CLI readers."""

    backend: str
    initial: Path
    final: Path
    workdir: Path
    n_images: int = 7
    fmax_ev_per_angstrom: float = 0.10
    k: float = 0.20
    pressure_gpa: float = 0.0
    cell: str | None = None
    fixed_axes: str | None = None
    allow_tilt: bool = False
    cell_mode: str | None = None
    cell_scale_A: float | None = None
    clamped_plane_reference: Path | None = None
    clamped_allow_tilt: bool | None = None
    cell_interpolation: str | None = None
    mapping: str = "auto"
    mic: bool = True
    align_cells: bool | None = None
    align_translation: bool = True
    minimum_distance: float | None = None
    maximum_deformation: float | None = None
    climb: bool | None = None
    climb_after: int | None = None
    optimizer: str = "FIRE"
    steps: int = 300
    image_workers: int = 0
    image_retries: int = 0
    candidate_step_retries: int = 0
    maxstep: float | None = None
    maximum_cell_step: float | None = None
    minimum_endpoint_separation: float | None = None
    endpoint_static_summary: Path | None = None
    release: dict | None = None
    calculator: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        get_backend_spec(self.backend)
        object.__setattr__(self, "optimizer", get_optimizer_spec(self.optimizer).name)
        if self.release is not None and self.climb is False:
            raise ValueError("release always runs CI. Remove climb or set it true")
        object.__setattr__(self, "climb", resolve_climb(
            True if self.release is not None else self.climb, self.climb_after))
        if self.release is not None:
            self._validate_release()
        if self.n_images < 3:
            raise ValueError("n_images must include two endpoints and one interior image")
        if not math.isfinite(self.fmax_ev_per_angstrom) or self.fmax_ev_per_angstrom <= 0:
            raise ValueError("fmax_ev_per_angstrom must be finite and positive")
        if not math.isfinite(self.k) or self.k <= 0:
            raise ValueError("k must be finite and positive")
        if not math.isfinite(self.pressure_gpa):
            raise ValueError("pressure_gpa must be finite")
        self._resolve_cell()
        if self.mapping not in {"identity", "auto"}:
            raise ValueError("mapping must be 'identity' or 'auto'")
        if self.steps < 1:
            raise ValueError("steps must be positive")
        if any(value < 0 for value in (
            self.image_workers, self.image_retries, self.candidate_step_retries
        )):
            raise ValueError("image worker and retry counts must be non-negative")
        for name in ("maxstep", "maximum_cell_step", "minimum_endpoint_separation",
                     "minimum_distance", "maximum_deformation"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive when provided")

    def _validate_release(self) -> None:
        spec = self.release
        required = {"reference", "phonopy_npz", "stages"}
        if (not isinstance(spec, dict) or not required.issubset(spec)
                or set(spec) - required - {"complete_endpoint", "pre_fmax", "pre_steps"}):
            raise ValueError("release requires reference, phonopy_npz and stages")
        for name in ("reference", "phonopy_npz"):
            _text(spec[name], name)
        if not isinstance(spec["stages"], list) or not spec["stages"] or any(
            stage != "all" and not isinstance(stage, list) for stage in spec["stages"]
        ):
            raise ValueError("provide release.stages as cumulative lists ending optionally in 'all'")
        _boolean(spec.get("complete_endpoint", False), "complete_endpoint")
        pre_tol = _number(spec.get("pre_fmax", .1), "pre_fmax")
        if not math.isfinite(pre_tol) or pre_tol <= 0 or _integer(spec.get("pre_steps", 50), "pre_steps") <= 0:
            raise ValueError("positive pre_fmax and pre_steps required")
        if (self.optimizer != "FIRE" or self.climb_after is not None or self.clamped_plane_reference
                or self.maximum_cell_step is not None or self.candidate_step_retries):
            raise ValueError("release uses ordinary + climbing FIRE. Use fixed_axes for partial cells.")

    def _resolve_cell(self) -> None:
        if self.cell_mode is not None and self.cell is not None:
            raise ValueError("specify cell or legacy cell_mode, not both")
        if self.cell_mode not in (None, "full", "fixed"):
            raise ValueError("legacy cell_mode must be full or fixed")
        choice = self.cell
        if choice is None:
            choice = "fixed" if self.cell_mode == "fixed" else "unfixed"
        cell = cell_options(choice, self.fixed_axes, self.allow_tilt, self.pressure_gpa)
        object.__setattr__(self, "cell", cell)
        if self.clamped_plane_reference is not None and (self.fixed_axes or cell == "fixed"):
            raise ValueError("choose fixed_axes or a clamped-plane reference")
        if self.align_cells is None:
            object.__setattr__(self, "align_cells", not self.fixed_axes)
        if self.cell_interpolation is None:
            object.__setattr__(self, "cell_interpolation", "linear" if self.fixed_axes else "log_strain")
        if self.fixed_axes and (self.align_cells or self.cell_interpolation != "linear"):
            raise ValueError("fixed_axes requires align_cells false and linear cell_interpolation")
        if self.cell_interpolation not in {"linear", "log_strain"}:
            raise ValueError("cell_interpolation must be 'linear' or 'log_strain'")
        _boolean(self.align_cells, "align_cells")
        _validate_clamped_run_options(
            reference=self.clamped_plane_reference, allow_tilt=self.clamped_allow_tilt,
            cell_scale_A=self.cell_scale_A, cell_mode="full" if cell == "unfixed" else "fixed",
            align_cells=self.align_cells, cell_interpolation=self.cell_interpolation,
        )
        if not self.align_cells and self.cell_interpolation != "linear":
            raise ValueError("align_cells false requires cell_interpolation linear")

    @classmethod
    def from_file(cls, path: str | Path) -> "RunConfig":
        source = Path(path).expanduser().resolve()
        data = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("PhoNEB config must be a JSON object")
        if type(data.get("schema_version")) is not int or data["schema_version"] != 1:
            raise ValueError("config schema_version must be 1")
        unknown = set(data) - set(cls.__dataclass_fields__) - {"schema_version"}
        if unknown:
            raise ValueError(f"unknown config field(s): {', '.join(sorted(unknown))}")
        # Parse only supplied fields. RunConfig owns defaults, including the
        # alignment and interpolation choices that depend on fixed_axes.
        del data["schema_version"]
        base = source.parent

        def path_value(value, key):
            return (base / _text(value, key)).resolve()

        for key in ("initial", "final", "workdir"):
            data[key] = path_value(data.get(key), key)
        _validate_calculator(data.get("calculator", {}))
        release = data.get("release")
        if release is not None:
            if not isinstance(release, dict):
                raise ValueError("release must be a mapping")
            for key in ("reference", "phonopy_npz"):
                release[key] = str(path_value(release.get(key), key))

        _text(data.get("backend"), "backend")

        def option(key, parse, *, nullable=False):
            if key in data and not (nullable and data[key] is None):
                data[key] = parse(data[key], key)

        # Preserve the first reported error for files with several bad fields.
        option("n_images", _integer)
        option("fmax_ev_per_angstrom", _number)
        option("k", _number)
        option("pressure_gpa", _number)
        option("cell", _text)
        option("allow_tilt", _boolean)
        option("cell_mode", _text)
        option("cell_scale_A", _number, nullable=True)
        option("clamped_plane_reference", path_value, nullable=True)
        option("clamped_allow_tilt", _boolean, nullable=True)
        option("cell_interpolation", _text)
        option("mapping", _text)
        option("mic", _boolean)
        option("align_cells", _boolean)
        option("align_translation", _boolean)
        option("minimum_distance", _number, nullable=True)
        option("maximum_deformation", _number, nullable=True)
        option("climb", _boolean)
        option("climb_after", _integer, nullable=True)
        option("optimizer", _text)
        option("steps", _integer)
        option("image_workers", _integer)
        option("image_retries", _integer)
        option("candidate_step_retries", _integer)
        option("maxstep", _number, nullable=True)
        option("maximum_cell_step", _number, nullable=True)
        option("minimum_endpoint_separation", _number, nullable=True)
        option("endpoint_static_summary", path_value, nullable=True)
        return cls(**data)

    def validate_execution(self) -> None:
        """Only execution requires a runnable calculator specification."""
        calculator = self.calculator
        _validate_calculator(calculator)
        kind = calculator.get("kind")
        symbol = calculator.get("symbol")
        if (kind not in {"ase_class", "factory"} or not isinstance(symbol, str)
                or ":" not in symbol or not all(symbol.split(":", 1))):
            raise ValueError("calculator.kind must be ase_class or factory, with an explicit module:attribute symbol")
        command = calculator.get("command")
        if self.backend != "ase" and not (command and command.strip()):
            raise ValueError("named DFT backends require an explicit calculator.command")
        factory_kwargs = calculator.get("factory_kwargs", {})
        if set(factory_kwargs) & {"parameters", "command"}:
            raise ValueError("factory_kwargs must not override parameters or command")

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result.pop("cell_mode")
        for key in ("initial", "final", "workdir"):
            result[key] = str(result[key])
        for key in ("endpoint_static_summary", "clamped_plane_reference"):
            if result[key] is not None:
                result[key] = str(result[key])
        return result


def _check_workdir_layout(workdir: Path) -> None:
    """Avoid mixing a new run with outputs written under earlier filenames."""
    if any((workdir / name).exists() for name in (
        "initial-vcneb.traj", "vcneb_summary.json", "vcneb_preflight.json",
        "vcneb.traj", "vcneb.opt.log", "varneb_preflight.json",
    )):
        raise FileExistsError("previous run format detected; use a new workdir")


def check_fresh_run(workdir: Path):
    _check_workdir_layout(workdir)
    if (any(workdir.glob("image_[0-9]*")) or any(workdir.glob("stage_*")) or
            any((workdir / name).exists() for name in (
                "phoneb.opt.log", "phoneb.traj", "phoneb_summary.json", "ase_static_summary.json",
                "image_cache", "snapshots", "phoneb_failure.json",
            ))):
        raise FileExistsError("workdir contains a previous execution. Choose a new workdir.")
    previous = workdir / "phoneb_run_preflight.json"
    if previous.exists() and json.loads(previous.read_text(encoding="utf-8")).get(
            "calculator_validation") == "runtime_instantiated":
        raise FileExistsError("workdir contains a previous execution. Choose a new workdir.")


@dataclass
class PreparedRun:
    """An effective image chain and its boundary, with optional file provenance.

    In memory, config, report_path and file-based geometry diagnostics are absent.
    """
    config: RunConfig
    report_path: Path
    initial: object
    final: object
    images: list
    boundary: object
    boundary_record: dict
    geometry: dict
    phonons: tuple | None = None

    @classmethod
    def from_images(cls, images, *, cell, fixed_axes=None, allow_tilt=False, pressure_gpa=0.0):
        """Use the caller's images as-is, without remapping, interpolation or I/O."""
        boundary = CellBoundary.from_images(images, cell, fixed_axes, allow_tilt, pressure_gpa)
        return cls(config=None, report_path=None, initial=images[0], final=images[-1],
                   images=images, boundary=boundary, boundary_record=boundary.report(),
                   geometry=None)


def prepare_run(path: str | Path) -> tuple[RunConfig, Path]:
    config = RunConfig.from_file(path)
    return config, prepare(config).report_path


def _endpoint_boundary(initial, final, config, *, allow_tilt, cell_scale):
    boundary, boundary_record = _load_clamped_run_boundary(
        [initial, final], reference=config.clamped_plane_reference,
        allow_tilt=allow_tilt, cell_scale_A=cell_scale,
    )
    if boundary is None:
        boundary = CellBoundary.from_images([initial, final], config.cell, config.fixed_axes,
                                            config.allow_tilt, config.pressure_gpa)
        boundary_record = boundary.report()
    return boundary, boundary_record


def _path_geometry(images, config, cell_scale):
    return validate_path_geometry(
        images, cell_scale=cell_scale, minimum_distance=config.minimum_distance,
        maximum_deformation=config.maximum_deformation,
        minimum_endpoint_separation=config.minimum_endpoint_separation,
    )


def _interpolate(initial, final, config, *, align_cells):
    return interpolate(
        initial,
        final,
        config.n_images,
        align_cells=align_cells,
        mic=config.mic,
        cell_interpolation=config.cell_interpolation,
        mapping=None if config.mapping == "identity" else "auto",
        align_translation=config.align_translation,
        minimum_distance=config.minimum_distance,
        maximum_deformation=config.maximum_deformation,
    )


def _same_chain(saved_images, images):
    return len(saved_images) == len(images) and all(
        old.get_chemical_symbols() == new.get_chemical_symbols()
        and np.array_equal(old.pbc, new.pbc)
        and np.allclose(old.cell.array, new.cell.array, atol=1e-12, rtol=0.0)
        and np.allclose(old.positions, new.positions, atol=1e-12, rtol=0.0)
        for old, new in zip(saved_images, images)
    )


def prepare(config: RunConfig) -> PreparedRun:
    """Build and persist a calculator-free initial path from a JSON config."""

    check_fresh_run(config.workdir)
    initial, final = read(config.initial), read(config.final)
    initial_symbols = initial.get_chemical_symbols()
    final_symbols = final.get_chemical_symbols()
    if config.mapping == "identity" and initial_symbols != final_symbols:
        raise ValueError("identity mapping requires identical endpoint atom order/species")
    if sorted(initial_symbols) != sorted(final_symbols):
        raise ValueError("endpoint compositions differ; automatic mapping cannot reconcile them")
    boundary, boundary_record = _endpoint_boundary(
        initial, final, config, allow_tilt=config.clamped_allow_tilt, cell_scale=config.cell_scale_A,
    )
    images = _interpolate(initial, final, config, align_cells=config.align_cells)
    if isinstance(boundary, CellBoundary):
        boundary.validate(images)
    else:
        boundary.validate_images(images)
    geometry = _path_geometry(images, config, config.cell_scale_A)
    phonons = None
    if config.release:
        from .phonons import GammaModes

        spec = config.release
        reference = read(spec["reference"])
        modes = GammaModes.from_phonopy_npz(spec["phonopy_npz"], reference=reference)
        stages = prepare_stages(images, reference, modes, spec["stages"], boundary,
                                spec.get("complete_endpoint", False), 0.1)
        phonons = reference, stages
    config.workdir.mkdir(parents=True, exist_ok=True)
    trajectory = config.workdir / "initial-phoneb.traj"
    report = {
        "status": "prepared",
        "calculator_attached": False,
        "mechanical_boundary": boundary_record,
        "config": config.to_dict(),
        "endpoint_structures": {
            "initial": endpoint_structure_record(initial),
            "final": endpoint_structure_record(final),
        },
        "initial_path_geometry": geometry,
        "trajectory": str(trajectory),
    }
    if phonons:
        report["release_reference"] = endpoint_structure_record(reference)
        report["release_frequencies_cm1"] = modes.frequencies_cm1.tolist()
        report["release_modes_sha256"] = sha256(modes.eigenvectors.tobytes()).hexdigest()
        report["release_stages"] = [info for _, info in stages]
    report_path = config.workdir / "phoneb_preflight.json"
    prepared = PreparedRun(config, report_path, initial, final, images, boundary, boundary_record, geometry, phonons)
    _save_prepared(trajectory, report_path, images, report)
    return prepared


def _save_prepared(trajectory, report_path, images, report):
    if trajectory.exists() or report_path.exists():
        if not trajectory.is_file() or not report_path.is_file():
            raise FileExistsError("prepared workdir is incomplete; refusing to overwrite it")
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        saved_images = read(trajectory, index=":")
        if previous != report or not _same_chain(saved_images, images):
            raise FileExistsError("prepared path or preflight differs; choose a new workdir")
        return
    write(trajectory, images)
    temporary = report_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(report_path)


__all__ = ["RunConfig", "prepare", "prepare_run", "PreparedRun"]
