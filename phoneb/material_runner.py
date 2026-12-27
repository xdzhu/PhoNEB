"""Run a material variable-cell NEB path through any ASE calculator or PhoNEB factory.

This is the calculator-agnostic production driver.  Use ``--calculator`` for
an ASE calculator class with JSON-serializable constructor parameters, or
``--factory`` for a PhoNEB/specialized ASE factory (for example CP2K, QE,
ABINIT, or LAMMPS) and pass backend-only keyword arguments through
``--factory-kwargs``.  Endpoints are fixed and evaluated once by the VCNEB
controller; only interior images are sent to the threaded executor.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib
import json
import math
from pathlib import Path

import numpy as np
from ase.io import read, write

from .band import CellBoundary
from .backends import attach_image_calculators, make_ase_calculator_factory
from .calculator import validate_image_calculators
from .core import VCNEB
from .provenance import endpoint_structure_record, validate_static_endpoint_identity
from .periodic_path import validate_periodic_path_lift
from .config import (
    PreparedRun, RunConfig, _endpoint_boundary, _interpolate, _path_geometry, _same_chain,
    check_fresh_run, resolve_climb,
)
from .workflow import Result, _solve, execute_stages
from .executor import ThreadedCalculatorExecutor
from .epitaxial_boundary import _validate_clamped_run_options
from .mode_subspace import _vcneb_x, load_vcneb_subspace_artifact


def _load_symbol(spec: str):
    if ":" not in spec:
        raise ValueError("symbol must use module:attribute form")
    module_name, attribute = spec.split(":", 1)
    if not module_name or not attribute:
        raise ValueError(f"invalid symbol specification {spec!r}")
    try:
        return getattr(importlib.import_module(module_name), attribute)
    except (ImportError, AttributeError) as exc:
        raise ValueError(f"cannot load calculator.symbol {spec!r}: {exc}") from exc


def _json_object(value: str | None, *, inline: bool = False) -> dict:
    if value is None:
        return {}
    payload = json.loads(value if inline else Path(value).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON object expected in {value if not inline else 'inline JSON'}")
    return payload


def _validate_static_endpoint_identity(summary_path: str | Path, images) -> dict:
    """Require the static gate to describe the effective VCNEB endpoints.

    Atom mapping and translation alignment can change the structures that the
    calculator actually sees.  A static calculation of the source files is
    therefore not a valid gate unless its endpoint hashes match the mapped,
    aligned band endpoints exactly.
    """

    summary_path = Path(summary_path).resolve()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    report = validate_static_endpoint_identity(summary, images)
    report["summary"] = str(summary_path)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", required=True)
    parser.add_argument("--final", required=True)
    seed_group = parser.add_mutually_exclusive_group()
    seed_group.add_argument(
        "--resume-snapshot",
        default=None,
        help="complete chain snapshot to resume from in a new work directory",
    )
    seed_group.add_argument(
        "--initial-chain",
        help="raw seed chain: a global mode artifact may project it; clamped planes reject incompatible seeds",
    )
    parser.add_argument(
        "--subspace-artifact",
        help="audited global VCNEB mode-subspace JSON, independent of calculator backend",
    )
    parser.add_argument(
        "--subspace-artifact-sha256",
        help="pin the exact subspace artifact bytes; required for a production subspace run",
    )
    parser.add_argument("--workdir", required=True)
    parser.add_argument(
        "--summary-format", choices=("json", "brief"), default="json",
        help="stdout summary style; full JSON is always saved in the workdir",
    )
    parser.add_argument("--n-images", type=int, default=RunConfig.n_images)
    parser.add_argument("--fmax", type=float, default=RunConfig.fmax_ev_per_angstrom)
    parser.add_argument("--steps", type=int, default=RunConfig.steps)
    parser.add_argument("--k", type=float, default=RunConfig.k)
    parser.add_argument("--pressure-gpa", type=float, default=RunConfig.pressure_gpa)
    cell = parser.add_mutually_exclusive_group()
    cell.add_argument("--cell", choices=("unfixed", "variable", "fixed"))
    cell.add_argument("--cell-mode", choices=("full", "fixed"), help=argparse.SUPPRESS)
    parser.add_argument("--fixed-axes", choices=("c", "ab"))
    parser.add_argument("--allow-tilt", action="store_true")
    parser.add_argument("--optimizer", default=RunConfig.optimizer)
    parser.add_argument("--cell-scale", type=float, default=None,
                        help="explicit generalized-coordinate cell scale in Angstrom")
    parser.add_argument("--clamped-plane-reference", default=None,
                        help="structure file prescribing fixed cell rows 0/1; never inferred")
    parser.add_argument("--clamped-allow-tilt", choices=("true", "false"), default=None,
                        help="explicitly release row-2 tilts (true) or only its normal length (false)")
    parser.add_argument("--maxstep", type=float, default=None)
    parser.add_argument("--image-workers", type=int, default=RunConfig.image_workers)
    parser.add_argument("--image-retries", type=int, default=RunConfig.image_retries)
    parser.add_argument(
        "--candidate-step-retries",
        type=int,
        default=RunConfig.candidate_step_retries,
        help="FIRE geometry backtracking retries before an electronic evaluation",
    )
    parser.add_argument("--command", default=None)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--calculator", help="ASE class/factory as module:attribute")
    group.add_argument("--factory", help="PhoNEB factory as module:attribute")
    parameters_group = parser.add_mutually_exclusive_group()
    parameters_group.add_argument("--parameters", default=None, help="JSON calculator parameter file")
    parameters_group.add_argument("--parameters-json", default=None, help="inline JSON calculator parameters")
    factory_group = parser.add_mutually_exclusive_group()
    factory_group.add_argument("--factory-kwargs", default=None, help="JSON factory-only keyword file")
    factory_group.add_argument("--factory-kwargs-json", default=None, help="inline JSON factory-only keywords")
    parser.add_argument("--config-source", default=None, help="source JSON configuration for provenance")
    parser.add_argument("--backend-label", default=None, help="declared backend name from config")
    parser.add_argument(
        "--endpoint-static-summary",
        default=None,
        help="static endpoint summary whose structure hashes must match the effective band endpoints",
    )
    climb_group = parser.add_mutually_exclusive_group()
    climb_group.add_argument("--climb", action="store_true", help="Enable climbing image explicitly")
    climb_group.add_argument("--no-climb", action="store_true", help="use ordinary NEB")
    parser.add_argument("--climb-after", type=int, default=None, help="Enable climbing image after this many ordinary-NEB steps")
    parser.add_argument("--mic", action="store_true", help="minimum-image endpoint interpolation; supplied chains are not implicitly unwrapped")
    parser.add_argument("--require-continuous-periodic-lift", action="store_true",
                        help="reject supplied wrapped-coordinate jumps under an explicit short-adjacent-step convention; never modify the path")
    parser.add_argument("--cell-interpolation", choices=("linear", "log_strain"))
    parser.add_argument("--mapping", choices=("identity", "auto"), default=RunConfig.mapping)
    parser.add_argument(
        "--no-align-cells",
        action="store_true",
        help="preserve the endpoint cell frames instead of removing a global rotation",
    )
    parser.add_argument("--align-translation", action="store_true")
    parser.add_argument("--minimum-distance", type=float, default=None)
    parser.add_argument("--maximum-deformation", type=float, default=None)
    parser.add_argument(
        "--minimum-endpoint-separation",
        type=float,
        default=None,
        help="reject a nearly identical endpoint pair before DFT (extended-coordinate Angstrom)",
    )
    parser.add_argument(
        "--maximum-cell-step",
        type=float,
        default=None,
        help="maximum relative Frobenius cell deformation per optimizer step",
    )
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument(
        "--static-only",
        action="store_true",
        help="evaluate the fixed endpoints once and write ase_static_summary.json",
    )
    parser.add_argument(
        "--static-endpoints",
        choices=("both", "initial", "final"),
        default="both",
        help="endpoints evaluated by --static-only (default: both)",
    )
    args = parser.parse_args(argv)
    args.cell = args.cell or ("fixed" if args.cell_mode == "fixed" else "unfixed")
    args.cell_mode = "fixed" if args.cell == "fixed" else "full"
    if args.fixed_axes:
        args.no_align_cells = True
    if args.cell_interpolation is None:
        args.cell_interpolation = "linear" if args.fixed_axes else "log_strain"
    return args


def _climb_enabled(args: argparse.Namespace) -> bool:
    return resolve_climb(False if args.no_climb else (args.climb or None), args.climb_after)


def main(argv: list[str] | None = None, *, symbol_loader=None) -> None:
    execute(parse_args(argv), symbol_loader=symbol_loader)


@dataclass(frozen=True)
class _Execution:
    """Resolved runtime options whose names or defaults differ between the two CLIs."""
    calculator: str | None
    factory: str | None
    command: str | None
    backend_label: str | None
    config_source: Path | str | None
    summary_format: str
    optimizer: str
    image_workers: int
    image_retries: int
    cell_scale: float | None
    fmax: float
    climb: bool
    align_cells: bool
    resume_snapshot: str | None = None
    initial_chain: str | None = None
    validate_only: bool = False

    @classmethod
    def from_cli(cls, args):
        return cls(
            calculator=args.calculator, factory=args.factory, command=args.command,
            backend_label=args.backend_label, config_source=args.config_source,
            summary_format=args.summary_format, optimizer=args.optimizer,
            image_workers=args.image_workers, image_retries=args.image_retries,
            cell_scale=args.cell_scale, fmax=args.fmax, climb=_climb_enabled(args),
            align_cells=not args.no_align_cells, resume_snapshot=args.resume_snapshot,
            initial_chain=args.initial_chain, validate_only=args.validate_only,
        )


def execute_config(prepared: PreparedRun, *, source: Path, full_summary=False):
    """Pass typed settings and the prepared chain directly to the runner."""
    config = prepared.config
    calc = config.calculator
    runtime = _Execution(
        calculator=calc["symbol"] if calc["kind"] == "ase_class" else None,
        factory=calc["symbol"] if calc["kind"] == "factory" else None,
        command=calc.get("command") or None, backend_label=config.backend,
        config_source=source, summary_format="json" if full_summary else "brief",
        optimizer=config.optimizer, image_workers=config.image_workers,
        image_retries=config.image_retries, cell_scale=config.cell_scale_A,
        fmax=config.fmax_ev_per_angstrom, climb=config.climb, align_cells=config.align_cells,
    )
    return execute(runtime, prepared=prepared)


def _image_factory(args, parameters, factory_kwargs, load_symbol):
    if args.factory:
        builder = load_symbol(args.factory)
        runtime_factory_kwargs = dict(factory_kwargs)
        runtime_factory_kwargs["parameters"] = parameters
        if args.command is not None:
            runtime_factory_kwargs["command"] = args.command
        return builder(**runtime_factory_kwargs)
    calculator = load_symbol(args.calculator)
    return make_ase_calculator_factory(calculator, parameters=parameters, command=args.command)


def _executor(args, workdir, metadata):
    if not args.image_workers:
        return None
    parameters = metadata["calculator_parameters"]
    factory_kwargs = metadata["factory_kwargs"]
    require_stress = metadata["requires_stress"]
    cache_namespace = {"calculator": args.calculator, "factory": args.factory,
                       "parameters": parameters, "factory_kwargs": factory_kwargs,
                       "command": args.command, "backend_label": args.backend_label}
    if not require_stress:
        cache_namespace["cell_mode"] = "fixed"
    return ThreadedCalculatorExecutor(
        args.image_workers,
        max_retries=args.image_retries,
        manifest_path=workdir / "image_worker_manifest.jsonl",
        cache_dir=workdir / "image_cache",
        cache_namespace=json.dumps(cache_namespace, sort_keys=True),
        require_stress=require_stress,
    )


def _run_release(prepared, args, factory, metadata):
    config = prepared.config
    spec = config.release
    workdir = config.workdir
    reference, stages = prepared.phonons
    executor = _executor(args, workdir, metadata)

    def validate(images):
        prepared.boundary.validate(images)
        _path_geometry(images, config, args.cell_scale)

    records, bands = execute_stages(
        prepared.images, reference, stages, prepared.boundary,
        calculator_factory=factory, workdir=workdir, k=config.k, pressure_gpa=config.pressure_gpa,
        cell_scale=args.cell_scale, fmax=args.fmax, steps=config.steps,
        pre_fmax=spec.get("pre_fmax", .1), pre_steps=spec.get("pre_steps", 50),
        maxstep=config.maxstep or .05, image_executor=executor, validate_geometry=validate,
    )
    result = Result.from_stages(records, bands)
    last = result.stages[-1]
    metadata.update(
        status="converged", converged=result.converged, stages=records, release=spec,
        calculator_validation="per_stage", endpoint_evaluation_policy="fixed_per_stage",
        barrier_enthalpy_eV=result.barrier_eV, climbing_image_active_final=result.climb_active,
        reaction_enthalpy_eV=result.reaction_eV,
        final_max_generalized_force_eV_per_A=last["ci_fmax_eV_A"],
        image_enthalpies_eV=last["enthalpies_eV"],
    )
    _write_summary(workdir, args, metadata)
    return metadata


def _static_endpoints(args, images, workdir, metadata, require_stress):
    endpoint_indices = {
        "both": (0, len(images) - 1),
        "initial": (0,),
        "final": (len(images) - 1,),
    }[args.static_endpoints]
    endpoint_results = []
    for index in endpoint_indices:
        image = images[index]
        energy = float(image.get_potential_energy())
        forces = image.get_forces()
        stress = image.get_stress(voigt=False) if require_stress else None
        if not all(math.isfinite(float(value)) for value in forces.ravel()):
            raise RuntimeError(f"non-finite endpoint forces at image {index}")
        if stress is not None and not all(math.isfinite(float(value)) for value in stress.ravel()):
            raise RuntimeError(f"non-finite endpoint stress at image {index}")
        endpoint_results.append(
            {
                "index": index,
                "label": "initial" if index == 0 else "final",
                "energy_eV": energy,
                "max_force_eV_per_A": max(
                    math.sqrt(sum(float(value) ** 2 for value in row))
                    for row in forces
                ),
                "stress_eV_per_A3": None if stress is None else stress.tolist(),
                "stress_available": stress is not None,
                "n_atoms": len(image),
            }
        )
    static_summary = {
        **metadata,
        "status": "static_completed",
        "static_endpoints": endpoint_results,
        "endpoint_evaluation_policy": "fixed_cached_once",
    }
    (workdir / "ase_static_summary.json").write_text(
        json.dumps(static_summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(static_summary, indent=2, sort_keys=True))


def _project_artifact(args, workdir, images, cell_mask):
    artifact_path = Path(args.subspace_artifact).resolve()
    artifact_sha256 = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    if args.subspace_artifact_sha256 is not None and (
        len(args.subspace_artifact_sha256) != 64
        or args.subspace_artifact_sha256.lower() != artifact_sha256
    ):
        raise ValueError("subspace artifact SHA256 does not match the pinned digest")
    mode_basis, artifact = load_vcneb_subspace_artifact(
        artifact_path, images[0], images[-1],
    )
    mode_scale = float(artifact["cell_scale_A"])
    if cell_mask is not None and not np.allclose(
        mode_basis[3 * len(images[0]):, :], 0.0, atol=1e-12, rtol=0.0,
    ):
        raise ValueError("fixed-cell mode subspace must contain atomic directions only")
    unprojected = [image.copy() for image in images]
    projected = [image.copy() for image in images]
    VCNEB(
        projected, cell_scale=mode_scale, cell_mask=cell_mask, mode_basis=mode_basis,
        constraint_mode="subspace", k=args.k, climb=False,
    )
    first_cell = images[0].cell.array
    before = [_vcneb_x(image, first_cell, mode_scale) for image in unprojected]
    displacements = [float(np.linalg.norm(
        _vcneb_x(image, first_cell, mode_scale) - original
    )) for image, original in zip(projected, before)]
    if args.resume_snapshot is not None and max(displacements) > 1e-8:
        raise ValueError("resume snapshot is outside the declared global mode subspace")
    if args.resume_snapshot is None:
        raw_path = workdir / "initial-phoneb-unprojected.traj"
        if raw_path.exists():
            raise FileExistsError(f"refusing to replace raw initial chain: {raw_path}")
        write(raw_path, unprojected)
    images = projected
    geometry = _path_geometry(images, args, mode_scale)
    subspace_record = {
        "artifact": str(artifact_path),
        "artifact_sha256": artifact_sha256,
        "artifact_sha256_pinned": args.subspace_artifact_sha256 is not None,
        "subspace_kind": artifact["subspace_kind"],
        "reference_id": artifact["reference_id"],
        "n_directions": artifact["n_directions"],
        "cell_scale_A": mode_scale,
        "initial_projection_displacements_vcneb_A": displacements,
        "source_sha256": artifact["source_sha256"],
    }
    return images, mode_basis, mode_scale, geometry, subspace_record


def _metadata(args, settings, run, parameters, factory_kwargs, mode_scale,
              cell_mask, require_stress, endpoint_gate, periodic_lift_gate, subspace_record):
    boundary_record = run.boundary_record
    images = run.images
    cell_mode = "fixed" if settings.cell == "fixed" else "full"
    config_source = None if args.config_source is None else Path(args.config_source).resolve()
    return {
        "status": "preflight",
        "driver": "phoneb.material_runner",
        "calculator": args.calculator,
        "factory": args.factory,
        "calculator_parameters": parameters,
        "factory_kwargs": factory_kwargs,
        "backend_label": args.backend_label,
        "config_source": None if config_source is None else str(config_source),
        "config_source_sha256": None if config_source is None else hashlib.sha256(
            config_source.read_bytes()
        ).hexdigest(),
        "resume_snapshot": args.resume_snapshot,
        "initial_chain": args.initial_chain,
        "n_images": settings.n_images,
        "n_interior_images": settings.n_images - 2,
        "external_pressure_gpa": settings.pressure_gpa,
        "cell_mode": "partial" if settings.fixed_axes else cell_mode,
        "cell": boundary_record.get("cell", "fixed"),
        "fixed_axes": "ab" if boundary_record.get("kind") == "clamped_plane" else boundary_record["fixed_axes"],
        "mechanical_boundary": boundary_record,
        "cell_scale_A": mode_scale,
        "cell_mask": None if cell_mask is None else cell_mask.tolist(),
        "requires_stress": require_stress,
        "fmax_target_eV_per_A": args.fmax,
        "climbing_image_requested": args.climb,
        "climb_after_steps": settings.climb_after,
        "candidate_step_retries": settings.candidate_step_retries,
        "maximum_cell_step": settings.maximum_cell_step,
        "endpoint_evaluation_policy": "fixed_cached_once",
        "cell_interpolation": settings.cell_interpolation,
        "mapping": settings.mapping,
        "align_cells": args.align_cells,
        "align_translation": settings.align_translation,
        "endpoint_structures": {
            "initial": endpoint_structure_record(images[0]),
            "final": endpoint_structure_record(images[-1]),
        },
        "endpoint_static_identity_gate": endpoint_gate,
        "initial_path_geometry": run.geometry,
        "periodic_path_lift_gate": periodic_lift_gate,
        "mode_subspace": subspace_record,
        "calculator_validation": "not_instantiated_validate_only" if args.validate_only else "factory_configuration_only",
        "calculator_reports": [],
    }


def _validate_advanced(args):
    if args.n_images < 3 or args.image_workers < 0 or args.image_retries < 0:
        raise ValueError("n_images must be >=3 and worker/retry counts non-negative")
    if args.subspace_artifact_sha256 is not None and args.subspace_artifact is None:
        raise ValueError("--subspace-artifact-sha256 requires --subspace-artifact")
    if args.subspace_artifact is not None and not args.validate_only and args.subspace_artifact_sha256 is None:
        raise ValueError("production subspace runs require --subspace-artifact-sha256")
    if args.no_align_cells and args.cell_interpolation != "linear":
        raise ValueError("--no-align-cells requires --cell-interpolation linear")
    allow_tilt = None if args.clamped_allow_tilt is None else args.clamped_allow_tilt == "true"
    _validate_clamped_run_options(
        reference=args.clamped_plane_reference, allow_tilt=allow_tilt,
        cell_scale_A=args.cell_scale, cell_mode=args.cell_mode,
        align_cells=not args.no_align_cells, cell_interpolation=args.cell_interpolation,
    )
    if args.allow_tilt and args.fixed_axes != "ab":
        raise ValueError("allow_tilt requires fixed_axes ab")
    if args.fixed_axes and (args.clamped_plane_reference or args.cell_interpolation != "linear"):
        raise ValueError("fixed_axes requires linear interpolation without an external plane")
    if args.subspace_artifact is not None and (
        args.clamped_plane_reference is not None or args.cell_scale is not None or args.fixed_axes
    ):
        raise ValueError("global mode subspace cannot be combined with clamped plane or --cell-scale")
    return allow_tilt


def _prepare_advanced(args, workdir):
    """Load an interpolated, seeded or resumed chain without creating calculators."""
    allow_tilt = _validate_advanced(args)
    check_fresh_run(workdir)
    initial, final = read(args.initial), read(args.final)
    boundary, boundary_record = _endpoint_boundary(
        initial, final, args, allow_tilt=allow_tilt, cell_scale=args.cell_scale,
    )
    workdir.mkdir(parents=True, exist_ok=True)
    supplied_chain = args.resume_snapshot or args.initial_chain
    if supplied_chain is None:
        images = _interpolate(initial, final, args, align_cells=not args.no_align_cells)
    else:
        images = read(supplied_chain, index=":")
        if len(images) != args.n_images:
            raise ValueError(
                f"supplied chain contains {len(images)} images; expected {args.n_images}"
            )
        for label, expected, actual in (
            ("initial", endpoint_structure_record(initial), endpoint_structure_record(images[0])),
            ("final", endpoint_structure_record(final), endpoint_structure_record(images[-1])),
        ):
            if expected["sha256"] != actual["sha256"]:
                raise ValueError(f"supplied chain {label} endpoint does not match the requested endpoint")
    lift = validate_periodic_path_lift(images) if args.require_continuous_periodic_lift else None
    run = PreparedRun(
        config=None, report_path=None, initial=initial, final=final, images=images,
        boundary=boundary, boundary_record=boundary_record, geometry=None,
    )
    return run, lift


def _boundary_options(run):
    boundary, images = run.boundary, run.images
    if isinstance(boundary, CellBoundary):
        boundary.validate(images)
        if run.phonons:
            return {"cell_mask": None if boundary.rank else np.zeros((3, 3))}
        return boundary.options(len(images[0]))
    if any(image.constraints for image in images):
        raise ValueError("clamped plane refuses extra ASE constraints")
    return boundary.vcneb_kwargs(images)


def _save_initial_chain(workdir, images):
    path = workdir / "initial-phoneb.traj"
    if path.exists():
        if not _same_chain(read(path, index=":"), images):
            raise FileExistsError("existing initial-phoneb.traj differs from the requested path")
    else:
        write(path, images)


def _write_preflight(workdir, run, metadata):
    if run.phonons:
        metadata["release"] = run.config.release
        metadata["endpoint_evaluation_policy"] = "fixed_per_stage"
    preflight_path = workdir / "phoneb_run_preflight.json"
    if preflight_path.exists():
        previous = json.loads(preflight_path.read_text(encoding="utf-8"))
        previous_boundary = previous.get("mechanical_boundary")
        if previous_boundary != run.boundary_record:
            raise FileExistsError("existing workdir has a different mechanical boundary; choose a new workdir")
    preflight_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def execute(args, *, prepared=None, symbol_loader=None):
    """Run a reviewed config or an advanced command through one preflight and solver."""
    advanced = prepared is None
    settings = args if advanced else prepared.config
    runtime = args if isinstance(args, _Execution) else _Execution.from_cli(args)
    if not runtime.validate_only and runtime.calculator is None and runtime.factory is None:
        raise ValueError("a calculator or factory is required unless --validate-only is set")
    workdir = Path(settings.workdir).resolve()
    if advanced:
        run, periodic_lift_gate = _prepare_advanced(args, workdir)
    else:
        check_fresh_run(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        run, periodic_lift_gate = prepared, None

    images = run.images
    options = _boundary_options(run)
    cell_mask = options["cell_mask"]
    require_stress = cell_mask is None or bool(np.any(cell_mask))
    if advanced:
        run.geometry = _path_geometry(images, args, args.cell_scale)
    static = settings.endpoint_static_summary
    endpoint_gate = _validate_static_endpoint_identity(static, images) if static is not None else None
    mode_basis = options.get("mode_basis")
    mode_scale = runtime.cell_scale
    subspace_record = None
    if advanced:
        if args.subspace_artifact is not None:
            images, mode_basis, mode_scale, run.geometry, subspace_record = _project_artifact(
                args, workdir, images, cell_mask)
            run.images = images
        _save_initial_chain(workdir, images)
        parameters = (_json_object(args.parameters_json, inline=True)
                      if args.parameters_json is not None else _json_object(args.parameters))
        factory_kwargs = (_json_object(args.factory_kwargs_json, inline=True)
                          if args.factory_kwargs_json is not None else _json_object(args.factory_kwargs))
    else:
        parameters = settings.calculator.get("parameters", {})
        factory_kwargs = settings.calculator.get("factory_kwargs", {})

    metadata = _metadata(runtime, settings, run, parameters, factory_kwargs, mode_scale,
                         cell_mask, require_stress, endpoint_gate, periodic_lift_gate, subspace_record)
    _write_preflight(workdir, run, metadata)
    if runtime.validate_only:
        print(f"[OK] PhoNEB preflight passed: {workdir / 'phoneb_run_preflight.json'}")
        return

    load_symbol = _load_symbol if symbol_loader is None else symbol_loader
    factory = _image_factory(runtime, parameters, factory_kwargs, load_symbol)
    if run.phonons:
        return _run_release(run, runtime, factory, metadata)

    # Constructors such as CP2K may launch a process. Never instantiate during preflight.
    attach_image_calculators(images, workdir=workdir, factory=factory)
    reports = validate_image_calculators(
        images,
        require_stress=require_stress,
        require_variable_cell=require_stress,
        require_directory=True,
        require_unique_directories=True,
    )
    metadata["calculator_validation"] = "runtime_instantiated"
    metadata["calculator_reports"] = [report.to_dict() for report in reports]
    _write_preflight(workdir, run, metadata)

    if advanced and args.static_only:
        return _static_endpoints(args, images, workdir, metadata, require_stress)

    return _run_band(run, runtime, settings, workdir, metadata, options, mode_basis)


def _run_band(run, args, settings, workdir, metadata, boundary_kwargs, mode_basis):
    executor = _executor(args, workdir, metadata)
    mode_scale = metadata["cell_scale_A"]
    candidate_validator = None
    if "candidate_validator" in boundary_kwargs:
        def candidate_validator(candidates):
            boundary_kwargs["candidate_validator"](candidates)
            _path_geometry(candidates, settings, mode_scale)

    result, reached, final_force = _solve(
        run,
        use_optimizer_energies=True,
        pressure_gpa=settings.pressure_gpa,
        cell_mask=boundary_kwargs["cell_mask"],
        cell_scale=mode_scale,
        k=settings.k,
        climb=args.climb,
        climb_after=settings.climb_after,
        mode_basis=mode_basis,
        constraint_mode="subspace" if mode_basis is not None else None,
        candidate_validator=candidate_validator,
        image_executor=executor,
        optimizer=args.optimizer,
        optimizer_kwargs={} if settings.maxstep is None else {"maxstep": settings.maxstep},
        candidate_step_retries=settings.candidate_step_retries,
        maximum_cell_step=settings.maximum_cell_step,
        fmax=args.fmax,
        steps=settings.steps,
        logfile=workdir / "phoneb.opt.log",
        trajectory=workdir / "phoneb.traj",
        snapshot_dir=workdir / "snapshots",
        candidate_step_manifest=workdir / "candidate_step_manifest.jsonl",
        failure_report=workdir / "phoneb_failure.json",
    )
    chain = result.band
    converged = result.converged
    status = "converged" if converged else ("ci_not_activated" if reached else "max_steps_reached")
    summary = {
        **metadata,
        "status": status,
        "converged": converged,
        "termination": "force_threshold" if reached else "step_limit",
        "barrier_enthalpy_eV": result.barrier_eV,
        "reaction_enthalpy_eV": result.reaction_eV,
        "final_max_generalized_force_eV_per_A": final_force,
        "climbing_image_active_final": result.climb_active,
        "image_enthalpies_eV": [float(value) for value in chain.enthalpies],
        "path_diagnostics": chain.path_diagnostics(),
        "saddle_diagnostics": chain.saddle_diagnostics(),
    }
    _write_summary(workdir, args, summary)
    return summary


def _write_summary(workdir, args, summary):
    (workdir / "phoneb_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if args.summary_format == "brief":
        for row in summary.get("stages", ()):
            selection = "all" if row["selected"] is None else row["selected"]
            print(f"modes={selection}  barrier={row['forward_eV']:.6f} eV")
        print(
            f"PhoNEB {summary['status']}: {summary['n_images']} images, "
            f"fmax={summary['final_max_generalized_force_eV_per_A']:.6g} eV/A, "
            f"barrier={summary['barrier_enthalpy_eV']:.6g} eV; "
            f"summary: {workdir / 'phoneb_summary.json'}"
        )
    else:
        print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
