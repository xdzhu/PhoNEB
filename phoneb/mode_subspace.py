"""Lift an audited two-mode plane into VCNEB's optimizer coordinates.

Only an endpoint-representable *global* two-axis plane is a strict-subspace
path. An off-plane endpoint must not be silently projected: that would change
the requested physical transition and its barrier.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from ase import Atoms

from .mode_surface import ModePlane
from .provenance import endpoint_structure_record
from .reference_cell import ReferenceCellCoordinates


Array = np.ndarray


def _symmetric_strain_matrix(voigt: Array) -> Array:
    xx, yy, zz, yz, xz, xy = voigt
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]], dtype=float)


def _vcneb_x(atoms: Atoms, reference_cell: Array, cell_scale: float) -> Array:
    fractional = atoms.get_scaled_positions(wrap=False)
    deformation = np.linalg.solve(reference_cell, atoms.cell.array).T
    return np.r_[
        (fractional @ reference_cell).reshape(-1),
        (cell_scale * (deformation - np.eye(3))).reshape(-1),
    ]


def _lift_directions_to_vcneb(
    directions: Array, chart: ReferenceCellCoordinates, initial_cell: Array, cell_scale: float,
) -> Array:
    """Exact linear chart-to-VCNEB map for atomic/strain direction columns."""

    atomic_count = 3 * chart.n_atoms
    chart_cell = chart.reference_cell
    basis = np.empty((atomic_count + 9, directions.shape[1]), dtype=float)
    for axis in range(directions.shape[1]):
        displacement = directions[:atomic_count, axis].reshape(chart.n_atoms, 3)
        basis[:atomic_count, axis] = (
            displacement @ np.linalg.inv(chart_cell) @ initial_cell
        ).reshape(-1)
        strain = _symmetric_strain_matrix(directions[atomic_count:, axis])
        deformation_direction = np.linalg.solve(initial_cell, chart_cell @ strain).T
        basis[atomic_count:, axis] = (cell_scale * deformation_direction).reshape(-1)
    if not np.all(np.isfinite(basis)) or np.linalg.matrix_rank(basis) != directions.shape[1]:
        raise ValueError("lifted VCNEB mode basis is non-finite or rank deficient")
    return basis


def _require_matching_periodic_gauge(
    chart: ReferenceCellCoordinates, atoms: Atoms, coordinates: Array, name: str,
    tolerance: float,
) -> None:
    aligned = chart.to_atoms(coordinates)
    if not np.allclose(
        atoms.get_scaled_positions(wrap=False),
        aligned.get_scaled_positions(wrap=False), rtol=0.0, atol=tolerance,
    ):
        raise ValueError(f"{name} endpoint uses a different periodic atom gauge; unwrap it first")


@dataclass(frozen=True)
class StrictModeSubspace:
    """Two VCNEB direction columns plus exact endpoint order parameters."""

    mode_basis: Array
    initial_q: Array
    final_q: Array
    reference_id: str
    cell_scale_A: float
    endpoint_residual_vcneb_A: float


@dataclass(frozen=True)
class EndpointCompletedModeSubspace:
    """Q1/Q2 plus explicit endpoint-residual difference, never a phonon label.

    The VCNEB affine-subspace origin is the supplied initial endpoint. The
    third column, when needed, is the metric-normalized off-plane component
    of the final-minus-initial displacement. It guarantees representability
    but does not imply that the completed path is the unrestricted MEP.
    """

    mode_basis: Array
    initial_q: Array
    final_q: Array
    completion_direction_chart: Array | None
    completion_amplitude: float
    amplitude_unit: str
    initial_offplane_norm: float
    final_offplane_norm: float
    reference_id: str
    cell_scale_A: float
    endpoint_residual_vcneb_A: float


def strict_mode_subspace_for_vcneb(
    plane: ModePlane,
    chart: ReferenceCellCoordinates,
    initial: Atoms,
    final: Atoms,
    *,
    cell_scale_A: float,
    endpoint_tolerance: float = 1e-8,
) -> StrictModeSubspace:
    """Convert a globally affine Q1/Q2 plane to ``VCNEB(mode_basis=...)``.

    The reference-cell chart uses ``u`` in Angstrom and symmetric ``eta``;
    VCNEB uses fractional atoms multiplied by the *initial* cell and nine
    length-scaled deformation entries. This exact linear conversion handles
    a nonorthogonal reference cell and a different initial cell. Passing the
    returned basis to ``VCNEB(..., constraint_mode='subspace')`` is valid only
    after this endpoint gate succeeds and all images use the same atom gauge.
    """

    if plane.reference.size != chart.coordinate_count:
        raise ValueError("mode plane and reference-cell chart have different coordinate counts")
    scale = float(cell_scale_A)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("cell_scale_A must be finite and positive")
    initial_coordinates = chart.from_atoms(initial)
    final_coordinates = chart.from_atoms(final)
    initial_q, final_q = plane.require_representable_endpoints(
        initial_coordinates, final_coordinates, tolerance=endpoint_tolerance,
    )
    for name, atoms, coordinates in (
        ("initial", initial, initial_coordinates), ("final", final, final_coordinates)
    ):
        _require_matching_periodic_gauge(chart, atoms, coordinates, name, endpoint_tolerance)
    first_cell = np.asarray(initial.cell.array, dtype=float)
    axes = plane.axis_vectors
    if axes.shape != (chart.coordinate_count, 2):
        raise ValueError("mode plane has an invalid pair of direction vectors")
    basis = _lift_directions_to_vcneb(axes, chart, first_cell, scale)
    delta = _vcneb_x(final, first_cell, scale) - _vcneb_x(initial, first_cell, scale)
    residual = float(np.linalg.norm(delta - basis @ np.linalg.lstsq(basis, delta, rcond=None)[0]))
    threshold = endpoint_tolerance * max(1.0, float(np.linalg.norm(delta)))
    if residual > threshold:
        raise ValueError(
            f"lifted strict Q1/Q2 subspace cannot connect endpoints: {residual:.3e} > {threshold:.3e} A"
        )
    for value in (basis, initial_q, final_q):
        value.flags.writeable = False
    return StrictModeSubspace(
        mode_basis=basis, initial_q=initial_q, final_q=final_q,
        reference_id=plane.reference_id, cell_scale_A=scale,
        endpoint_residual_vcneb_A=residual,
    )


def endpoint_completed_mode_subspace_for_vcneb(
    plane: ModePlane,
    chart: ReferenceCellCoordinates,
    initial: Atoms,
    final: Atoms,
    *,
    cell_scale_A: float,
    endpoint_tolerance: float = 1e-8,
) -> EndpointCompletedModeSubspace:
    """Lift Q1/Q2 and the missing endpoint motion into one global subspace.

    Unlike the strict *two*-axis gate, the VCNEB affine origin is ``initial``
    and a third, explicitly labeled residual direction is admitted if the
    endpoint difference has a nonzero metric-orthogonal part. Whole-crystal
    translation is rejected as a mapping error, not silently made a mode.
    This is still a constrained path and its barrier must be compared to an
    independent unrestricted VCNEB path under identical DFT settings.
    """

    if plane.reference.size != chart.coordinate_count:
        raise ValueError("mode plane and reference-cell chart have different coordinate counts")
    scale = float(cell_scale_A)
    tolerance = float(endpoint_tolerance)
    if not np.isfinite(scale) or scale <= 0.0 or not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("cell_scale_A must be positive and endpoint_tolerance nonnegative")
    coordinates = [chart.from_atoms(atoms) for atoms in (initial, final)]
    for name, atoms, value in zip(("initial", "final"), (initial, final), coordinates):
        _require_matching_periodic_gauge(chart, atoms, value, name, tolerance)
    q = [plane.project(value) for value in coordinates]
    residuals = [value - plane.frozen_coordinates(projected)
                 for value, projected in zip(coordinates, q)]
    residual_norms = [float(np.sqrt(np.dot(plane.metric_weights * value, value)))
                      for value in residuals]
    completion = residuals[1] - residuals[0]
    metric = plane.metric_weights
    amplitude = float(np.sqrt(np.dot(metric * completion, completion)))
    directions = plane.axis_vectors
    if np.max(np.abs(directions.T @ (metric * completion))) > tolerance:
        raise ValueError("endpoint completion is not metric-orthogonal to Q1/Q2")
    translation = chart.rigid_translation_directions()
    translation_gram = translation.T @ (metric[:, None] * translation)
    translation_coefficients = np.linalg.solve(
        translation_gram, translation.T @ (metric * completion),
    )
    translation_norm = float(np.sqrt(translation_coefficients @ translation_gram @ translation_coefficients))
    if translation_norm > tolerance:
        raise ValueError(
            f"endpoint completion contains rigid translation {translation_norm:.3e} {plane.amplitude_unit}; "
            "align endpoint origins before defining the mode subspace"
        )
    completion_direction = None
    if amplitude > tolerance:
        completion_direction = completion / amplitude
        directions = np.column_stack([directions, completion_direction])
    first_cell = np.asarray(initial.cell.array, dtype=float)
    basis = _lift_directions_to_vcneb(directions, chart, first_cell, scale)
    delta = _vcneb_x(final, first_cell, scale) - _vcneb_x(initial, first_cell, scale)
    endpoint_error = float(np.linalg.norm(delta - basis @ np.linalg.lstsq(basis, delta, rcond=None)[0]))
    threshold = tolerance * max(1.0, float(np.linalg.norm(delta)))
    if endpoint_error > threshold:
        raise ValueError(
            f"endpoint-completed subspace still cannot connect endpoints: {endpoint_error:.3e} > {threshold:.3e} A"
        )
    for value in (basis, *q):
        value.flags.writeable = False
    if completion_direction is not None:
        completion_direction.flags.writeable = False
    return EndpointCompletedModeSubspace(
        mode_basis=basis, initial_q=q[0], final_q=q[1],
        completion_direction_chart=completion_direction,
        completion_amplitude=amplitude, amplitude_unit=plane.amplitude_unit,
        initial_offplane_norm=residual_norms[0], final_offplane_norm=residual_norms[1],
        reference_id=plane.reference_id, cell_scale_A=scale,
        endpoint_residual_vcneb_A=endpoint_error,
    )


def _array_sha256(values: Array) -> str:
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<f8").tobytes()).hexdigest()


def _valid_source_sha256(value: object) -> bool:
    return isinstance(value, dict) and bool(value) and all(
        isinstance(key, str) and bool(key)
        and isinstance(digest, str) and len(digest) == 64
        and all(char in "0123456789abcdef" for char in digest.lower())
        for key, digest in value.items()
    )


def _valid_q_pair(value: object) -> bool:
    try:
        coordinates = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return False
    return coordinates.shape == (2,) and bool(np.all(np.isfinite(coordinates)))


def make_vcneb_subspace_artifact(
    subspace: StrictModeSubspace | EndpointCompletedModeSubspace,
    initial: Atoms,
    final: Atoms,
    *,
    source_sha256: dict[str, str],
) -> dict:
    """Serialize a global VCNEB subspace with exact endpoint/gauge identity.

    ``endpoint_structure_record`` identifies the physical ordered endpoints;
    a second hash of unwrapped VCNEB coordinates identifies the periodic image
    gauge, which the wrapped structural hash deliberately ignores.
    """

    if not _valid_source_sha256(source_sha256):
        raise ValueError("subspace artifact requires named source SHA256 digests")
    basis = np.asarray(subspace.mode_basis, dtype=float)
    scale = float(subspace.cell_scale_A)
    if (basis.ndim != 2 or basis.shape[0] != 3 * len(initial) + 9
            or len(initial) != len(final) or basis.shape[1] < 1
            or not np.all(np.isfinite(basis)) or np.linalg.matrix_rank(basis) != basis.shape[1]
            or not np.isfinite(scale) or scale <= 0.0):
        raise ValueError("subspace basis/cell scale is invalid for the supplied endpoints")
    first_x = _vcneb_x(initial, initial.cell.array, scale)
    final_x = _vcneb_x(final, initial.cell.array, scale)
    delta = final_x - first_x
    residual = float(np.linalg.norm(delta - basis @ np.linalg.lstsq(basis, delta, rcond=None)[0]))
    if residual > 1e-8 * max(1.0, float(np.linalg.norm(delta))):
        raise ValueError("subspace artifact cannot represent both supplied endpoints")
    subspace_kind = ("endpoint_completed" if isinstance(subspace, EndpointCompletedModeSubspace)
                     else "strict_mode_plane")
    if (not isinstance(subspace.reference_id, str) or not subspace.reference_id
            or not _valid_q_pair(subspace.initial_q) or not _valid_q_pair(subspace.final_q)
            or (subspace_kind == "strict_mode_plane" and basis.shape[1] != 2)
            or (subspace_kind == "endpoint_completed" and basis.shape[1] not in (2, 3))):
        raise ValueError("subspace order-parameter metadata is malformed")
    return {
        "schema_version": 1,
        "kind": "phoneb_global_vcneb_mode_subspace",
        "constraint_mode": "subspace",
        "subspace_kind": subspace_kind,
        "reference_id": subspace.reference_id,
        "cell_scale_A": scale,
        "coordinate_convention": "vcneb_initial_cell_fractional_atoms_and_3x3_deformation_scaled_A",
        "mode_basis": basis.tolist(),
        "mode_basis_sha256": _array_sha256(basis),
        "n_directions": basis.shape[1],
        "initial_q": subspace.initial_q.tolist(),
        "final_q": subspace.final_q.tolist(),
        "endpoint_structure_sha256": {
            "initial": endpoint_structure_record(initial)["sha256"],
            "final": endpoint_structure_record(final)["sha256"],
        },
        "endpoint_unwrapped_coordinate_sha256": {
            "initial": _array_sha256(np.round(first_x, 12)),
            "final": _array_sha256(np.round(final_x, 12)),
        },
        "endpoint_residual_vcneb_A": residual,
        "source_sha256": dict(source_sha256),
        "interpretation": "global constrained VCNEB subspace; not an unrestricted MEP or barrier",
    }


def load_vcneb_subspace_artifact(
    path: str | Path, initial: Atoms, final: Atoms,
) -> tuple[Array, dict]:
    """Reject stale or different-gauge artifacts before any calculator call."""

    artifact = json.loads(Path(path).read_text(encoding="utf-8"))
    if (artifact.get("schema_version") != 1
            or artifact.get("kind") not in ("phoneb_global_vcneb_mode_subspace", "varneb_global_vcneb_mode_subspace")
            or artifact.get("constraint_mode") != "subspace"
            or artifact.get("coordinate_convention") !=
            "vcneb_initial_cell_fractional_atoms_and_3x3_deformation_scaled_A"):
        raise ValueError("unrecognized global VCNEB mode-subspace artifact")
    kind = artifact.get("subspace_kind")
    direction_count = artifact.get("n_directions")
    if (kind not in ("strict_mode_plane", "endpoint_completed")
            or type(direction_count) is not int
            or (kind == "strict_mode_plane" and direction_count != 2)
            or (kind == "endpoint_completed" and direction_count not in (2, 3))
            or not isinstance(artifact.get("reference_id"), str)
            or not artifact["reference_id"]
            or not _valid_q_pair(artifact.get("initial_q"))
            or not _valid_q_pair(artifact.get("final_q"))
            or not _valid_source_sha256(artifact.get("source_sha256"))):
        raise ValueError("mode-subspace order-parameter/provenance metadata is malformed")
    basis = np.asarray(artifact["mode_basis"], dtype=float)
    scale = float(artifact["cell_scale_A"])
    if (basis.ndim != 2 or basis.shape != (3 * len(initial) + 9, artifact["n_directions"])
            or not np.all(np.isfinite(basis)) or np.linalg.matrix_rank(basis) != basis.shape[1]
            or _array_sha256(basis) != artifact.get("mode_basis_sha256")
            or not np.isfinite(scale) or scale <= 0.0):
        raise ValueError("mode-subspace basis is malformed or changed")
    records = {
        "initial": endpoint_structure_record(initial)["sha256"],
        "final": endpoint_structure_record(final)["sha256"],
    }
    if records != artifact.get("endpoint_structure_sha256"):
        raise ValueError("mode-subspace physical endpoints differ from the artifact")
    first_x = _vcneb_x(initial, initial.cell.array, scale)
    final_x = _vcneb_x(final, initial.cell.array, scale)
    gauge = {
        "initial": _array_sha256(np.round(first_x, 12)),
        "final": _array_sha256(np.round(final_x, 12)),
    }
    if gauge != artifact.get("endpoint_unwrapped_coordinate_sha256"):
        raise ValueError("mode-subspace endpoints use a different periodic image gauge")
    delta = final_x - first_x
    residual = float(np.linalg.norm(delta - basis @ np.linalg.lstsq(basis, delta, rcond=None)[0]))
    if residual > 1e-8 * max(1.0, float(np.linalg.norm(delta))):
        raise ValueError("mode-subspace cannot represent the effective endpoints")
    stored_residual = float(artifact["endpoint_residual_vcneb_A"])
    if not np.isfinite(stored_residual) or not np.isclose(
        residual, stored_residual, atol=1e-8, rtol=0.0,
    ):
        raise ValueError("mode-subspace endpoint residual changed")
    basis.flags.writeable = False
    return basis, artifact


__all__ = [
    "StrictModeSubspace", "strict_mode_subspace_for_vcneb",
    "EndpointCompletedModeSubspace", "endpoint_completed_mode_subspace_for_vcneb",
    "make_vcneb_subspace_artifact", "load_vcneb_subspace_artifact",
]


def phonon_subspace(images, reference, modes, selected, *, variable_cell,
                    complete_endpoint=False, degeneracy_cm1=0.1):
    """Build a global VCNEB space for selected Gamma modes (zero-based).

    The modes belong to the registered reference, not necessarily image zero.
    Always allow rigid translation. For a variable cell keep all nine cell
    components open. Optionally admit the *one* missing internal endpoint
    direction. Never change either endpoint. Return solver kwargs and metadata.
    """
    from .continuous_projection import continuous_reference_coordinates
    from .path_work import _mode_groups
    from .phonons import translation_basis

    if len(images) < 3 or not len(reference) == modes.n_atoms:
        raise ValueError("need matching reference modes and at least three images")
    if not isinstance(variable_cell, bool) or not isinstance(complete_endpoint, bool):
        raise ValueError("explicit boolean cell and endpoint policies required")
    masses = modes.masses_amu
    if not np.allclose(reference.get_masses(), masses, rtol=1e-4, atol=1e-6):
        raise ValueError("phonon masses and reference atom order differ")
    chart = continuous_reference_coordinates(images, reference)
    initial = images[0].cell.array
    if not variable_cell and any(not np.allclose(a.cell.array, initial, rtol=0, atol=1e-10)
                                 for a in images):
        raise ValueError("fixed-cell stages require identical cells")
    selected = list(selected)
    ids = _mode_groups(modes, {"selected": selected} if selected else {}, degeneracy_cm1)
    selected = ids.get("selected", [])
    root = np.sqrt(masses)[:, None]
    rigid = translation_basis(masses)
    vecs = modes.eigenvectors[:, selected]
    optical, _ = np.linalg.qr(vecs - rigid @ (rigid.T @ vecs))
    basis = np.column_stack([rigid, optical])
    u = chart["displacements_A"]
    delta = ((u[-1] - u[0]) * root).ravel()
    residual = delta - basis @ (basis.T @ delta)
    distance = float(np.linalg.norm(residual))
    added = distance > 1e-10
    if added and not complete_endpoint:
        raise ValueError(f"endpoint outside selected modes by {distance:.6g} sqrt(amu) A")
    if added:
        basis = np.column_stack([basis, residual / distance])
    # VCNEB uses unweighted Cartesian rows in the initial cell. A direct
    # sum keeps strain independent of every selected atomic amplitude.
    transform = np.linalg.solve(reference.cell.array, initial)
    rows = basis.T.reshape(-1, len(masses), 3) / root
    atomic = (rows @ transform).reshape(basis.shape[1], -1).T
    dim, rank = atomic.shape
    block = np.zeros((dim + 9, rank + (9 if variable_cell else 0)))
    block[:dim, :rank] = atomic
    if variable_cell:
        block[dim:, rank:] = np.eye(9)
    info = dict(selected=selected, internal_rank=rank - 3, cell_rank=9 if variable_cell else 0,
                endpoint_completed=added, endpoint_residual_sqrt_amu_A=distance)
    return dict(mode_basis=block, constraint_mode="subspace",
                cell_mask=None if variable_cell else np.zeros((3, 3))), info


def run_phonon_release(images, reference, modes, stages, *, calculator_factory,
                       variable_cell, complete_endpoint=False, workdir=None,
                       pressure_gpa=0., k=0.2, cell_scale=None, fmax=0.03,
                       steps=150, pre_fmax=0.10, pre_steps=50, maxstep=0.05,
                       image_executor=None, degeneracy_cm1=0.1):
    """Relax a nested series of phonon spaces with FIRE and CI-NEB.

    Pass cumulative lists of mode indices, ending with None for full release.
    A single list or None also runs independently. Each stage starts at the
    preceding converged band. calculator_factory(stage, image, atoms) returns
    a fresh ASE calculator. Files go into new numbered stage directories.
    Return per-cell barriers, successive signed changes and evaluated bands.
    """
    from .core import run_vcneb
    from .continuous_projection import continuous_reference_coordinates
    from ase.io import write

    stages = list(stages)
    if not stages or not np.isfinite([pre_fmax, fmax, maxstep]).all() or min(fmax, pre_fmax, maxstep) <= 0:
        raise ValueError("provide stages and positive finite optimizer tolerances")
    if not isinstance(variable_cell, bool) or len(images) < 3:
        raise ValueError("provide cell policy and a band with an interior")
    continuous_reference_coordinates(images, reference)
    prepared, prev = [], set()
    for i, stage in enumerate(stages):
        if stage is None:
            if i != len(stages)-1:
                raise ValueError("full release must come last")
            options = dict(cell_mask=None if variable_cell else np.zeros((3, 3)))
            info = dict(selected=None, internal_rank=3*len(reference)-3,
                        cell_rank=9 if variable_cell else 0, endpoint_completed=False)
        else:
            options, info = phonon_subspace(
                images, reference, modes, stage, variable_cell=variable_cell,
                complete_endpoint=complete_endpoint, degeneracy_cm1=degeneracy_cm1)
            new = set(info["selected"])
            if prepared and not prev < new:
                raise ValueError("stage selections must be strictly nested")
            prev = new
        prepared.append((options, info))

    records, bands = [], []
    seed = images
    for i, (options, info) in enumerate(prepared):
        folder = Path(workdir) / f"stage_{i}" if workdir is not None else None
        if folder is not None:
            folder.mkdir(parents=True, exist_ok=False)
        band = [a.copy() for a in seed]
        for j, a in enumerate(band):
            a.calc = calculator_factory(i, j, a)
        counts = {}
        for name, climb, tol, limit in [("ordinary", False, pre_fmax, pre_steps),
                                        ("ci", True, fmax, steps)]:
            chain, opt = run_vcneb(
                band, **options, pressure_gpa=pressure_gpa, k=k, cell_scale=cell_scale,
                optimizer="FIRE", optimizer_kwargs={"maxstep": maxstep}, climb=climb,
                fmax=tol, steps=limit, image_executor=image_executor,
                logfile=str(folder / f"{name}.log") if folder else None,
                trajectory=str(folder / f"{name}.traj") if folder else None)
            force = chain.gradient_norm(-chain.get_forces())
            if not np.isfinite(force) or force >= tol or chain.climb != climb:
                raise RuntimeError(f"stage {i} {name} failed, fmax={force:.6g}")
            counts[name] = int(opt.nsteps)
        seed = chain.evaluated_snapshot_images()
        continuous_reference_coordinates(seed, reference)
        h = chain.enthalpies
        peak = int(np.argmax(h))
        if peak in (0, len(h)-1):
            raise RuntimeError(f"stage {i} has no interior barrier above both endpoints")
        if records and not np.allclose(h[[0,-1]], records[0]["endpoints_eV"], rtol=0, atol=1e-5):
            raise RuntimeError("endpoint enthalpies changed across release stages")
        barrier = float(h[peak]-h[0])
        drop = records[-1]["forward_eV"] - barrier if records else None
        record = dict(**info, peak_index=peak, forward_eV=barrier, reverse_eV=float(h[peak]-h[-1]),
                      drop_eV=drop, endpoints_eV=h[[0,-1]].tolist(), steps=counts,
                      ci_fmax_eV_A=force, enthalpies_eV=h.tolist())
        if folder:
            write(folder / "final.traj", seed)
            (folder / "summary.json").write_text(json.dumps(record, indent=2, allow_nan=False))
        records.append(record)
        bands.append(seed)
    return records, bands
