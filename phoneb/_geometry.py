"""Cell conventions and path checks shared by interpolation and the NEB band."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from ase import Atoms

from .step_control import CandidateStepRejected

Array = np.ndarray


def cell_matrix(atoms: Atoms) -> Array:
    return atoms.cell.array.copy()


def _validate_cell_matrix(cell: Array, *, context: str = "cell") -> None:
    matrix = np.asarray(cell, dtype=float)
    determinant = float(np.linalg.det(matrix)) if matrix.shape == (3, 3) else 0.0
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)) or determinant <= 1e-12:
        raise ValueError(f"{context} must be a finite 3x3 cell with positive determinant")


def deformation_from_cell(cell: Array, reference_cell: Array) -> Array:
    """Return deformation gradient F for ASE row-vector cells.

    ASE stores the three cell vectors as rows and Cartesian positions are
    ``scaled @ cell``.  The UnitCellFilter convention is
    ``F = solve(cell0, cell).T`` and ``cell = cell0 @ F.T``.
    """

    return np.linalg.solve(reference_cell, cell).T


def cell_from_deformation(deform: Array, reference_cell: Array) -> Array:
    return reference_cell @ deform.T


def _set_geometry(atoms, cell, q, *, wrap_positions):
    atoms.set_cell(cell, scale_atoms=False)
    atoms.set_scaled_positions(q)
    if wrap_positions:
        atoms.wrap(eps=1e-12)


def _extended_coordinates(q, deform, reference_cell, cell_scale):
    """Atomic positions in the reference cell followed by scaled deformation."""
    x_atoms = q @ reference_cell
    x_cell = cell_scale * (deform - np.eye(3))
    return np.concatenate([x_atoms.reshape(-1), x_cell.reshape(-1)])


def _validate_chain_compatibility(images: Sequence[Atoms]) -> None:
    if not images:
        raise ValueError("Chain is empty")
    symbols = images[0].get_chemical_symbols()
    for image_index, image in enumerate(images):
        if image.get_chemical_symbols() != symbols:
            raise ValueError(f"Image {image_index} atom symbols/order differ from image 0")
        if image.cell.rank != 3 or image.get_volume() <= 0.0:
            raise ValueError(f"Image {image_index} has an invalid 3D cell")


def path_geometry_diagnostics(
    images: Sequence[Atoms],
    *,
    reference_cell: Array | None = None,
    minimum_distance: float | None = None,
    maximum_deformation: float | None = None,
    cell_scale: float | None = None,
    fold_cosine_threshold: float | None = None,
    minimum_endpoint_separation: float | None = None,
) -> dict:
    """Report image volumes, cell deformation, and MIC atom separations.

    The report is calculator-independent.  ``minimum_distance`` is compared
    with the shortest distinct-atom distance under periodic MIC.  For a path
    with fewer than two atoms, the minimum distance is reported as infinity.
    ``maximum_deformation`` is a Frobenius-norm threshold on ``F-I`` relative
    to ``reference_cell``.  If ``fold_cosine_threshold`` is supplied, adjacent
    extended-coordinate segments with a cosine below that threshold are
    reported as path folds and make validation fail.  The optional endpoint
    separation is measured after the caller's atom mapping and translation
    alignment, in the same atom-plus-cell coordinates used by VC-NEB.  It
    catches collapsed endpoints but does not by itself establish phase identity.
    """

    if len(images) < 2:
        raise ValueError("At least two images are required for path geometry diagnostics")
    if minimum_distance is not None and minimum_distance <= 0.0:
        raise ValueError("minimum_distance must be positive when provided")
    if maximum_deformation is not None and maximum_deformation <= 0.0:
        raise ValueError("maximum_deformation must be positive when provided")
    if cell_scale is not None and cell_scale <= 0.0:
        raise ValueError("cell_scale must be positive when provided")
    if fold_cosine_threshold is not None and not -1.0 <= fold_cosine_threshold <= 1.0:
        raise ValueError("fold_cosine_threshold must be between -1 and 1")
    if minimum_endpoint_separation is not None and minimum_endpoint_separation <= 0.0:
        raise ValueError("minimum_endpoint_separation must be positive when provided")
    reference = (
        cell_matrix(images[0]) if reference_cell is None else np.asarray(reference_cell, dtype=float)
    )
    _validate_cell_matrix(reference, context="reference cell")
    coordinate_scale = (
        float(abs(np.linalg.det(reference)) ** (1.0 / 3.0))
        if cell_scale is None
        else float(cell_scale)
    )

    records = []
    issues = []
    extended_coordinates = []
    for image_index, image in enumerate(images):
        cell = cell_matrix(image)
        _validate_cell_matrix(cell, context=f"image {image_index} cell")
        deform = deformation_from_cell(cell, reference)
        q = image.get_scaled_positions(wrap=False)
        extended_coordinates.append(_extended_coordinates(q, deform, reference, coordinate_scale))
        minimum = float("inf")
        for atom_index in range(len(image)):
            for other_index in range(atom_index + 1, len(image)):
                distance = float(image.get_distance(atom_index, other_index, mic=True))
                minimum = min(minimum, distance)
        deformation_norm = float(np.linalg.norm(deform - np.eye(3)))
        record = {
            "image_index": image_index,
            "volume_A3": float(image.get_volume()),
            "minimum_interatomic_distance_A": minimum,
            "deformation_from_reference_frobenius": deformation_norm,
        }
        if minimum_distance is not None and minimum < minimum_distance:
            issues.append(
                f"image {image_index} minimum interatomic distance {minimum:.6g} A "
                f"is below {minimum_distance:.6g} A"
            )
        if maximum_deformation is not None and deformation_norm > maximum_deformation:
            issues.append(
                f"image {image_index} deformation norm {deformation_norm:.6g} "
                f"exceeds {maximum_deformation:.6g}"
            )
        records.append(record)
    segments = [right - left for left, right in zip(extended_coordinates, extended_coordinates[1:])]
    segment_lengths = [float(np.linalg.norm(delta)) for delta in segments]
    endpoint_separation = float(np.linalg.norm(extended_coordinates[-1] - extended_coordinates[0]))
    if (
        minimum_endpoint_separation is not None
        and endpoint_separation < minimum_endpoint_separation
    ):
        issues.append(
            f"endpoint extended-coordinate separation {endpoint_separation:.6g} A "
            f"is below {minimum_endpoint_separation:.6g} A; "
            "check that the requested phases did not collapse to the same structure"
        )
    adjacent_cosines = []
    zero_length_segments = []
    folded_junctions = []
    for junction, (left, right) in enumerate(zip(segments, segments[1:]), start=1):
        left_norm = segment_lengths[junction - 1]
        right_norm = segment_lengths[junction]
        if left_norm <= 1e-14 or right_norm <= 1e-14:
            adjacent_cosines.append(None)
            if left_norm <= 1e-14:
                zero_length_segments.append(junction - 1)
            if right_norm <= 1e-14:
                zero_length_segments.append(junction)
            continue
        cosine = float(np.dot(left, right) / (left_norm * right_norm))
        adjacent_cosines.append(cosine)
        if fold_cosine_threshold is not None and cosine < fold_cosine_threshold:
            folded_junctions.append(junction)
    zero_length_segments = sorted(set(zero_length_segments))
    if fold_cosine_threshold is not None:
        for junction in folded_junctions:
            issues.append(
                f"path fold at image {junction}: adjacent extended-coordinate "
                f"segment cosine {adjacent_cosines[junction - 1]:.6g} is below "
                f"{fold_cosine_threshold:.6g}"
            )
        for segment in zero_length_segments:
            issues.append(f"zero-length extended-coordinate segment between images {segment} and {segment + 1}")
    return {
        "n_images": len(images),
        "minimum_distance_threshold_A": minimum_distance,
        "maximum_deformation_threshold": maximum_deformation,
        "cell_scale_A": coordinate_scale,
        "images": records,
        "segment_lengths_A": segment_lengths,
        "endpoint_separation_A": endpoint_separation,
        "minimum_endpoint_separation_A": minimum_endpoint_separation,
        "adjacent_segment_cosines": adjacent_cosines,
        "zero_length_segments": zero_length_segments,
        "fold_cosine_threshold": fold_cosine_threshold,
        "folded_junctions": folded_junctions,
        "issues": issues,
        "valid": not issues,
    }


def validate_path_geometry(
    images: Sequence[Atoms],
    *,
    reference_cell: Array | None = None,
    minimum_distance: float | None = None,
    maximum_deformation: float | None = None,
    cell_scale: float | None = None,
    fold_cosine_threshold: float | None = None,
    minimum_endpoint_separation: float | None = None,
) -> dict:
    """Validate a calculator-independent initial path and return its report."""

    report = path_geometry_diagnostics(
        images,
        reference_cell=reference_cell,
        minimum_distance=minimum_distance,
        maximum_deformation=maximum_deformation,
        cell_scale=cell_scale,
        fold_cosine_threshold=fold_cosine_threshold,
        minimum_endpoint_separation=minimum_endpoint_separation,
    )
    if report["issues"]:
        detail = "\n".join(f"- {issue}" for issue in report["issues"])
        raise ValueError(f"VC-NEB path geometry preflight failed:\n{detail}")
    return report


def _cell_step_limit(maximum_cell_step) -> float:
    try:
        limit = float(maximum_cell_step)
    except (TypeError, ValueError) as exc:
        raise ValueError("maximum_cell_step must be a finite positive number") from exc
    if not np.isfinite(limit) or limit <= 0.0:
        raise ValueError("maximum_cell_step must be a finite positive number")
    return limit


def validate_candidate_cell_step(
    previous_images: Sequence[Atoms],
    candidate_images: Sequence[Atoms],
    *,
    maximum_cell_step: float,
) -> None:
    """Reject a candidate with an excessive one-step cell deformation.

    ``maximum_deformation`` validates the absolute initial path.  This check
    is complementary: it compares each candidate cell with the cell that is
    currently committed, so one image cannot jump to a different volume while
    the rest of the band remains near its previous geometry.  The relative
    deformation is ``solve(old_cell, new_cell).T - I`` in ASE's row-vector
    convention.
    """

    limit = _cell_step_limit(maximum_cell_step)
    if len(previous_images) != len(candidate_images):
        raise ValueError("previous and candidate paths must contain the same number of images")
    for image_index in range(1, len(previous_images) - 1):
        old_cell = cell_matrix(previous_images[image_index])
        new_cell = cell_matrix(candidate_images[image_index])
        try:
            _validate_cell_matrix(old_cell, context=f"previous image {image_index} cell")
            _validate_cell_matrix(new_cell, context=f"candidate image {image_index} cell")
            relative = deformation_from_cell(new_cell, old_cell)
        except (np.linalg.LinAlgError, ValueError) as exc:
            raise CandidateStepRejected(
                f"candidate image {image_index} has an invalid cell step",
                details=[{"image_index": image_index, "category": "candidate_cell_step"}],
            ) from exc
        norm = float(np.linalg.norm(relative - np.eye(3)))
        volume_ratio = float(np.linalg.det(new_cell) / np.linalg.det(old_cell))
        if not np.isfinite(norm) or not np.isfinite(volume_ratio) or norm > limit:
            raise CandidateStepRejected(
                f"candidate image {image_index} cell step {norm:.6g} exceeds {limit:.6g}",
                details=[
                    {
                        "image_index": image_index,
                        "category": "candidate_cell_step",
                        "relative_cell_step_frobenius": norm,
                        "volume_ratio": volume_ratio,
                        "maximum_cell_step": limit,
                    }
                ],
            )


def _candidate_checks(images, validator, maximum_cell_step):
    """Combine an optional image check with the per-step cell limit."""
    if maximum_cell_step is None:
        return validator
    limit = _cell_step_limit(maximum_cell_step)

    def validate(candidates):
        if validator is not None:
            validator(candidates)
        validate_candidate_cell_step(images, candidates, maximum_cell_step=limit)

    return validate
