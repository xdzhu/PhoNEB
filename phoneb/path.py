"""Match endpoints and construct initial paths independently of calculators."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from ase import Atoms
from ase.cell import Cell
from ase.geometry import find_mic, minkowski_reduce

from ._geometry import (
    _set_geometry, _validate_cell_matrix, cell_from_deformation, cell_matrix,
    deformation_from_cell, path_geometry_diagnostics, validate_path_geometry,
)
from ._run_io import read_chain_trajectory, read_chain_with_results as read_chain_with_results

Array = np.ndarray

__all__ = ["interpolate", "infer_atom_mapping", "validate_atom_mapping",
           "validate_path_geometry", "path_geometry_diagnostics", "read_chain_trajectory"]


def interpolate(initial, final, n_images, *, mode=None, mic=True, **options):
    """Interpolate both endpoints along the shortest periodic displacement.

    The metric is the mean of the aligned endpoint cells. Set mic=False to
    preserve explicit unwrapped displacements, including whole-cell hops.
    A mode bends only the initial path, after the periodic branch is chosen.
    """
    if mode is None:
        if "amplitude" in options:
            raise ValueError("amplitude needs a mode")
        return interpolate_vcneb(initial, final, n_images, mic=mic, **options)
    from .modes import mode_guided_path
    return mode_guided_path(initial, final, n_images, mode, mic=mic, **options)


def polar_rotation(matrix: Array) -> Array:
    u, _, vt = np.linalg.svd(matrix)
    rot = u @ vt
    if np.linalg.det(rot) < 0.0:
        vt[-1] *= -1.0
        rot = u @ vt
    return rot


def remove_global_rotation(reference: Atoms, atoms: Atoms) -> None:
    """Rotate ``atoms`` into the gauge closest to ``reference``."""

    ref_cell = cell_matrix(reference)
    deform = deformation_from_cell(cell_matrix(atoms), ref_cell)
    rot = polar_rotation(deform)
    atoms.set_cell(cell_matrix(atoms) @ rot, scale_atoms=False)
    atoms.set_positions(atoms.positions @ rot)


def _fractional_delta(a, b, cell, pbc, mic):
    """Choose a periodic image in the same metric used for atom assignment."""
    delta = np.asarray(a) - np.asarray(b)
    if not mic or not np.any(pbc) or not len(delta):
        return delta

    # Keep the exact orthogonal result and the historical half-cell tie rule.
    delta[:, pbc] -= np.rint(delta[:, pbc])
    if not np.triu(cell @ cell.T, 1).any():
        return delta

    # A tilted nonperiodic vector must not bias the periodic search. For
    # acute 3D cells reduce first so ASE's short-vector shortcut is safe.
    search_cell = Cell(cell).uncomplete(pbc).complete()
    if np.all(pbc):
        search_cell, _ = minkowski_reduce(search_cell)
    vectors = delta @ cell
    nearest, lengths = find_mic(vectors, search_cell, pbc=pbc)
    shorter = lengths < np.linalg.norm(vectors, axis=1) - 1e-12
    if np.any(shorter):
        # Apply only integer shifts in the original basis, retaining precision.
        shifts = np.linalg.solve(cell.T, (vectors[shorter] - nearest[shorter]).T).T
        delta[shorter] -= np.rint(shifts) * pbc
    return delta


def _minimum_cost_assignment(cost: Array) -> list[int]:
    """Solve a finite square assignment problem without a SciPy dependency."""

    matrix = np.asarray(cost, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
        raise ValueError("assignment cost must be a non-empty square matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("assignment cost contains non-finite entries")

    size = matrix.shape[0]
    row_potentials = np.zeros(size + 1)
    column_potentials = np.zeros(size + 1)
    matched_row = np.zeros(size + 1, dtype=int)
    predecessor = np.zeros(size + 1, dtype=int)
    for row in range(1, size + 1):
        matched_row[0] = row
        column = 0
        minimum = np.full(size + 1, np.inf)
        used = np.zeros(size + 1, dtype=bool)
        while True:
            used[column] = True
            current_row = matched_row[column]
            delta = np.inf
            next_column = 0
            for candidate in range(1, size + 1):
                if used[candidate]:
                    continue
                reduced = (
                    matrix[current_row - 1, candidate - 1]
                    - row_potentials[current_row]
                    - column_potentials[candidate]
                )
                if reduced < minimum[candidate]:
                    minimum[candidate] = reduced
                    predecessor[candidate] = column
                if minimum[candidate] < delta:
                    delta = minimum[candidate]
                    next_column = candidate
            if not np.isfinite(delta):
                raise ValueError("atom mapping assignment has no finite solution")
            for candidate in range(size + 1):
                if used[candidate]:
                    row_potentials[matched_row[candidate]] += delta
                    column_potentials[candidate] -= delta
                else:
                    minimum[candidate] -= delta
            column = next_column
            if matched_row[column] == 0:
                break
        while True:
            previous = predecessor[column]
            matched_row[column] = matched_row[previous]
            column = previous
            if column == 0:
                break

    assignment = [0] * size
    for column in range(1, size + 1):
        assignment[matched_row[column] - 1] = column - 1
    return assignment


def _element_groups(symbols0, symbols1):
    """Use the same deterministic assignment order for every trial translation."""
    if sorted(symbols0) != sorted(symbols1):
        raise ValueError("Initial and final structures do not contain the same elements")
    groups = []
    for element in sorted(set(symbols0)):
        left = [i for i, symbol in enumerate(symbols0) if symbol == element]
        right = [i for i, symbol in enumerate(symbols1) if symbol == element]
        groups.append((left, right))
    return groups


def _assign_atoms(initial, final, groups, *, mic, translation=None):
    """Return the best permutation and its cost for this endpoint translation."""
    q0 = initial.get_scaled_positions(wrap=False)
    q1 = final.get_scaled_positions(wrap=False)
    if translation is not None:
        q1 = q1 + translation
    distance_cell = 0.5 * (cell_matrix(initial) + cell_matrix(final))
    mapping = [-1] * len(initial)
    total = 0.0
    for left, right in groups:
        costs = np.empty((len(left), len(right)))
        targets = q1[right]
        for row, i in enumerate(left):
            displacements = _fractional_delta(targets, q0[i], distance_cell, initial.pbc, mic)
            for column, delta in enumerate(displacements):
                # Keep the historical tie breaker and order of summation.
                costs[row, column] = float(np.linalg.norm(delta @ distance_cell)) + 1e-12 * column
        for row, column in enumerate(_minimum_cost_assignment(costs)):
            mapping[left[row]] = right[column]
            total += float(costs[row, column])
    return mapping, total


def _translation_candidates(
    initial: Atoms,
    final: Atoms,
    pairs: Sequence[tuple[int, int]],
) -> list[Array]:
    """Generate deterministic fractional translations from matched atom pairs."""

    q0 = initial.get_scaled_positions(wrap=False)
    q1 = final.get_scaled_positions(wrap=False)
    pbc = np.asarray(initial.pbc, dtype=bool)
    candidates = [np.zeros(3, dtype=float)]
    for initial_index, final_index in pairs:
        shift = q0[initial_index] - q1[final_index]
        shift = np.asarray(shift, dtype=float)
        shift[pbc] -= np.floor(shift[pbc])
        shift[~pbc] = 0.0
        if not any(np.allclose(shift, previous, rtol=0.0, atol=1e-12) for previous in candidates):
            candidates.append(shift)
    return candidates


def _mapped_distances(initial, final, mapping, *, mic, translation=None):
    """Yield each assigned displacement and its distance in the average cell."""
    q0 = initial.get_scaled_positions(wrap=False)
    q1 = final.get_scaled_positions(wrap=False)
    if translation is not None:
        q1 = q1 + translation
    distance_cell = 0.5 * (cell_matrix(initial) + cell_matrix(final))
    for delta in _fractional_delta(q1[mapping], q0, distance_cell, initial.pbc, mic):
        yield delta, float(np.linalg.norm(delta @ distance_cell))


def _infer_mapping_and_translation(
    initial: Atoms,
    final: Atoms,
    *,
    mic: bool,
) -> tuple[list[int], Array]:
    """Infer atom assignment and a common periodic translation together."""

    symbols0 = initial.get_chemical_symbols()
    symbols1 = final.get_chemical_symbols()
    groups = _element_groups(symbols0, symbols1)
    pairs = [
        (initial_index, final_index)
        for initial_index, symbol0 in enumerate(symbols0)
        for final_index, symbol1 in enumerate(symbols1)
        if symbol0 == symbol1
    ]
    best_cost = np.inf
    best_mapping: list[int] | None = None
    best_translation: Array | None = None
    for translation in _translation_candidates(initial, final, pairs):
        mapping, total = _assign_atoms(initial, final, groups, translation=translation, mic=mic)
        if total < best_cost - 1e-12:
            best_cost = total
            best_mapping = mapping
            best_translation = translation.copy()
    if best_mapping is None or best_translation is None:
        raise ValueError("could not infer a finite atom mapping and translation")
    return best_mapping, best_translation


def _infer_translation_for_mapping(
    initial: Atoms,
    final: Atoms,
    mapping: Sequence[int],
    *,
    mic: bool,
) -> Array:
    candidates = _translation_candidates(initial, final, list(enumerate(mapping)))

    def cost(translation):
        total = 0.0
        for _, distance in _mapped_distances(initial, final, mapping, mic=mic, translation=translation):
            total += distance
        return total

    return min(candidates, key=cost).copy()


def infer_atom_mapping(initial: Atoms, final: Atoms, *, mic: bool = True) -> list[int]:
    """Infer a final-atom permutation by element and periodic Cartesian distance.

    The result is indexed by the initial atom order: ``mapping[i]`` is the
    corresponding atom index in ``final``.  This is a geometry-based heuristic,
    not a proof of chemical identity; inspect the returned report or provide an
    explicit permutation when a phase transition contains substantial atom
    rearrangement.
    """

    if len(initial) != len(final):
        raise ValueError("Initial and final structures have different atom counts")
    groups = _element_groups(initial.get_chemical_symbols(), final.get_chemical_symbols())
    mapping, _ = _assign_atoms(initial, final, groups, mic=mic)
    return mapping


def validate_atom_mapping(
    initial: Atoms,
    final: Atoms,
    mapping: Sequence[int] | str | None = None,
    *,
    mic: bool = True,
    maximum_displacement: float | None = None,
) -> dict:
    """Validate and report an explicit or geometry-inferred atom mapping."""

    if mapping is None:
        resolved = list(range(len(initial)))
        source = "identity"
    elif isinstance(mapping, str):
        if mapping.lower() != "auto":
            raise ValueError("mapping string must be 'auto'")
        resolved = infer_atom_mapping(initial, final, mic=mic)
        source = "auto"
    else:
        resolved = [int(value) for value in mapping]
        source = "explicit"
    if len(resolved) != len(initial) or sorted(resolved) != list(range(len(final))):
        raise ValueError("mapping must be a permutation of all final atom indices")
    symbols = initial.get_chemical_symbols()
    targets = final.get_chemical_symbols()
    if symbols != [targets[index] for index in resolved]:
        raise ValueError("mapping pairs atoms with different chemical elements")
    if maximum_displacement is not None and maximum_displacement <= 0.0:
        raise ValueError("maximum_displacement must be positive when provided")

    records = []
    for i, (delta, distance) in enumerate(_mapped_distances(initial, final, resolved, mic=mic)):
        records.append({
            "initial_index": i,
            "final_index": resolved[i],
            "element": symbols[i],
            "fractional_delta": delta.tolist(),
            "distance_A": distance,
        })
    maximum = max((record["distance_A"] for record in records), default=0.0)
    issues = []
    if maximum_displacement is not None and maximum > maximum_displacement:
        issues.append(
            f"maximum mapped displacement {maximum:.6g} A exceeds "
            f"{maximum_displacement:.6g} A"
        )
    return {
        "source": source,
        "mapping": resolved,
        "maximum_displacement_A": maximum,
        "maximum_displacement_threshold_A": maximum_displacement,
        "records": records,
        "issues": issues,
        "valid": not issues,
    }


def _symmetric_matrix_log(matrix: Array, *, context: str) -> Array:
    """Return the real matrix logarithm for a symmetric positive matrix."""

    value = np.asarray(matrix, dtype=float)
    if value.shape != (3, 3) or not np.all(np.isfinite(value)):
        raise ValueError(f"{context} must be a finite 3x3 matrix")
    if not np.allclose(value, value.T, rtol=1e-10, atol=1e-10):
        raise ValueError(
            f"{context} must be symmetric for log_strain interpolation; "
            "use align_cells=True or provide a custom interpolator"
        )
    eigenvalues, eigenvectors = np.linalg.eigh(value)
    if np.any(eigenvalues <= 1e-12):
        raise ValueError(
            f"{context} must be positive definite for log_strain interpolation"
        )
    return (eigenvectors * np.log(eigenvalues)) @ eigenvectors.T


def _symmetric_matrix_exp(matrix: Array) -> Array:
    eigenvalues, eigenvectors = np.linalg.eigh(np.asarray(matrix, dtype=float))
    return (eigenvectors * np.exp(eigenvalues)) @ eigenvectors.T


def _interpolate_deformation(
    lam: float,
    deform0: Array,
    deform1: Array,
    *,
    strategy: str | Callable[[float, Array, Array], Array],
    log_deform0: Array | None = None,
    log_deform1: Array | None = None,
) -> Array:
    """Interpolate two deformation gradients with an explicit strategy."""

    if lam <= 0.0:
        return np.asarray(deform0, dtype=float).copy()
    if lam >= 1.0:
        return np.asarray(deform1, dtype=float).copy()
    if callable(strategy):
        value = strategy(
            float(lam),
            np.asarray(deform0, dtype=float).copy(),
            np.asarray(deform1, dtype=float).copy(),
        )
        result = np.asarray(value, dtype=float)
        if result.shape != (3, 3) or not np.all(np.isfinite(result)):
            raise ValueError("custom cell interpolation must return a finite 3x3 matrix")
        return result

    name = str(strategy).lower().replace("-", "_")
    if name in {"linear", "affine"}:
        return (1.0 - lam) * deform0 + lam * deform1
    if name in {"log", "log_strain", "logarithmic"}:
        if log_deform0 is None or log_deform1 is None:
            raise RuntimeError("log_strain interpolation was not initialized")
        return _symmetric_matrix_exp((1.0 - lam) * log_deform0 + lam * log_deform1)
    raise ValueError(
        "cell_interpolation must be 'linear', 'log_strain', or a callable"
    )


def interpolate_vcneb(
    initial: Atoms,
    final: Atoms,
    n_images: int,
    *,
    align_cells: bool = True,
    align_translation: bool = False,
    mic: bool = False,
    wrap_positions: bool = False,
    cell_interpolation: str | Callable[[float, Array, Array], Array] = "linear",
    mapping: Sequence[int] | str | None = None,
    minimum_distance: float | None = None,
    maximum_deformation: float | None = None,
) -> list[Atoms]:
    """Create an initial variable-cell band, including both endpoints.

    This legacy entry point keeps mic=False. Use interpolate for the new
    short periodic branch default.

    ``cell_interpolation`` selects the path in deformation-gradient space.
    ``linear`` is the historical default.  ``log_strain`` interpolates the
    matrix logarithm of symmetric-positive deformation gradients; this is
    well-defined after the default global-rotation alignment.  A callable is
    given ``(lambda, deform0, deform1)`` and must return a finite 3x3 matrix.
    ``mapping`` is ``None`` for the backward-compatible identity mapping,
    ``"auto"`` for an element-grouped geometry assignment, or a permutation
    indexed by the initial atom order.  With ``align_translation=True``, a
    common periodic endpoint translation is optimized together with an
    automatic mapping (or separately for an explicit mapping).
    ``minimum_distance`` and ``maximum_deformation`` are optional preflight
    thresholds.  They are useful for rejecting an unphysical initial path
    before any calculator is invoked; the default keeps the historical
    interpolation behavior unchanged.
    """

    if n_images < 2:
        raise ValueError("n_images must include endpoints and be at least 2")
    if len(initial) != len(final):
        raise ValueError("Initial and final structures have different atom counts")
    _validate_cell_matrix(cell_matrix(initial), context="initial cell")
    _validate_cell_matrix(cell_matrix(final), context="final cell")

    first = initial.copy()
    last_source = final.copy()
    if align_cells:
        remove_global_rotation(first, last_source)

    if align_translation and (mapping is None or str(mapping).lower() == "auto"):
        resolved_mapping, translation = _infer_mapping_and_translation(
            first,
            last_source,
            mic=mic,
        )
    else:
        mapping_report = validate_atom_mapping(first, last_source, mapping, mic=mic)
        resolved_mapping = mapping_report["mapping"]
        translation = (
            _infer_translation_for_mapping(
                first,
                last_source,
                resolved_mapping,
                mic=mic,
            )
            if align_translation
            else np.zeros(3, dtype=float)
        )
    last = last_source[resolved_mapping].copy()
    if align_translation:
        last.set_scaled_positions(last.get_scaled_positions(wrap=False) + translation)

    reference_cell = cell_matrix(first)
    q0 = first.get_scaled_positions(wrap=False)
    q1 = last.get_scaled_positions(wrap=False)
    distance_cell = 0.5 * (reference_cell + cell_matrix(last))
    dq = _fractional_delta(q1, q0, distance_cell, first.pbc, mic)
    deform0 = deformation_from_cell(cell_matrix(first), reference_cell)
    deform1 = deformation_from_cell(cell_matrix(last), reference_cell)
    log_deform0 = None
    log_deform1 = None
    if not callable(cell_interpolation) and str(cell_interpolation).lower().replace("-", "_") in {
        "log",
        "log_strain",
        "logarithmic",
    }:
        log_deform0 = _symmetric_matrix_log(deform0, context="initial deformation")
        log_deform1 = _symmetric_matrix_log(deform1, context="final deformation")

    path_metadata = {
        "mapping": [int(value) for value in resolved_mapping],
        "translation_fractional_final_cell": [float(value) for value in translation],
        "align_translation": bool(align_translation),
        "cell_interpolation": "callable" if callable(cell_interpolation) else str(cell_interpolation),
        "mic": bool(mic),
    }
    images = []
    for index in range(n_images):
        lam = index / (n_images - 1)
        image = first.copy()
        q = q0 + lam * dq
        deform = _interpolate_deformation(
            lam, deform0, deform1, strategy=cell_interpolation,
            log_deform0=log_deform0, log_deform1=log_deform1,
        )
        cell = cell_from_deformation(deform, reference_cell)
        _validate_cell_matrix(cell, context=f"interpolated cell at image {index}")
        _set_geometry(image, cell, q, wrap_positions=wrap_positions)
        image.info["vcneb_path_metadata"] = path_metadata.copy()
        images.append(image)
    if minimum_distance is not None or maximum_deformation is not None:
        validate_path_geometry(
            images,
            minimum_distance=minimum_distance,
            maximum_deformation=maximum_deformation,
        )
    return images
