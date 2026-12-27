"""Report forces from evaluated arrays without invoking an ASE calculator."""

import numpy as np


def max_vector_norm(force):
    """Largest Euclidean norm of a three-component block."""
    return float(np.linalg.norm(force.reshape(-1, 3), axis=1).max())


def _components(force, tangent):
    parallel = float(np.dot(force, tangent))
    return parallel, force - parallel * tangent


def _constraint_norms(allowed, reaction):
    return {
        "allowed_true_generalized_force_norm_eV_per_A": float(np.linalg.norm(allowed)),
        "allowed_true_generalized_force_max_vector_eV_per_A": max_vector_norm(allowed),
        "constraint_reaction_force_norm_eV_per_A": float(np.linalg.norm(reaction)),
        "constraint_reaction_force_max_vector_eV_per_A": max_vector_norm(reaction),
    }


def _spacing(positions, i):
    left = float(np.linalg.norm(positions[i] - positions[i - 1]))
    right = float(np.linalg.norm(positions[i + 1] - positions[i]))
    return left, right


def curvature(positions, energies, i):
    left, right = _spacing(positions, i)
    if left > 1e-14 and right > 1e-14:
        slope_plus = (energies[i + 1] - energies[i]) / right
        slope_minus = (energies[i] - energies[i - 1]) / left
        return float(2.0 * (slope_plus - slope_minus) / (right + left))
    return None


def no_saddle():
    return {
        "image_index": None,
        "is_climbing": False,
        "is_local_peak": False,
        "has_interior_barrier": False,
        "interior_peak_indices": [],
        "interior_barrier_indices": [],
        "ci_warning": "At least three images are required for an interior saddle candidate",
        "relative_enthalpy_eV": None,
        "residual_generalized_force_eV_per_A": 0.0,
        "tangential_force_eV_per_A": 0.0,
        "perpendicular_force_eV_per_A": 0.0,
        "true_tangential_force_eV_per_A": 0.0,
        "true_perpendicular_force_eV_per_A": 0.0,
        "true_generalized_force_max_vector_eV_per_A": 0.0,
        "allowed_true_tangential_force_eV_per_A": 0.0,
        "allowed_true_perpendicular_force_eV_per_A": 0.0,
        "allowed_true_generalized_force_norm_eV_per_A": 0.0,
        "allowed_true_generalized_force_max_vector_eV_per_A": 0.0,
        "constraint_reaction_force_norm_eV_per_A": 0.0,
        "constraint_reaction_force_max_vector_eV_per_A": 0.0,
        "tangent_curvature_eV_per_A2": None,
    }


def saddle_forces(residual, physical, allowed, tangent):
    """The saddle report retains both the raw and the projected tangent force."""
    parallel, perpendicular = _components(residual, tangent)
    true_parallel, true_perpendicular = _components(physical, tangent)
    allowed_parallel, allowed_perpendicular = _components(allowed, tangent)
    return {
        "residual_generalized_force_eV_per_A": max_vector_norm(residual),
        "tangential_force_eV_per_A": parallel,
        "perpendicular_force_eV_per_A": float(np.linalg.norm(perpendicular)),
        "true_tangential_force_eV_per_A": true_parallel,
        "true_perpendicular_force_eV_per_A": float(np.linalg.norm(true_perpendicular)),
        "true_generalized_force_max_vector_eV_per_A": max_vector_norm(physical),
        "allowed_true_tangential_force_eV_per_A": allowed_parallel,
        "allowed_true_perpendicular_force_eV_per_A": float(np.linalg.norm(allowed_perpendicular)),
        **_constraint_norms(allowed, physical - allowed),
    }


def image_forces(atom_forces, stress, cell_force, generalized, allowed, reaction, *, has_modes):
    cell_block = generalized[atom_forces.size:]
    fields = {
        "max_atom_force_eV_per_A": max_vector_norm(atom_forces),
        "stress_available": stress is not None,
        "max_stress_eV_per_A3": float(np.max(np.abs(stress))) if stress is not None else None,
        "stress_eV_per_A3": stress.tolist() if stress is not None else None,
        "cell_force_eV": cell_force.tolist(),
        "max_cell_force_eV": float(np.max(np.abs(cell_force))),
        "max_true_generalized_force_eV_per_A": max_vector_norm(generalized),
        "cell_generalized_force_norm_eV_per_A": float(np.linalg.norm(cell_block)),
        **_constraint_norms(allowed, reaction),
    }
    if has_modes:
        # Keep both 0.1 names for the same excluded force.
        fields["raw_force_orthogonal_to_mode_subspace_norm_eV_per_A"] = fields[
            "constraint_reaction_force_norm_eV_per_A"
        ]
        fields["raw_force_orthogonal_to_mode_subspace_max_vector_eV_per_A"] = fields[
            "constraint_reaction_force_max_vector_eV_per_A"
        ]
    return fields


def interior_forces(i, positions, tangent, allowed, residual, k, *, climbing):
    """The path report uses the allowed physical force for true_* components."""
    parallel, perpendicular = _components(allowed, tangent)
    left, right = _spacing(positions, i)
    spring = k * (right - left) * tangent
    return {
        "is_climbing_image": climbing,
        "spacing_minus_A": left,
        "spacing_plus_A": right,
        "true_tangential_force_eV_per_A": parallel,
        "true_perpendicular_force_eV_per_A": float(np.linalg.norm(perpendicular)),
        "true_perpendicular_force_max_vector_eV_per_A": max_vector_norm(perpendicular),
        "spring_force_eV_per_A": float(np.linalg.norm(spring)),
        "spring_force_max_vector_eV_per_A": max_vector_norm(spring),
        "neb_residual_generalized_force_eV_per_A": max_vector_norm(residual),
        "neb_residual_force_euclidean_eV_per_A": float(np.linalg.norm(residual)),
    }


def endpoint_forces():
    """Fixed endpoints have neither a path tangent nor an NEB residual."""
    return {
        "is_climbing_image": False,
        "spacing_minus_A": None,
        "spacing_plus_A": None,
        "true_tangential_force_eV_per_A": None,
        "true_perpendicular_force_eV_per_A": None,
        "true_perpendicular_force_max_vector_eV_per_A": None,
        "spring_force_eV_per_A": None,
        "spring_force_max_vector_eV_per_A": None,
        "neb_residual_generalized_force_eV_per_A": None,
        "neb_residual_force_euclidean_eV_per_A": None,
    }
