"""Signed discrete physical-gradient work, not a mode energy partition.

Coordinates and covectors must be a conjugate pair in a caller-declared chart.
Endpoint trapezoids only approximate its segment work; disagreement with raw
energies is a quadrature/consistency diagnostic, never an uncertainty bound,
barrier prediction or certification of the unsampled path.
"""
from __future__ import annotations

from collections.abc import Mapping
import numpy as np


def sampled_path_work(coordinates, gradients, energies, subspaces: Mapping[str, np.ndarray]):
    """Integrate each signed subspace contribution along the sampled polygon.

Columns define orthonormal, mutually orthogonal subspaces in the supplied
coordinate representation. Their union must cover it completely. Do not mix
incommensurate units in a basis; separate atomic mass-coordinate and scaled
cell blocks can nevertheless be contracted with their respective covectors.
Negative work is retained. Basis rotations within each span leave the result
unchanged. No coordinate gauge, periodic lift or calculator data is repaired.
"""
    if any(np.iscomplexobj(value) for value in (coordinates, gradients, energies)):
        raise ValueError("explicit real coordinates, covectors and energies required")
    x, g, energy = [np.asarray(value, dtype=float) for value in (coordinates, gradients, energies)]
    if (x.ndim != 2 or min(x.shape) < 1 or len(x) < 2 or g.shape != x.shape
            or energy.shape != (len(x),)
            or any(not np.isfinite(a).all() for a in (x, g, energy))):
        raise ValueError("matching finite sampled coordinates/covectors and energies required")
    if not isinstance(subspaces, Mapping) or not subspaces:
        raise ValueError("explicit complete named subspaces required")
    bases = {}
    for name, value in subspaces.items():
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise ValueError("nonempty trimmed subspace names required")
        if np.iscomplexobj(value):
            raise ValueError("explicit real subspace columns required")
        basis = np.asarray(value, dtype=float)
        if (basis.ndim != 2 or basis.shape[0] != x.shape[1] or not np.isfinite(basis).all()
                or not np.allclose(basis.T@basis, np.eye(basis.shape[1]), atol=1e-8, rtol=0)):
            raise ValueError("finite orthonormal subspace columns required")
        bases[name] = basis
    union = np.concatenate(list(bases.values()), axis=1)
    if (union.shape != (x.shape[1], x.shape[1])
            or not np.allclose(union.T@union, np.eye(x.shape[1]), atol=1e-8, rtol=0)):
        raise ValueError("subspaces must be a complete mutually orthogonal partition")
    delta, average = np.diff(x, axis=0), .5*g[:-1]+.5*g[1:]
    total = np.einsum("ni,ni->n", average, delta)
    parts = {name: np.einsum("nk,nk->n", average@basis, delta@basis)
             for name, basis in bases.items()}
    part_sum = np.sum(list(parts.values()), axis=0)
    defect = part_sum-total
    increments = np.diff(energy)
    residual = increments-total
    if any(not np.isfinite(v).all() for v in (total, defect, increments, residual, *parts.values())):
        raise ValueError("sampled-work arithmetic overflow")
    # This is an identity check, not a physical accuracy/energy-error tolerance.
    scale = max(1., float(np.max(np.abs(total))),
                float(np.max(np.sum(np.abs(list(parts.values())), axis=0))))
    if float(np.max(np.abs(defect))) > 1e-8*scale:
        raise ValueError("subspace work sum does not reproduce full sampled work")
    cumulative = np.r_[0., np.cumsum(total)]
    energy_change = energy-energy[0]
    cumulative_parts = {name:np.r_[0.,np.cumsum(value)] for name,value in parts.items()}
    if any(not np.isfinite(v).all() for v in (cumulative,energy_change,energy_change-cumulative,*cumulative_parts.values())):
        raise ValueError("cumulative sampled-work arithmetic overflow")
    return dict(
        method="endpoint-gradient trapezoids along the declared coordinate polygon",
        segment_energy_increments=increments.tolist(), segment_full_work=total.tolist(),
        segment_partition_work={name:value.tolist() for name,value in parts.items()},
        segment_energy_minus_work=residual.tolist(),
        cumulative_full_work=cumulative.tolist(),
        cumulative_partition_work={name:value.tolist() for name,value in cumulative_parts.items()},
        cumulative_energy_change=energy_change.tolist(),
        cumulative_energy_minus_work=(energy_change-cumulative).tolist(),
        maximum_partition_sum_defect=float(np.max(np.abs(defect))),
        maximum_segment_energy_minus_work=float(np.max(np.abs(residual))),
        maximum_cumulative_energy_minus_work=float(np.max(np.abs(energy_change-cumulative))),
        endpoint_energy_minus_work=float(energy_change[-1]-cumulative[-1]),
        physical_error_bound_measured=False,
        limitations=["signed path-dependent work, not state-function energies assigned to modes",
                     "not an error bound, NEB-force integral, conditional surface or stationary saddle",
                     "a coarse quadrature residual does not isolate stress/force error from unsampled nonlinearity"],
    )


def _mode_groups(modes, groups, tol):
    from .phonons import identify_acoustic_modes

    if not np.isfinite(tol) or tol < 0:
        raise ValueError("frequency tolerance must be finite and nonnegative")
    acoustic, _ = identify_acoustic_modes(modes.eigenvectors, modes.masses_amu)
    freq = modes.frequencies_cm1
    optical = sorted(set(range(len(freq))) - set(acoustic), key=freq.__getitem__)
    blocks = []
    for i in optical:
        if not blocks or freq[i] - freq[blocks[-1][-1]] > tol:
            blocks.append([])
        blocks[-1].append(i)
    if groups is None:
        groups = {"m" + "_".join(map(str, block)): block for block in blocks}
    if not isinstance(groups, Mapping):
        raise ValueError("groups must map names to optical mode indices")
    result, used = {}, set(acoustic)
    for name, indices in groups.items():
        indices = list(indices)
        if (not isinstance(name, str) or not name.strip() or name != name.strip()
                or name in {"other", "acoustic", "translation", "cell"}):
            raise ValueError("invalid or reserved group name")
        if not indices or any(isinstance(i, (bool, np.bool_)) or
                              not isinstance(i, (int, np.integer)) or i not in optical
                              for i in indices):
            raise ValueError("supply nonempty groups of zero-based optical mode indices")
        if len(set(indices)) != len(indices) or used.intersection(indices):
            raise ValueError("overlapping mode groups")
        if any(set(block).intersection(indices) and not set(block).issubset(indices)
               for block in blocks):
            raise ValueError("keep each degenerate multiplet in one group")
        result[name] = list(map(int, indices))
        used.update(indices)
    remaining = sorted(set(optical) - used)
    if remaining:
        result["other"] = remaining
    result["acoustic"] = acoustic.tolist()
    return result


def phonon_path_work(images, reference, modes, *, groups=None, pressure_GPa=0.0,
                     degeneracy_cm1=0.1, energy_key="energy"):
    """Resolve a sampled enthalpy rise using physical forces and ASE stresses.

    Supply a continuously unwrapped ASE band with cached single-point results,
    a fixed registered reference, and its GammaModes in the same atom order.
    The phonon masses define the metric. Group indices are zero-based, e.g.
    groups={"soft": [0, 1, 2]}. By default group adjacent optical frequencies
    within degeneracy_cm1. Unselected optical modes are reported as 'other'.
    Separate rigid translation from the internal displacement before projection.
    'acoustic' measures residual overlap with the numerical acoustic triplet.
    'cell' includes hydrostatic pressure. All energies and work are eV per cell.

    The peak is the highest sampled H, possibly an endpoint. The two directions
    share this peak and the same reference. Contributions depend on the path
    and basis. Removing a mode and reoptimizing poses a different question.
    """
    from ase.stress import voigt_6_to_full_3x3_stress
    from ase.units import GPa
    from .continuous_projection import continuous_reference_coordinates
    from .phonons import translation_basis

    if len(images) < 2 or len(reference) != modes.n_atoms:
        raise ValueError("need at least two images and matching reference modes")
    if not np.allclose(reference.get_masses(), modes.masses_amu, rtol=1e-4, atol=1e-6):
        raise ValueError("phonon masses must match the registered reference in path order")
    if energy_key not in ("energy", "free_energy") or not np.isfinite(pressure_GPa):
        raise ValueError("supply energy or free_energy and finite pressure")
    ids = _mode_groups(modes, groups, degeneracy_cm1)
    chart = continuous_reference_coordinates(images, reference)
    F = chart["deformation_gradients"]
    varying = any(not np.array_equal(a.cell.array, images[0].cell.array) for a in images)
    pressure = pressure_GPa * GPa
    root = np.sqrt(modes.masses_amu)[:, None]
    rigid = translation_basis(modes.masses_amu)
    n = len(images)
    x = (chart["displacements_A"] * root).reshape(n, -1)
    g = np.empty_like(x)
    cell_g = np.zeros_like(F)
    enthalpy = np.empty(n)
    for i, a in enumerate(images):
        if np.linalg.det(a.cell.array) <= 0:
            raise ValueError("positive cell determinant required")
        calc = a.calc
        if calc is None or calc.check_state(a):
            raise ValueError(f"image {i} lacks matching cached calculator data")

        def cached(key, shape):
            value = calc.results.get(key)
            if value is None or np.shape(value) != shape or not np.isfinite(value).all():
                raise ValueError(f"image {i} needs cached finite {key} with shape {shape}")
            return value

        volume = a.get_volume()
        enthalpy[i] = cached(energy_key, ()) + pressure * volume
        g[i] = (-(cached("forces", (len(a), 3)) @ F[i]) / root).ravel()
        if varying:
            stress = np.asarray(calc.results.get("stress"), dtype=float)
            if np.shape(stress) == (6,):
                stress = voigt_6_to_full_3x3_stress(stress)
            if (stress.shape != (3, 3) or not np.isfinite(stress).all()
                    or not np.allclose(stress, stress.T, atol=1e-10, rtol=1e-8)):
                raise ValueError(f"image {i} needs cached symmetric stress for variable cell")
            cell_g[i] = volume * (stress + pressure * np.eye(3)) @ np.linalg.inv(F[i]).T

    # Orthogonally split the rigid translation before projecting the remainder
    # on the measured phonons, which may include small acoustic sum-rule errors.
    def split(a):
        t = a @ rigid
        return np.column_stack([a - t @ rigid.T, t])

    coords = np.column_stack([split(x), (F - F[0]).reshape(n, 9)])
    gradients = np.column_stack([split(g), cell_g.reshape(n, 9)])
    width = x.shape[1]
    parts = {key: np.pad(modes.eigenvectors[:, ix], ((0, 12), (0, 0)))
             for key, ix in ids.items()}
    parts["translation"] = np.eye(width + 12, 3, k=-width)
    parts["cell"] = np.eye(width + 12, 9, k=-width-3)
    work = sampled_path_work(coords, gradients, enthalpy, parts)
    peak = int(np.argmax(enthalpy))

    def side(start):
        delta = coords[peak, :width] - coords[start, :width]
        squared = float(delta @ delta)
        fractions = {key: (float(np.linalg.norm(delta @ modes.eigenvectors[:, ix])**2 / squared)
                           if squared > 1e-24 else None) for key, ix in ids.items()}
        channels = {k: values[peak] - values[start]
                    for k, values in work["cumulative_partition_work"].items()}
        rise = float(enthalpy[peak] - enthalpy[start])
        return dict(rise_eV=rise, work_eV=channels, residual_eV=rise - sum(channels.values()),
                    internal_displacement_fractions=fractions)

    return dict(peak_index=peak, peak_is_endpoint=peak in (0, n-1),
                groups=ids, frequencies_cm1=modes.frequencies_cm1.tolist(),
                pressure_GPa=float(pressure_GPa), energy_key=energy_key,
                enthalpy_eV=enthalpy.tolist(), forward=side(0), reverse=side(-1),
                **work)
