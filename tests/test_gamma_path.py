"""Mode selection and signed projections in the original reference frame."""
from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms

import phoneb as ph
from phoneb.demo import example_inputs


def test_optical_groups_are_sorted_and_keep_whole_multiplets():
    ref, modes, images = example_inputs()
    modes = replace(modes, frequencies_cm1=[1, 0, -1, 200.05, -2, 200])
    assert modes.optical_groups() == ((4,), (5, 3))
    assert modes.optical_groups(0.001) == ((4,), (5,), (3,))
    with pytest.raises(ValueError, match="degenerate"):
        ph.PhoNEB(images, cell="fixed", reference=ref, modes=modes, selected=[3])
    with pytest.raises(ValueError, match="tolerance"):
        modes.optical_groups(-1)
    with pytest.raises(ValueError, match="acoustic"):
        replace(modes, eigenvectors=np.eye(6)).optical_groups()


def test_projection_accepts_band_iterator():
    reference, modes, images = example_inputs()
    band = ph.PhoNEB(images, cell="fixed")
    expected = modes.project_path(images, reference=reference)
    actual = modes.project_path(band.iterimages(), reference=reference)
    np.testing.assert_array_equal(actual, expected)


def test_projection_preserves_winding_and_removes_mass_weighted_translation():
    ref = Atoms("HHe", masses=[1, 4], cell=[10, 8, 7], pbc=True,
                scaled_positions=[[0.1, 0.2, 0.3], [0.4, 0.6, 0.5]])
    vectors = np.kron([[1, 2], [2, -1]], np.eye(3)) / np.sqrt(5)
    modes = ph.GammaModes(ref.get_masses(), np.zeros(6), [0, 0, 0, -1, 2, 2], vectors, False)
    images = [ref.copy() for _ in range(3)]
    for i, image in enumerate(images):
        image.positions[0, 0] += 3 * i
        image.translate([0, i, 0])
        image.set_cell([10 + i, 8, 7], scale_atoms=True)
    original = [a.copy() for a in images]
    u = ph.continuous_reference_coordinates(images, ref)["displacements_A"]
    raw = modes.project_path(images, reference=ref, remove_translation=False)
    np.testing.assert_array_equal(raw, ph.project_displacements_onto_gamma_modes(u, modes))
    centered = u - np.average(u, axis=1, weights=ref.get_masses())[:, None, :]
    q = modes.project_path(images, reference=ref)
    np.testing.assert_array_equal(q, ph.project_displacements_onto_gamma_modes(centered, modes))
    np.testing.assert_allclose(q[:, :3], 0, atol=1e-14)
    np.testing.assert_allclose(q[:, 3], np.array([0, 6, 12]) / np.sqrt(5), atol=1e-14)
    assert raw[-1, 1] == pytest.approx(2 * np.sqrt(5))
    assert images == original


def test_degenerate_group_weight_is_invariant_under_basis_rotation():
    ref, modes, images = example_inputs()
    modes = replace(modes, frequencies_cm1=[0, 0, 0, -5, -5, 7])
    group = modes.optical_groups()[0]
    rotated = modes.eigenvectors.copy()
    rotated[:, group] = rotated[:, group] @ (np.array([[1, 1], [-1, 1]]) / np.sqrt(2))
    q = modes.project_path(images, reference=ref)
    q_rot = replace(modes, eigenvectors=rotated).project_path(images, reference=ref)
    np.testing.assert_allclose(np.linalg.norm(q[:, group], axis=1),
                               np.linalg.norm(q_rot[:, group], axis=1))
    np.testing.assert_array_equal(ph.mode_contribution_fractions(q)[4], 0)


@pytest.mark.parametrize("case, message", [
    ("reference", "masses"), ("image", "masses"), ("species", "ordered atoms"),
    ("periodicity", "PBC"), ("half", "half-cell"), ("folded", "continuous"),
])
def test_projection_rejects_inconsistent_inputs(case, message):
    ref, modes, images = example_inputs()
    if case == "reference":
        ref.set_masses([1, 2])
    elif case == "image":
        images[1].set_masses([1, 2])
    elif case == "species":
        ref.set_chemical_symbols(["H", "He"])
    elif case == "periodicity":
        ref.pbc = False
    elif case == "half":
        images[1].positions[0, 1] += 6
    elif case == "folded":
        images[-1].positions[0, 1] -= 12
    with pytest.raises(ValueError, match=message):
        modes.project_path(images, reference=ref)
