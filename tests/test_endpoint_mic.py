"""The endpoint branch, assignment and distance report must use the same metric."""
from itertools import product

import numpy as np
import pytest
from ase import Atoms

import phoneb as ph


def atom(cell, q, pbc=True):
    return Atoms("H", cell=cell, scaled_positions=[q], pbc=pbc)


def displacement(images):
    return np.array([a.get_scaled_positions(wrap=False)[0] for a in images])


@pytest.mark.parametrize("guided", [False, True])
def test_public_interpolation_takes_the_short_branch_by_default(guided):
    a = atom([10] * 3, [.95, 0, 0])
    b = atom([10] * 3, [.05, 0, 0])
    options = {"mode": ph.Mode([[0, 1, 0]])} if guided else {}
    images = ph.interpolate(a, b, 3, **options)
    np.testing.assert_allclose(displacement(images)[:, 0], [.95, 1., 1.05])
    assert images[0].info["vcneb_path_metadata"]["mic"] is True
    raw = ph.interpolate(a, b, 3, mic=False, **options)
    legacy = ph.mode_guided_path if guided else ph.interpolate_vcneb
    np.testing.assert_allclose(displacement(raw)[:, 0], [.95, .5, .05])
    np.testing.assert_array_equal(displacement(raw), displacement(legacy(a, b, 3, **options)))
    np.testing.assert_allclose(b.positions, [[.5, 0, 0]])


def test_winding_nonperiodic_and_half_cell_conventions():
    a = atom([8] * 3, [0, 0, 0], [True, True, False])
    b = atom([8] * 3, [1, .5, .95], a.pbc)
    short = ph.interpolate(a, b, 5)
    np.testing.assert_allclose(displacement(short)[-1], [0, .5, .95])
    explicit = ph.interpolate(a, b, 5, mic=False)
    np.testing.assert_allclose(displacement(explicit)[:, 0], np.linspace(0, 1, 5))


SKEW = [[4, 0, 0], [3, 3, 0], [0, 0, 7]]


@pytest.mark.parametrize("cell, final_cell, delta, pbc", [
    (SKEW, SKEW, [.49, .48, .1], [True] * 3),
    (SKEW, [4, 6, 9], [.49, .48, .1], [True] * 3),
    # A short a-b vector invalidates a shortcut based on the unreduced lengths.
    ([[10, 0, 0], [9.9, .5, 0], [0, 0, 8]], None, [.49, -.4, 0], [True] * 3),
    # The non-periodic vector can have a large in-plane component.
    ([[2, 0, 0], [0, 2, 0], [9, 5, 6]], None, [.2, .3, .9], [True, True, False]),
    (SKEW, None, [.2, .8, .8], [True, False, False]),
    (SKEW, None, [.2, .8, .8], [False] * 3),
])
def test_endpoint_and_mapping_match_cartesian_lattice_search(cell, final_cell, delta, pbc):
    a = atom(cell, [0, 0, 0], pbc)
    b = atom(final_cell or cell, delta, pbc)
    metric = (a.cell.array + b.cell.array) / 2
    shifts = list(product(*(range(-6, 7) if p else [0] for p in pbc)))
    candidates = delta - np.array(shifts)
    distances = np.linalg.norm(candidates @ metric, axis=1)
    expected = candidates[np.argmin(distances)]
    images = ph.interpolate(a, b, 5, align_cells=False, mic=True)
    np.testing.assert_allclose(displacement(images), np.linspace(np.zeros(3), expected, 5), atol=1e-12)
    record = ph.validate_atom_mapping(a, b, mic=True)["records"][0]
    np.testing.assert_allclose(record["fractional_delta"], expected, atol=1e-12)
    assert record["distance_A"] == pytest.approx(min(distances))
    raw = ph.interpolate(a, b, 5, align_cells=False, mic=False)
    np.testing.assert_allclose(displacement(raw)[-1], delta, atol=1e-12)


def test_auto_assignment_uses_the_same_short_images():
    a = Atoms("H2", cell=SKEW, pbc=True, scaled_positions=[[0, 0, 0], [.35, .35, 0]])
    b = a.copy()
    b.set_scaled_positions([[.49, .48, 0], [.29, .30, 0]])
    assert ph.infer_atom_mapping(a, b, mic=True) == [0, 1]
    assert ph.infer_atom_mapping(a, b, mic=False) == [1, 0]
    images = ph.interpolate(a, b, 3, mapping="auto", align_cells=False)
    assert images[0].info["vcneb_path_metadata"]["mapping"] == [0, 1]
    np.testing.assert_allclose(displacement(images)[-1], [-.51, .48, 0], atol=1e-12)


def test_mapping_on_oblique_layer_without_a_third_vector():
    cell = np.array([[4., 0., 0.], [3., 3., 0.], [0., 0., 0.]])
    a = Atoms("H", positions=[[0., 0., 0.]], cell=cell, pbc=[True, True, False])
    b = a.copy()
    b.positions[0] = [.49, .48, 0.] @ cell

    assert ph.infer_atom_mapping(a, b, mic=True) == [0]
    record = ph.validate_atom_mapping(a, b, mic=True)["records"][0]
    # Subtracting a gives (-0.60, 1.44, 0) in Cartesian coordinates.
    np.testing.assert_allclose(record["fractional_delta"], [-.51, .48, 0.])
    assert record["distance_A"] == pytest.approx(1.56)
    raw = ph.validate_atom_mapping(a, b, mic=False)["records"][0]
    np.testing.assert_allclose(raw["fractional_delta"], [.49, .48, 0.])
    with pytest.raises(ValueError, match="positive determinant"):
        ph.interpolate(a, b, 3)
