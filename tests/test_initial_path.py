"""Calculator-free path contracts, including the original core import paths."""
import numpy as np
import pytest
from ase import Atoms

import phoneb as ph
from phoneb import core, path


@pytest.mark.parametrize("mapping", ["auto", [1, 2, 0]])
def test_translation_in_periodic_axes_only(mapping):
    start = Atoms("HeLiLi", cell=[4, 6, 8], pbc=[True, True, False],
                  scaled_positions=[[0, 0, 0.1], [0.2, 0.8, 0.4], [0.7, 0.3, 0.6]])
    end = start[[2, 0, 1]]
    end.translate([3, -1.5, 0.8])
    before = end.positions.copy()
    images = ph.interpolate(start, end, 3, mapping=mapping, mic=True, align_translation=True)
    record = images[0].info["vcneb_path_metadata"]
    assert record["mapping"] == [1, 2, 0]
    np.testing.assert_allclose(record["translation_fractional_final_cell"], [0.25, 0.25, 0])
    np.testing.assert_allclose(images[1].positions, start.positions + [0, 0, 0.4], atol=1e-14)
    np.testing.assert_array_equal(end.positions, before)


def test_geometry_folds_and_coincident_images():
    a = Atoms("H", positions=[[0, 0, 0]], cell=[4, 4, 4], pbc=True)
    b = a.copy()
    b.translate([1, 0, 0])
    chain = [a, b, a, a, b]
    report = path.path_geometry_diagnostics(chain, fold_cosine_threshold=0)
    assert report["segment_lengths_A"] == [1, 1, 0, 1]
    assert report["adjacent_segment_cosines"] == [-1, None, None]
    assert report["folded_junctions"] == [1]
    assert report["zero_length_segments"] == [2]
    with pytest.raises(ValueError, match="path fold at image 1"):
        core.validate_path_geometry(chain, fold_cosine_threshold=0)


def test_custom_interpolation_and_legacy_imports():
    a = Atoms("H", positions=[[1, 2, 3]], cell=[4, 4, 4], pbc=True)
    b = a.copy()
    b.set_cell([8, 4, 4], scale_atoms=True)
    calls = []

    def interpolate_cell(t, first, last):
        calls.append(t)
        first[0, 0] = 1.0 + t**2 * (last[0, 0] - 1.0)
        return first

    assert core.interpolate_vcneb is path.interpolate_vcneb
    assert ph.validate_atom_mapping is path.validate_atom_mapping
    images = core.interpolate_vcneb(a, b, 5, cell_interpolation=interpolate_cell)
    assert calls == [0.25, 0.5, 0.75]
    np.testing.assert_allclose([im.cell[0, 0] for im in images], [4, 4.25, 5, 6.25, 8])
    np.testing.assert_allclose(images[2].positions, [[1.25, 2, 3]])
