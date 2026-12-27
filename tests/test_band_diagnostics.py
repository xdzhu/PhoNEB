"""Distinguish projected, physical and climbing-image diagnostics."""
import numpy as np
import pytest

from phoneb import PhoNEB
from phoneb.demo import Pair, example_inputs


def test_saddle_and_path_keep_their_legacy_force_conventions():
    ref, modes, images = example_inputs()
    for image in images:
        image.calc = Pair()
    band = PhoNEB(images, cell="fixed", reference=ref, modes=modes, selected=[3])
    path = band.path_diagnostics()
    saddle = band.saddle_diagnostics()
    peak = path["images"][4]
    assert saddle["image_index"] == path["highest_image_index"] == 4
    assert saddle["interior_barrier_indices"] == path["interior_barrier_indices"] == [4]
    # The two transverse components of the pair force are excluded by mode 3.
    assert saddle["true_perpendicular_force_eV_per_A"] == pytest.approx(np.sqrt(2 * 1.2**2))
    assert peak["true_perpendicular_force_eV_per_A"] == pytest.approx(0, abs=1e-9)
    assert saddle["allowed_true_perpendicular_force_eV_per_A"] == peak["true_perpendicular_force_eV_per_A"]
    assert peak["constraint_reaction_force_norm_eV_per_A"] == saddle["constraint_reaction_force_norm_eV_per_A"]
    assert peak["raw_force_orthogonal_to_mode_subspace_norm_eV_per_A"] == peak["constraint_reaction_force_norm_eV_per_A"]
    assert saddle["tangent_curvature_eV_per_A2"] < 0
    assert not peak["stress_available"] and peak["stress_eV_per_A3"] is None
    assert path["images"][0]["spacing_minus_A"] is None


def test_two_endpoints_have_no_saddle_and_need_no_calculators():
    _, _, images = example_inputs()
    report = PhoNEB(images[::8], cell="fixed", climb=True).saddle_diagnostics()
    assert report["image_index"] is None
    assert report["is_climbing"] is False
    assert report["tangent_curvature_eV_per_A2"] is None
    assert report["interior_peak_indices"] == []
    assert report["constraint_reaction_force_norm_eV_per_A"] == 0
