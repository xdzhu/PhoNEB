"""Independent energy and lattice tests for the public API."""
import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from ase.calculators.fd import FiniteDifferenceCalculator
from ase.units import GPa
from scipy.spatial.transform import Rotation

import phoneb as ph
from phoneb.demo import example_inputs, Pair


@pytest.mark.parametrize("cell,axes,tilt,rank", [
    ("fixed", None, False, 0), ("fixed", "c", False, 3),
    ("fixed", "ab", False, 1), ("fixed", "ab", True, 3),
    ("unfixed", None, False, 9), ("variable", None, False, 9),
])
def test_rotated_lattice_work_and_allowed_motion(cell, axes, tilt, rank):
    # A tangent entirely along atom 0 makes all lattice and atom 1 directions
    # perpendicular to the path. Their NEB force is testable against E + pV.
    rotation = Rotation.from_rotvec([.4, -.2, .55]).as_matrix()
    h = np.array([[4.9, 0, 0], [-1.1, 4.1, 0], [0, 0, 5.4]]) @ rotation.T
    mid = Atoms("Cu2", scaled_positions=[[.1, .1, .1], [.45, .38, .34]], cell=h, pbc=True)
    images = []
    for dx in (-.08, 0., .08):
        image = mid.copy()
        image.positions[0, 0] += dx
        image.calc = EMT()
        images.append(image)
    p = 1.1 if cell != "fixed" else 0.
    band = ph.PhoNEB(images, cell=cell, fixed_axes=axes, allow_tilt=tilt,
                     cell_scale=5., pressure_gpa=p)
    force = band.get_forces().ravel()
    x = band.get_x()
    delta = 1e-5
    increments = []
    for i in range(3, len(x)):
        trial = []
        for sign in [-1., 1.]:
            y = x.copy()
            y[i] += sign * delta
            a = band.candidate_images_from_x(y)[1]
            a.calc = EMT()
            trial.append(a.get_potential_energy() + p * GPa * a.get_volume())
        assert force[i] == pytest.approx((trial[0] - trial[1]) / (2 * delta), abs=2.e-7)
        if i >= 6:
            increments.append((a.cell.array - h) / delta)
    changes = np.array(increments)
    assert np.linalg.matrix_rank(changes.reshape(9, 9), tol=1e-8) == rank
    if axes == "c":
        np.testing.assert_allclose(changes[:, 2], 0., atol=1.e-9)
        np.testing.assert_allclose(changes[:, :2] @ rotation[:, 2], 0., atol=1.e-9)
        assert np.linalg.norm(force[6:]) > 1.e-3
    if axes == "ab":
        np.testing.assert_allclose(changes[:, :2], 0., atol=1.e-9)
        if not tilt:
            np.testing.assert_allclose(changes[:, 2] @ rotation[:, :2], 0., atol=1.e-9)


class Energy(Calculator):
    """A double well coupled to independent a and c lattice springs."""
    implemented_properties = ["energy"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        r = atoms.get_scaled_positions(wrap=False) * 12
        x, y, z = (r[0] - r[1] + [5., 0, 0]) / np.sqrt(2)
        b = 1 - x*x
        a, _, c = atoms.cell.lengths()
        self.results = dict(energy=b*b + 2*(y-.3*b)**2 + 3*(z+.2*b)**2
                            + (a-12-.1*b)**2 + 2*(c-12-.15*b)**2)


@pytest.mark.parametrize("cell,axes,rank,a,c,offset", [
    ("fixed", None, 0, 12., 12., .055), ("fixed", "c", 3, 12.10, 12., .045),
    ("fixed", "ab", 1, 12., 12.15, .010), ("unfixed", None, 9, 12.10, 12.15, 0.),
])
def test_stage_barriers_are_minima_under_the_same_boundary(cell, axes, rank, a, c, offset, tmp_path):
    ref, modes, band = example_inputs()
    dirs = []

    def factory(i, atoms, directory):
        assert isinstance(atoms, Atoms)
        assert directory.is_dir() and directory.name == f"image_{i:04d}"
        dirs.append(directory)
        return FiniteDifferenceCalculator(Energy(), eps_disp=1.e-5, eps_strain=1.e-6,
                                          force_consistent=False)

    result = ph.release(band[::4], ref, modes, [[3], [3, 4], "all"],
                        cell=cell, fixed_axes=axes, cell_scale=12., calculator_factory=factory,
                        workdir=tmp_path, fmax=.003, pre_fmax=.04)
    assert len(set(dirs)) == len(dirs) == 9
    assert [s["internal_rank"] for s in result.stages] == [1, 2, 3]
    assert [s["cell_rank"] for s in result.stages] == [rank]*3
    assert result.converged and result.climb_active
    # Each blocked lattice spring retains its energy at the symmetry plane.
    assert [s["forward_eV"] for s in result.stages] == pytest.approx(
        np.array([1.300, 1.120, 1.000]) + offset, abs=.002)
    for images in result.bands:
        np.testing.assert_allclose(images[1].cell.lengths(), [a, 12., c], atol=.004)
        for image in images:
            for axis in axes or ("abc" if cell == "fixed" else ""):
                j = "abc".index(axis)
                np.testing.assert_allclose(image.cell[j], ref.cell[j], atol=1.e-10, rtol=0)
    assert result.barrier_eV == pytest.approx(1. + offset, abs=.002)


@pytest.mark.parametrize("axes,row", [("c", 2), ("ab", 0), (None, 1)])
def test_invalid_seed_before_factory(axes, row):
    ref, modes, band = example_inputs()
    band[4].cell[row, row] += 1.
    with pytest.raises(ValueError, match="image 4"):
        ph.release(band, ref, modes, ["all"], cell="fixed", fixed_axes=axes,
                   calculator_factory=lambda *_: pytest.fail("factory called"))


def test_settings_and_in_memory_relaxation():
    _, _, images = example_inputs()
    with pytest.raises(TypeError):
        ph.PhoNEB(images)
    for opts in (dict(cell="unfixed", fixed_axes="c"), dict(cell="fixed", fixed_axes="xy"),
                 dict(cell="fixed", fixed_axes="c", pressure_gpa=1), dict(cell="fixed", allow_tilt=True)):
        with pytest.raises(ValueError):
            ph.PhoNEB(images, **opts)
    with pytest.raises(ValueError, match="climb"):
        ph.relax(images, cell="fixed", climb=False, climb_after=2)
    result = ph.relax(images, cell="fixed", climb=True, fmax=.003,
                      calculator_factory=lambda index, atoms, directory: Pair())
    assert result.barrier_eV == pytest.approx(1., abs=.002)
    assert result.converged and result.climb_active
    assert isinstance(result.band, ph.PhoNEB)
    assert result.band.boundary.report() == result.boundary
    assert result.reverse_eV == pytest.approx(1., abs=.002)
