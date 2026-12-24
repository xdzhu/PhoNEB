"""Independent ASE and energy finite-difference references for the NEB force."""

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from ase.mep import NEB
from ase.mep.neb import ImprovedTangentMethod
from ase.optimize import FIRE

from phoneb import run_vcneb
from phoneb.core import VCNEB, cell_force


@pytest.mark.parametrize("energies", [
    [1., 3., 2.], [2., 3., 1.], [3., 1., 2.], [2., 1., 3.],
    [1., 2., 3.], [3., 2., 1.], [1., 3., 1.], [3., 1., 3.],
])
def test_tangent_matches_ase_at_asymmetric_extrema(energies):
    points = [np.array(p) for p in [[0., 0., 0.], [1., 0., 0.], [1.5, 1., 0.]]]
    expected = ImprovedTangentMethod(None).get_tangent(
        SimpleNamespace(energies=np.array(energies)),
        SimpleNamespace(t=points[1] - points[0]),
        SimpleNamespace(t=points[2] - points[1]), 1,
    )
    np.testing.assert_allclose(
        VCNEB._tangent(None, 1, np.array(energies), points), expected, atol=1e-14,
    )


class MullerBrown(Calculator):
    """Standard four-Gaussian Muller--Brown potential, scaled by 0.01 eV."""

    implemented_properties = ["energy", "forces", "stress"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        x, y, _ = self.atoms.positions[0]
        dx = x - np.array([1., 0., -.5, -1.])
        dy = y - np.array([0., .5, 1.5, 1.])
        a = np.array([-1., -1., -6.5, .7])
        b = np.array([0., 0., 11., .6])
        c = np.array([-10., -10., -6.5, .7])
        terms = .01 * np.array([-200., -100., -170., 15.]) * np.exp(
            a * dx**2 + b * dx * dy + c * dy**2)
        self.results = {
            "energy": float(terms.sum()),
            "forces": np.array([[-np.dot(terms, 2*a*dx + b*dy),
                                  -np.dot(terms, b*dx + 2*c*dy), 0.]]),
            "stress": np.zeros(6),
        }


def _images(count):
    start, end = np.array([-.558, 1.442, 0.]), np.array([.623, .028, 0.])
    images = [Atoms("H", positions=[start + t*(end-start)], cell=np.eye(3)*20,
                    pbc=False) for t in np.linspace(0, 1, count)]
    for image in images:
        image.calc = MullerBrown()
    return images


def test_muller_brown_force_matches_energy_finite_difference():
    atoms = _images(7)[2]
    center = atoms.positions.copy()
    forces = atoms.get_forces()
    for axis in (0, 1):
        values = []
        for sign in (1, -1):
            atoms.positions[:] = center
            atoms.positions[0, axis] += sign * 1e-6
            values.append(atoms.get_potential_energy())
        assert forces[0, axis] == pytest.approx(-(values[0]-values[1])/2e-6, abs=1e-8)


@pytest.mark.parametrize("count", [7, 11])
@pytest.mark.parametrize("climb", [False, True])
def test_muller_brown_path_energy_and_steps_match_ase(count, climb):
    actual, reference = _images(count), _images(count)
    # Both codes use identical FIRE defaults, initial images and stopping rules.
    # CI starts after an ordinary-NEB preconvergence, with a fresh FIRE history.
    stages = [(False, .05), (True, .01)] if climb else [(False, .01)]
    steps = []
    for use_ci, fmax in stages:
        chain, optimizer = run_vcneb(
            actual, k=.5, climb=use_ci, cell_mask=np.zeros((3, 3)),
            optimizer="FIRE", fmax=fmax, steps=400, logfile=None,
            trajectory=None, snapshot_dir=None,
        )
        neb = NEB(reference, k=.5, climb=use_ci, method="improvedtangent")
        ase_optimizer = FIRE(neb, logfile=None)
        assert ase_optimizer.run(fmax=fmax, steps=400), "ASE reference did not converge"
        assert chain.gradient_norm(-chain.get_forces().reshape(-1)) < fmax
        assert optimizer.nsteps == ase_optimizer.nsteps
        steps.append(optimizer.nsteps)
        np.testing.assert_allclose(
            [im.positions for im in actual], [im.positions for im in reference],
            rtol=0, atol=1e-9,
        )
        np.testing.assert_allclose(
            chain.enthalpies, [im.get_potential_energy() for im in reference],
            rtol=0, atol=1e-10,
        )
    print(f"MB images={count} CI={climb}: steps={steps}, "
          f"barrier={np.ptp(chain.enthalpies):.10f} eV")


@pytest.mark.parametrize("pressure", [0., .03])
def test_deformed_oblique_cell_force_matches_emt_enthalpy_difference(pressure):
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    reference = atoms.cell.array + np.array([[0., .1, .15], [.05, 0., .08], [.07, .02, 0.]])
    deformation = np.array([[1.02, .013, -.009], [.004, .985, .011], [.007, -.003, 1.01]])
    atoms.set_cell(reference @ deformation.T, scale_atoms=True)
    atoms.calc = EMT()
    analytic = cell_force(atoms, reference, pressure=pressure)
    numeric = np.empty((3, 3))
    for row, col in np.ndindex(3, 3):
        values = []
        for sign in (1, -1):
            trial = atoms.copy()
            shifted = deformation.copy()
            shifted[row, col] += sign * 1e-6
            trial.set_cell(reference @ shifted.T, scale_atoms=True)
            trial.calc = EMT()
            values.append(trial.get_potential_energy() + pressure*trial.get_volume())
        numeric[row, col] = -(values[0]-values[1])/2e-6
    np.testing.assert_allclose(analytic, numeric, rtol=0, atol=3e-6)
    print(f"cell FD P={pressure}: max error={np.max(np.abs(analytic-numeric)):.3e} eV")
