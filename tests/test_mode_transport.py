"""Transport a reference mode under uniaxial stretch. All energies in eV."""
import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.fd import FiniteDifferenceCalculator
from ase.mep import NEB
from ase.constraints import FixAtoms
from ase.optimize import FIRE
from scipy.optimize import minimize_scalar

from phoneb.core import VCNEB


def energy(x, u, z, stretch):
    b = 1 - x*x
    return b*b + np.sum((u-b)**2) + (z-stretch*b)**2


class Crystal(Calculator):
    implemented_properties = ["energy"]

    def __init__(self, stretch):
        super().__init__()
        self.stretch = stretch

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        v = 10*self.atoms.get_scaled_positions(wrap=False)[0]-5
        self.results = dict(energy=energy(v[2], v[:2], self.atoms.cell[0, 0]-10, self.stretch))


class Reduced(Calculator):
    """ASE path in x, sqrt(2)*a, z. Map a diagonal into the instantaneous cell."""
    implemented_properties = ["energy"]

    def __init__(self, stretch, transport):
        super().__init__()
        self.stretch = stretch
        self.transport = transport

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        x, amplitude, z = self.atoms.positions[:, 0]
        deformation = np.diag([1+z/10, 1])
        dr = np.ones(2)*amplitude/np.sqrt(2)
        if self.transport:
            dr = deformation @ dr
        u = np.linalg.solve(deformation, dr)
        self.results = dict(energy=energy(x, u, z, self.stretch))


def run(stretch, model):
    images = []
    for x in np.linspace(-1, 1, 7):
        if model == "phoneb":
            a = Atoms("H", positions=[[5., 5., 5+x]], cell=[10]*3, pbc=True)
            calc = Crystal(stretch)
        else:
            a = Atoms("H3", cell=[10]*3, positions=[[x, 0, 0], [0, 0, 0], [0, 0, 0]])
            if not stretch:
                a.set_constraint(FixAtoms(indices=[2]))
            calc = Reduced(stretch, model == "transport")
        a.calc = FiniteDifferenceCalculator(calc, eps_disp=1e-5, eps_strain=1e-6,
                                            force_consistent=False)
        images.append(a)
    if model == "phoneb":
        basis = np.zeros((12, 3))
        basis[2, 0] = basis[3, 2] = 1
        basis[:2, 1] = 1/np.sqrt(2)
        band = VCNEB(images, k=.5, cell_scale=10., mode_basis=basis if stretch else basis[:, :2],
                     cell_mask=None if stretch else np.zeros((3, 3)),
                     constraint_mode="subspace")
    else:
        band = NEB(images, k=.5, method="improvedtangent")
    for climb, tol in [(False, 1e-3), (True, 1e-5)]:
        band.climb = climb
        opt = FIRE(band, dt=.05, dtmax=.2, maxstep=.05, logfile=None)
        assert opt.run(fmax=tol, steps=600)
    energies = np.array([a.get_potential_energy() for a in images])
    assert energies.argmax() == 3
    if model == "phoneb":
        path = np.array([10*a.get_scaled_positions(wrap=False)[0]-5 for a in images])
        np.testing.assert_allclose(path[:, 0], path[:, 1], atol=1e-10, rtol=0)
        np.testing.assert_allclose(path[3], [1, 1, 0], atol=1e-5)
        np.testing.assert_allclose(images[3].cell[0, 0], 10+stretch, atol=1e-5)
    return energies-energies[0]


@pytest.mark.parametrize("stretch", [0., 2.])
def test_diagonal_mode(stretch):
    # All continuous paths cross x=0. For fixed Cartesian direction the
    # distance squared from (1,1) to span(1,1+z/10) is z^2/(100+(10+z)^2).
    # The z penalty excludes minima outside [stretch-1,stretch+1].
    oracle = minimize_scalar(lambda z: 1+(z-stretch)**2+z*z/(100+(10+z)**2),
                             bounds=(stretch-1, stretch+1), method="bounded")
    assert oracle.success
    actual, corrected, fixed = [run(stretch, m) for m in ("phoneb","transport","fixed")]
    print(stretch, actual.max(), corrected.max(), fixed.max(), oracle.fun,
          "profile mismatch", abs(actual-corrected).max())
    np.testing.assert_allclose(actual, corrected, rtol=0, atol=1e-5)
    assert abs(actual.max()-1) < 1e-5
    assert abs(fixed.max()-oracle.fun) < 1e-5
    if not stretch:
        np.testing.assert_allclose(fixed, corrected, atol=1e-5, rtol=0)
