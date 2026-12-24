"""A complete coupled atom/cell path against ASE and an analytic saddle.

Requires ASE >= 3.24 for FiniteDifferenceCalculator (verified with 3.28.0).
No material files or external calculators are needed. One atomic coordinate
and one cell length are active; this is not an all-strain-component benchmark.
"""

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.mep import NEB
from ase.optimize import FIRE

from phoneb.core import VCNEB

fd = pytest.importorskip(
    "ase.calculators.fd", reason="coupled-path reference requires ASE >= 3.24"
)


def potential(u, z):
    """Energy in eV, with u and z expressed in Angstrom units."""
    return (u * u - 1.0) ** 2 + 2.0 * (z - 0.6 * u) ** 2


class CellEnergy(Calculator):
    """Energy only: ASE independently differentiates positions and strain."""

    implemented_properties = ["energy"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        u = 10.0 * self.atoms.get_scaled_positions(wrap=False)[0, 0] - 5.0
        z = self.atoms.cell[0, 0] - 10.6
        self.results = {"energy": float(potential(u, z))}


class CartesianReference(Calculator):
    """Two dummy x coordinates represent u,z with a Euclidean metric.

    Separate dummy atoms give the same max-component stopping norm as the
    separate active atomic and cell rows in PhoNEB; no NEB code is copied.
    """

    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        u, z = self.atoms.positions[:, 0]
        residual = z - 0.6 * u
        forces = np.zeros((2, 3))
        forces[:, 0] = [-4.0 * u * (u * u - 1.0) + 2.4 * residual,
                       -4.0 * residual]
        self.results = {"energy": float(potential(u, z)), "forces": forces}


def coordinates(images):
    return np.array([
        [10.0 * a.get_scaled_positions(wrap=False)[0, 0] - 5.0,
         a.cell[0, 0] - 10.6]
        for a in images
    ])


def test_complete_coupled_path_matches_ase_and_analytic_saddle():
    # V has stationary endpoints (+/-1, +/-0.6), energy 0, and saddle
    # (0,0), energy 1. The asymmetric bowed seed is not already a MEP.
    t = np.linspace(0.0, 1.0, 7)
    u = 2.0 * t**1.05 - 1.0
    z = 0.6 * u + 0.15 * np.sin(np.pi * t) * (1.0 + 0.3 * t)
    actual, reference = [], []
    for ui, zi in zip(u, z):
        atoms = Atoms("H", scaled_positions=[[(ui + 5.0) / 10.0, 0.4, 0.3]],
                      cell=[10.6 + zi, 10.0, 10.0], pbc=True)
        atoms.calc = fd.FiniteDifferenceCalculator(
            CellEnergy(), eps_disp=1e-6, eps_strain=1e-6, force_consistent=False,
        )
        actual.append(atoms)
        point = Atoms("H2", positions=[[ui, 0., 0.], [zi, 0., 0.]])
        point.calc = CartesianReference()
        reference.append(point)

    endpoints = [(a.positions.copy(), a.cell.array.copy()) for a in actual[::6]]
    cell_mask = np.zeros((3, 3))
    cell_mask[0, 0] = 1.0
    # From the first endpoint, Q_cell=10*(Lx/10-1)=z+0.6. The
    # constant offset leaves exactly the same metric as the ASE (u,z) path.
    chain = VCNEB(actual, k=0.5, cell_scale=10.0,
                  atom_mask=[[1, 0, 0]], cell_mask=cell_mask)
    neb = NEB(reference, k=0.5, method="improvedtangent")
    for climb, threshold in [(False, 1e-3), (True, 1e-5)]:
        chain.climb = neb.climb = climb
        kwargs = dict(dt=0.05, dtmax=0.2, maxstep=0.05, logfile=None)
        actual_opt, reference_opt = FIRE(chain, **kwargs), FIRE(neb, **kwargs)
        assert actual_opt.run(fmax=threshold, steps=1500), "PhoNEB did not converge"
        assert reference_opt.run(fmax=threshold, steps=1500), "ASE did not converge"

        expected = np.array([a.positions[:, 0] for a in reference])
        observed = coordinates(actual)
        energies = np.array([a.get_potential_energy() for a in reference])
        observed_forces = chain.get_forces().reshape(5, 12)[:, [0, 3]]
        expected_forces = neb.get_forces().reshape(5, 2, 3)[:, :, 0]
        np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-6)
        np.testing.assert_allclose(chain.enthalpies, energies, rtol=0, atol=1e-7)
        np.testing.assert_allclose(observed_forces, expected_forces, rtol=0, atol=1e-6)
        assert actual_opt.nsteps == reference_opt.nsteps
        for a in actual:
            np.testing.assert_allclose(a.cell.array[cell_mask == 0],
                                       np.diag([10., 10., 10.])[cell_mask == 0],
                                       rtol=0, atol=1e-12)
            np.testing.assert_allclose(a.get_scaled_positions(wrap=False)[0, 1:],
                                       [.4, .3], rtol=0, atol=1e-12)
        for a, (positions, cell) in zip(actual[::6], endpoints):
            np.testing.assert_array_equal(a.positions, positions)
            np.testing.assert_array_equal(a.cell.array, cell)
        print(f"CI={climb}: steps={actual_opt.nsteps}; "
              f"max_q_error={np.max(np.abs(observed-expected)):.3e} A; "
              f"max_energy_error={np.max(np.abs(chain.enthalpies-energies)):.3e} eV; "
              f"max_force_error={np.max(np.abs(observed_forces-expected_forces)):.3e} eV/A; "
              f"residual={np.max(np.abs(observed_forces)):.3e} eV/A; "
              f"barrier={max(chain.enthalpies)-chain.enthalpies[0]:.10f} eV")

    peak = int(np.argmax(chain.enthalpies))
    np.testing.assert_allclose(coordinates(actual)[peak], [0., 0.], rtol=0, atol=1e-5)
    assert chain.enthalpies[peak] - chain.enthalpies[0] == pytest.approx(1.0, abs=1e-9)
    assert np.ptp([a.cell[0, 0] for a in actual]) == pytest.approx(1.2, abs=1e-10)
