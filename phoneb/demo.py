"""Offline example with analytically known barriers and finite-difference forces."""
import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from .phonons import GammaModes
from .workflow import release


def main():
    reference, modes, band = example_inputs()
    result = release(
        band, reference, modes,
        stages=[[3], [3, 4], "all"],  # cumulative, zero-based, then full release
        cell="fixed",
        calculator_factory=lambda index, atoms, directory: Pair(),
        pre_fmax=0.04, pre_steps=100, fmax=0.003, steps=200,
    )
    records = result.stages
    print("Allowed modes     Barrier (eV)   Drop (eV)")
    for row in records:
        modes_label = "all" if row["selected"] is None else str(row["selected"])
        drop = row["drop_eV"]
        change = "   --" if drop is None else f"{drop:+.3f}"
        print(f"{modes_label:16}  {row['forward_eV']:9.3f}   {change:>9}")
    np.testing.assert_allclose([r["forward_eV"] for r in records], [1.30, 1.12, 1.00],
                               atol=0.002, rtol=0)
    np.testing.assert_allclose([r["drop_eV"] for r in records[1:]], [0.18, 0.12],
                               atol=0.002, rtol=0)


def example_inputs():
    ref = Atoms("H2", positions=[[3, 5, 5], [8, 5, 5]], masses=[1, 1],
                cell=[12] * 3, pbc=True)
    # First three columns translate the pair. Last three move it in opposition.
    vectors = np.kron([[1, 1], [1, -1]], np.eye(3)) / np.sqrt(2)
    modes = GammaModes([1., 1.], np.zeros(6), [0, 0, 0, -150, 200, 400],
                       vectors, False)
    band = []
    for x in np.linspace(-1, 1, 9):
        image = ref.copy()
        image.positions[:, 0] += np.array([x, -x]) / np.sqrt(2)
        band.append(image)
    return ref, modes, band


def energy(positions):
    x, y, z = (positions[0] - positions[1] + [5., 0., 0.]) / np.sqrt(2)
    b = 1 - x * x
    return b*b + 2*(y - 0.3*b)**2 + 3*(z + 0.2*b)**2


class Pair(Calculator):
    """Analytic energy and central-difference forces for two equal masses."""
    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        p = atoms.positions
        h = 1e-5
        offsets = (np.eye(6) * h).reshape(6, 2, 3)
        forces = [(energy(p - d) - energy(p + d)) / (2*h) for d in offsets]
        self.results = dict(energy=energy(p), forces=np.reshape(forces, (2, 3)))


if __name__ == "__main__":
    main()
