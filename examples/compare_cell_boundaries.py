"""Change only the mechanical boundary of the same three-stage model.

All numbers are per simulation cell. Run with an installed PhoNEB 0.1.0.
"""
import numpy as np
from ase.calculators.calculator import Calculator, all_changes

from phoneb import release
from phoneb.demo import example_inputs


class ElasticPair(Calculator):
    """Two optical distortions and two lattice lengths coupled to a double well."""
    implemented_properties = ["energy", "forces", "stress"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        # Define internal coordinates in the 12 A reference cell.
        q = atoms.get_scaled_positions(wrap=False)
        x, y, z = (12*(q[0]-q[1]) + [5., 0., 0.]) / np.sqrt(2.)
        b = 1 - x*x
        dy, dz = y - .3*b, z + .2*b
        a, _, c = atoms.cell.lengths()
        da, dc = a - 12 - .1*b, c - 12 - .15*b
        energy = b*b + 2*dy*dy + 3*dz*dz + da*da + 2*dc*dc
        db = 2*b - 1.2*dy + 1.2*dz - .2*da - .6*dc
        grad = np.array([-2*x*db, 4*dy, 6*dz])
        f = -12 / np.sqrt(2.) * np.linalg.solve(atoms.cell.array, grad)
        # At fixed fractional positions only the two springs contribute stress.
        ra, _, rc = atoms.cell.array
        stress = (2*da/a * np.outer(ra, ra) + 4*dc/c * np.outer(rc, rc)) / atoms.get_volume()
        self.results = dict(energy=energy, forces=np.array([f, -f]), stress=stress)


def factory(index, atoms, directory):
    return ElasticPair()


def main():
    reference, gamma, images = example_inputs()
    print("Lattice           [3]       [3,4]       all    (eV)")
    for cell, axes in [("unfixed", None), ("fixed", "c"), ("fixed", "ab"), ("fixed", None)]:
        result = release(
            images, reference, gamma, stages=[[3], [3, 4], "all"],
            cell=cell, fixed_axes=axes, calculator_factory=factory,
            cell_scale=12., pre_fmax=.04, fmax=.003, steps=200,
        )
        name = cell if axes is None else f"fixed {axes}"
        print(f"{name:<12}", *(f"{r['forward_eV']:10.4f}" for r in result.stages))


if __name__ == "__main__":
    main()
