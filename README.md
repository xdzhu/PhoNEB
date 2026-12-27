# PhoNEB

**Phonon-guided nudged elastic bands for crystal transitions**

How many phonon modes does it take to reproduce a transition barrier?
PhoNEB relaxes the same path in successively larger sets of modes. You choose
which lattice vectors may change throughout the calculation. Each stage starts
from the previous relaxed path and uses the same endpoints.

## Try the two-atom model

From a source checkout with Python 3.10 or later, run

```bash
python -m pip install .
phoneb demo
```

The model has three internal coordinates. The first mode crosses a double
well. Motion in the other two directions lowers the energy at the peak.

| Allowed internal modes | Barrier (eV per cell) | Decrease (eV) |
|---|---:|---:|
| 3 | 1.300 | — |
| 3, 4 | 1.120 | 0.180 |
| All | 1.000 | 0.120 |

The changes refer to this release order. To reproduce the table in Python,

```python
import phoneb as ph
from phoneb.demo import Pair, example_inputs

reference, gamma, images = example_inputs()
print(gamma.optical_groups())  # ((3,), (4,), (5,)) for this model
result = ph.release(
    images, reference, gamma,
    stages=[[3], [3, 4], "all"],
    cell="fixed",
    calculator_factory=lambda index, atoms, directory: Pair(),
    pre_fmax=0.04, fmax=0.003, steps=200,
)
print(result.summary())
q = gamma.project_path(result.images, reference=reference)
```

The summary reads stored results. Use `result.stages` for the numerical
records. Each row of `q` contains signed mode amplitudes for one image of
the continuous path. See [group weights and periodic paths](docs/CELL_AND_MODES.md#inspect-and-project-a-continuous-path).
To load a PhoNEB Phonopy export, use
`ph.GammaModes.from_phonopy_npz("gamma.npz", reference=reference)`.
The archive must contain `frequencies_thz` and `eigenvectors_mass_weighted`.
Check that the reference has the same atom order and masses as the phonon
calculation. The archive alone cannot establish atom identity.

## Choose the lattice boundary

The same keywords work with `PhoNEB`, `relax` and `release`.

| Options | Lattice motion |
|---|---|
| `cell="unfixed"` | All lattice components may change. `"variable"` is an alias. |
| `cell="fixed"` | All images share one cell. |
| `cell="fixed", fixed_axes="c"` | Fix **c**. Allow two stretches and symmetric shear in the **ab** plane. |
| `cell="fixed", fixed_axes="ab"` | Fix **a** and **b**. Allow **c** to move along the plane normal. Add `allow_tilt=True` to release the two tilt components. |

`"all"` opens the remaining internal modes and preserves the chosen lattice
boundary. A fixed **c** vector leaves the atoms free to move out of plane.
The [elastic two-atom example](examples/compare_cell_boundaries.py) repeats
the same three stages under all four boundaries.

## Use an ASE optimizer

For two registered ASE structures `initial` and `final`, with a calculator
factory `make_calc(index, atoms, directory)`, a bulk calculation looks like this.

```python
from ase.optimize import FIRE
from phoneb import PhoNEB, interpolate
from phoneb.calculators import attach

images = interpolate(initial, final, 9)
attach(images, workdir="bulk", factory=make_calc)
band = PhoNEB(images, cell="unfixed", pressure_gpa=0.0)
FIRE(band).run(fmax=0.03)
```

For a single call, use `result = ph.relax(images, cell="unfixed")` on images
with calculators attached. To set a step limit, pass `maxstep=0.05` directly
to `ph.relax` or use `optimizer_kwargs={"maxstep": 0.05}`. Supply it once.
Inspect `result.converged` and `result.barrier_eV`.
Providing a factory replaces attached calculators. In-memory factories
receive `None` for the directory. Supply a fresh `workdir` for file-based
calculators. A moving cell requires ASE stress as well as energy and forces.

A trial mode bends the starting path. Interpolation checks the straight
path before applying the perturbation. Check the resulting images against
your own distance threshold in angstroms before attaching calculators.

```python
import phoneb as ph

images = ph.interpolate(initial, final, 9, mode=mode, amplitude=0.1)
ph.validate_path_geometry(images, minimum_distance=min_distance)
```

Use `selected=[3, 4]` with `reference` and `modes` in `PhoNEB` or `relax`
to restrict motion during optimization.

## Run from a configuration file

`phoneb init` creates a JSON template. Edit the endpoint paths and calculator
settings, inspect the band with `phoneb prepare`, then run
`phoneb run --execute --strict`. The [Cu example](examples/quickstart/ase_cu_fixed/README.md)
uses the EMT calculator included in ASE.

## Resources

- [Cell constraints and phonon modes](docs/CELL_AND_MODES.md) · [Upgrade guide](docs/UPGRADING.md)

- [User manual](https://github.com/xdzhu/PhoNEB/blob/main/docs/USER_MANUAL.md) and [mechanical boundary conditions](https://github.com/xdzhu/PhoNEB/blob/main/docs/EPITAXIAL_BOUNDARY.md)
- [Theory and force conventions](https://github.com/xdzhu/PhoNEB/blob/main/docs/theory.md)
- [Examples](https://github.com/xdzhu/PhoNEB/tree/main/examples)
- [License](https://github.com/xdzhu/PhoNEB/blob/main/LICENSE) · GPL-3.0-or-later

External electronic structure calculations require an ASE calculator, its executable
and the corresponding potential files.
