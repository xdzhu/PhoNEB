# Lattice vectors and internal modes

## Select a mechanical boundary

For a band of ASE images, choose one of the following calls.

```python
from phoneb import PhoNEB

bulk = PhoNEB(images, cell="unfixed")
fixed = PhoNEB(images, cell="fixed")
slab = PhoNEB(images, cell="fixed", fixed_axes="c")
film = PhoNEB(images, cell="fixed", fixed_axes="ab")
```

These are alternatives. Prepare each pair of endpoints under the chosen
boundary and interpolate a separate band. `cell="variable"` is an alias for
`"unfixed"`. `climb` selects climbing-image NEB independently of the cell.

| Boundary | Cell coordinates | Input geometry |
|---|---:|---|
| Unfixed | 9 deformation-gradient components | Right-handed 3D cells |
| Fixed | 0 | Identical lattice matrices |
| Fixed c | 3 | Common c normal to ab, symmetric in-plane deformation from image zero |
| Fixed ab | 1 | Common a and b, constant in-plane component of c |
| Fixed ab, `allow_tilt=True` | 3 | Common a and b, arbitrary changes of c |

`interpolate` chooses the nearest periodic image by default. This controls
the endpoint displacement independently of the mechanical boundary.
Pass `mic=False` for a deliberate longer hop with unwrapped endpoints.
For example, fractional coordinates 0.95 and 0.05 in a cubic cell give
a displacement of +0.10 by default or −0.90 with `mic=False`.

The coordinate count refers to the deformation gradient. Nine entries include
rigid rotations. A slab uses a local orthonormal frame with its third axis
parallel to **c**. Two stretches and a symmetric shear change the in-plane
metric. This works for oblique **ab** cells and rotated slabs. The initial
and final cells must share an orientation consistent with symmetric in-plane
deformation. If they differ by a rigid rotation, register the endpoints and
the corresponding atoms and mode vectors in one frame first.

With **ab** fixed, **c** can change along the plane normal. An initially
tilted vector retains its in-plane component unless tilt is enabled.
For registered endpoints with fixed axes, use
`interpolate(initial, final, 9, align_cells=False, cell_interpolation="linear")`.
A rotation can change the fixed vectors, especially when **c** tilts.
JSON uses linear interpolation without rotation for fixed axes.
PhoNEB checks every supplied image, including restart images, before
optimization. The ASE `pbc` flags control periodicity separately.

All moving cells need ASE stress. For slabs and fully fixed cells, leave
`pressure_gpa=0`. The three-dimensional pressure term depends on the slab
vacuum. A fixed supercell height still permits changes in layer thickness.
Positive pressure denotes compression. Keep the cell scale, calculator
settings, endpoints and atom order the same across a series.

## Restrict one band or release modes in stages

The following calls assume an ordered ASE reference structure, its
mass-weighted Gamma modes and images with matching atoms and masses.
Use zero-based indices. Keep degenerate modes together.

```python
import phoneb as ph
from phoneb.phonons import diagonalize, load_gamma_force_constants

gamma = diagonalize(*load_gamma_force_constants("gamma_fc.npz"))
band = ph.PhoNEB(
    images, cell="fixed", fixed_axes="c",
    reference=reference, modes=gamma, selected=[3, 4],
)
```

`selected` sets the allowed atomic subspace throughout optimization.
`interpolate(..., mode=trial)` only bends the starting band. For a full
sequence, supply a fresh calculator for each image in each stage.

```python
result = ph.release(
    images, reference, gamma,
    stages=[[3], [3, 4], "all"],
    cell="fixed", fixed_axes="c",
    calculator=make_calc, workdir="slab-series",
)
for row in result.stages:
    print(row["selected"], row["cell_rank"], row["forward_eV"], row["drop_eV"])
```

Indices 3 and 4 are illustrative. The first group must span the internal
endpoint difference. `complete_endpoint=True` adds the missing residual
direction when necessary. Inspect `endpoint_completed` and `internal_rank`.
This operation preserves both endpoints and the cell subspace. Each
successive group strictly contains the previous selection. An empty selection
and `"all"` have different meanings. An empty list selects no optical modes.
`"all"` releases all internal displacements and can only come last.

The solver keeps rigid translations separate from the reported internal
rank. Each stage uses ordinary FIRE followed by climbing-image FIRE. Both
must converge. A failed stage stops the sequence. `result.bands` contains the
evaluated chains and `result.images` the final chain. Energies are eV per
simulation cell. At pressure they include PV. The peak is the highest sampled
image. `drop_eV` equals the previous forward barrier minus the current one
and depends on the chosen order. `analysis.amplitude_weights` describes
squared mode amplitudes along a path.

Both `relax` and `release` accept `make_calc(index, atoms, directory)`.
With `workdir` set, the directory is a Path ending in `image_0000`, etc.
Each release stage gets a distinct parent, e.g. `stage_0`. Always specify
`workdir` for file-based calculators. In-memory examples accept `None`
as the directory. Each image needs a separate calculator.

For two concurrent image evaluations, pass
`image_executor=ph.ThreadedCalculatorExecutor(2)` to `relax` or `release`.
For a fully fixed cell without stress, use
`ph.ThreadedCalculatorExecutor(2, require_stress=False)`. Keep stress enabled
when any lattice vector may move. Each external job still needs its own
directory and allocated resources.

## Inspect and project a continuous path

Use the registered reference and the same mass order as the phonon calculation.
Print the available optical groups before choosing stages. The frequency
tolerance defaults to 0.1 cm⁻¹, as in `release`.

```python
groups = gamma.optical_groups()
for group in groups:
    print(group, gamma.frequencies_cm1[list(group)])

q = gamma.project_path(result.images, reference=reference)
weights = ph.mode_contribution_fractions(q)
for group in groups:
    print(group, weights[:, group].sum(axis=1))
```

`q` has one row per image and one column per mode, including the acoustic
triplet. The signed amplitudes use √amu·Å. Affine cell deformation drops
out in the reference frame. Pass `remove_translation=False` to retain
rigid translation. Squared amplitude fractions describe geometry only.
A group's sum is invariant under rotations within its degenerate basis.

Keep the path continuous across periodic boundaries. Only the first image
chooses representatives relative to the reference. A later atom can move
past half a cell in small steps. Folding each image back to the reference
would erase this winding. The projection rejects discontinuous input
and ambiguous half-cell steps.

## Read a saved chain

For analysis with stored energies and forces, read the last complete
snapshot. Include both endpoints in `n_images`. Pass `step=0` for the
first complete chain.

```python
from phoneb.path import read_chain_with_results

images = read_chain_with_results("phoneb.traj", n_images=9)
work = ph.phonon_path_work(images, reference, gamma)
```

The reader preserves the results saved by ASE. It cannot supply missing
properties or update results after a structure changes. Path work needs
forces and energies on every image, plus stress for a varying cell. Pass
the run pressure to `phonon_path_work` as `pressure_GPa` when applicable.
To restart with fresh calculators, use `ph.read_chain_trajectory` for
geometry alone. Both readers ignore an incomplete trailing snapshot.

## JSON example

This example assumes a bulk transition with registered atoms and a Phonopy
Gamma archive. Replace the placeholder Cu/EMT setup, paths and mode groups
with the ones for your system. The archive contains `frequencies_thz` and
`eigenvectors_mass_weighted`, with real eigenvectors as columns. Create it
with `phoneb.phonons.save_phonopy_gamma_eigenpairs`. The separate
`gamma_fc.npz` above contains force constants and masses.

```json
{
  "schema_version": 1,
  "backend": "ase",
  "initial": "start.traj",
  "final": "end.traj",
  "workdir": "runs/series",
  "n_images": 9,
  "cell": "unfixed",
  "mapping": "identity",
  "align_translation": false,
  "align_cells": false,
  "cell_interpolation": "linear",
  "mic": false,
  "fmax_ev_per_angstrom": 0.03,
  "release": {
    "reference": "reference.traj",
    "phonopy_npz": "gamma.npz",
    "stages": [[3], [3, 4], "all"],
    "pre_fmax": 0.1,
    "pre_steps": 50
  },
  "calculator": {"kind": "ase_class", "symbol": "ase.calculators.emt:EMT"}
}
```

For a slab set `"cell": "fixed", "fixed_axes": "c"`, or use `"ab"` to
hold the substrate. `phoneb prepare` checks the stages before attaching
calculators. `phoneb run --execute --strict` writes `phoneb_summary.json`,
plus `stage_N/summary.json` and `stage_N/final.traj`. Use a fresh directory
for a new series. The advanced snapshot driver accepts a complete band
as a seed for a single run. It does not resume a partially finished series.

## Check the effect of cell relaxation

Run `python examples/compare_cell_boundaries.py`. At the middle of the
analytic double well, the two lattice springs favor changes of 0.10 Å in
a and 0.15 Å in c. Fixing a costs 0.010 eV and fixing c costs 0.045 eV.
The other spring and the selected internal modes can still relax.

| Lattice | Mode 3 | Modes 3 and 4 | All internal modes |
|---|---:|---:|---:|
| Unfixed | 1.300 | 1.120 | 1.000 |
| Fixed c | 1.345 | 1.165 | 1.045 |
| Fixed ab | 1.310 | 1.130 | 1.010 |
| Fixed | 1.355 | 1.175 | 1.055 |

These are analytic model barriers in eV per cell. The additive shifts
follow from the independent springs in this example. In a material,
the path and the peak can both change with strain.
