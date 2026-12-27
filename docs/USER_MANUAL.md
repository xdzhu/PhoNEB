# PhoNEB detailed user manual

This manual is the advanced companion to the short workflow in
[`README.md`](../README.md). It describes the Python and command-line interfaces.

Start with [lattice vectors and internal modes](CELL_AND_MODES.md) for
`PhoNEB`, `interpolate`, `relax` and `release`. Run `phoneb demo` for an
offline example with three analytic barriers. For a calculation with
explicit SCF inputs, start with the
[VASP and ABACUS Python scripts](../examples/al_vacancy/README.md).
Both preview the same Al vacancy hop before you enable execution.

## 1. Install and inspect

```bash
python -m pip install "phoneb[plot,mode]"
phoneb --version
phoneb backends --json > backend-capabilities.json
phoneb optimizers --json > optimizer-capabilities.json
phoneb doctor
```

PhoNEB declares ASE and NumPy as its direct base dependencies. ASE may itself
install SciPy, Matplotlib, and other transitive dependencies; `plot` and
`mode` explicitly require the minimum Matplotlib and SciPy versions used by
the corresponding PhoNEB workflows. Add
the `dev` extra only when running the test suite. From the repository root, run `python examples/run_toy_phoneb.py`
to check the analytic 0.25 eV barrier. To test a source checkout, install
`python -m pip install -e ".[dev,mode,plot]" "ase==3.28.0"` and run
`python -m pytest -q -s tests`. See [upgrade notes](UPGRADING.md)
for changes in file and module names.
The [three-image ASE/EMT CLI smoke](../examples/quickstart/ase_cu_fixed/README.md)
then exercises the complete public JSON workflow without a DFT executable;
its one-step result is an interface check, not a converged material path.

`doctor` checks Python adapter imports and executables on `PATH`. On a cluster,
load a module inside the Slurm script, then run `phoneb doctor` with the same
Python environment. Do not install a second copy of LAMMPS, QE, CP2K, or
ABINIT when the cluster module provides it.
The static `validated` backend label refers to completed material calculations,
not to a ready local installation. The clean ASE 3.29.0 wheel checked on
Windows did not provide `ase.calculators.abacus`. For ABACUS, a compatible
ASE/ABACUS adapter in the same Python environment or an explicitly supplied
custom calculator factory is therefore required in addition to the executable;
confirm the adapter with `phoneb doctor --backend abacus` and a single-image
energy/force/stress preflight before allocating a multi-image job.

## 2. Configuration and path semantics

In Python, use `ph.interpolate(initial, final, n_images)` and
`ph.relax(images, cell="fixed", calculator=make_calc, workdir="run")`.
`make_calc(index, atoms, directory)` returns a fresh ASE calculator.
Use `ph.release` for a series of mode selections. Python and JSON both use
`mic=True` for interpolation. Other settings can differ. See the
[parameter comparison](UPGRADING.md#python-and-json) when moving a run
between the two interfaces.

Generate a starter configuration and validate it before attaching a
calculator:

```bash
phoneb init phoneb.json
# edit initial, final, backend, workdir, and explicit calculator parameters
phoneb validate-config phoneb.json
phoneb prepare phoneb.json
# from within a reviewed Slurm allocation, after loading the calculator module:
phoneb run phoneb.json --execute
```

`prepare` resolves paths relative to the
JSON file, checks endpoint composition/order, creates the calculator-free
initial trajectory, and writes `phoneb_preflight.json`. It uses the tested
`log_strain`/automatic-mapping/MIC/translation-alignment defaults and can
reject a configured minimum-distance or deformation threshold before any
external executable is launched.

To preserve atom order in JSON, set both `"mapping": "identity"` and
`"align_translation": false`. With translation alignment enabled, the
matcher can reassign atoms of the same element. If this changes an
identity mapping, `prepare` and `run` warn on stderr before any calculation.
Inspect `images[0].info["vcneb_path_metadata"]["mapping"]` in the initial
trajectory for the final atom index assigned to each initial atom.
For Python interpolation, pass `mapping=list(range(len(initial)))` to
keep the order even when optimizing a common translation.

`validate-config` checks the schema and field types only; it does not open the
endpoint files. Unknown top-level or calculator keys are rejected, and JSON
booleans/numbers must not be quoted strings (`false`, not `"false"`; `45.7`,
not `"45.7"`). `prepare` performs the geometry check after this schema gate.

`phoneb run` uses the *same* configuration; `--execute` is required because it
can launch first-principles programs. It never submits a Slurm job by itself.
The initial path and preflight are checked again, and a prior execution in the
same workdir is refused rather than overwritten. The public command prints
a concise outcome and the path to
`phoneb_summary.json`; `--full-summary` restores the full JSON on stdout.
The summary file is written in either mode. For a standard ASE
calculator, set the following fields in `phoneb.json` (shown with a
calculator-free toy class; substitute a reviewed material calculator and
settings for production):

```json
{
  "schema_version": 1,
  "backend": "ase",
  "initial": "initial/POSCAR",
  "final": "final/POSCAR",
  "workdir": "runs/example",
  "n_images": 7,
  "cell": "fixed",
  "optimizer": "FIRE",
  "image_workers": 0,
  "calculator": {
    "kind": "ase_class",
    "symbol": "ase.calculators.emt:EMT",
    "parameters": {}
  }
}
```

For a named DFT backend (`abacus`, `vasp`, `qe`, `cp2k`, `abinit`, or `lammps`),
declare `calculator.command` explicitly and keep all scientific settings in
`calculator.parameters`; `kind: "factory"` and `calculator.factory_kwargs`
select a specialized image factory when profiles, potential paths, or launcher
protocols require it. The `backend` label and `optimizer` remain independent.
`cell="unfixed"` requests stress and allows cell evolution;
`cell="fixed"` without `fixed_axes` requires identical cells and zero pressure and requests
energy/forces only. Set `image_workers` to the number of concurrent *interior*
calculations; this must fit the scheduler allocation, including each worker's
MPI ranks. The initial two endpoints are evaluated once, not at every update.
The run manifest records the JSON hash, declared backend, calculator symbol,
parameters, and input geometry. Neither `validate-config` nor `prepare`
certifies that a DFT profile is physically suitable; the operator must review
pseudopotentials, cutoff, k mesh, stress units and the executable beforehand.

The packaged advanced driver `python -m phoneb.material_runner` accepts either an
ASE class (`--calculator module:Class`) or a PhoNEB factory
(`--factory module:function`). The latter is preferred for QE, CP2K, ABINIT,
and LAMMPS because pseudopotential/profile and file-protocol details remain
explicit in the factory arguments. Use `--resume-snapshot` for
a saved band and `--subspace-artifact` for a prepared mode basis.
The runner records the calculator settings in `phoneb_run_preflight.json`.

`n_images` includes both fixed endpoints. A seven-image path therefore has
five worker images. The default ordinary-NEB criterion is `0.10 eV/Å`; set a
different value explicitly when a study requires it. Endpoints are not
recalculated at every iteration and may be supplied from an audited static
cache. Use `interpolate(..., mic=True, cell_interpolation="log_strain")`
for the tested variable-cell initialization and keep the mapping report in the
run manifest.

`PhoNEB` and `relax` default to ordinary NEB. `climb=True` enables a
climbing image. `relax` and JSON accept `climb_after` to delay activation.
An explicit `climb=False` conflicts with a delay. In the advanced driver,
use `--climb` or `--climb-after N`. A requested climb that never activates
produces the status `ci_not_activated`. Add `--strict` to `phoneb run`
to return exit code 3 for an unconverged result. A release series runs
ordinary NEB followed by CI at every stage.

## 3. Calculator inputs and outputs

Every image calculator must provide `get_potential_energy()` and `get_forces()`.
Variable-cell paths additionally require `get_stress()`, which supplies the
cell part of the generalized VCNEB force. In fixed-cell mode, the cell is
identical in every image and PhoNEB does not request or report stress. Use:

```python
from phoneb.calculators import validate
validate(images, require_unique_directories=True)
# For a fixed-cell path, pass require_stress=False, require_variable_cell=False.
```

For an ASE calculator not yet listed in the registry, use the generic adapter:

```python
from phoneb import calculators

factory = calculators.factory(
    MyAseCalculator,
    parameters={"cutoff": 400, "profile": reviewed_profile},
    command="srun --exclusive --ntasks=32 reviewed-code",
)
calculators.attach(images, workdir="runs/my_backend", factory=factory)
```

The calculator remains responsible for its own units, pseudopotentials,
profiles, and (when applicable) stress convention. PhoNEB consumes ASE's
energy/forces/stress interface as required by the selected mechanical mode and
validates that every image has a private directory.

The advanced driver accepts `--cell unfixed` or `--cell fixed`. Add
`--fixed-axes c` for a slab, or `--fixed-axes ab` for a fixed substrate.
With `ab` fixed, `--allow-tilt` permits the third vector to tilt. Partial
cells require stress and use linear interpolation in a common frame.

An image directory must be private to one worker. The controller can then
retry or resume one image without mixing calculator files from another image.

### Backend/optimizer separation

The production architecture has two independent selections:

1. The backend factory creates an isolated calculator for one image and must
   return energy and atomic forces; variable-cell runs also require cell stress.
2. The PhoNEB controller applies the NEB tangent/spring projection and runs a
   calculator-independent optimizer (`FIRE`, `BlockFIRE`, `SplitFIRE`,
   `ImageScaledFIRE`, `StagedFIRE`, `BFGS`, `LBFGS`, or `BFGSLineSearch`).

Thus a convergence experiment changes only `optimizer` and its strategy
parameters; switching VASP, ABACUS, QE, CP2K, ABINIT, or LAMMPS changes only
the calculator profile/launcher. Backend-specific SCF retries are not path
optimizer retries, and neither is allowed to silently change the other.

### VASP, ABACUS, and QE

Use the existing factories in `phoneb.vasp`, `phoneb.abacus`, and `phoneb.qe`.
For the uniform ASE entry point, `phoneb.calculators.vasp` exposes
the same VASP input settings as the image factory, while
`phoneb.calculators.factory` can wrap any other ASE
calculator that returns energy, forces, and (for variable-cell use) stress. VASP uses the specified inputs for every image. ABACUS keeps
the calculator-specific files in the image directory; QE images must use
`calculation='scf'`, `tstress=True`, and `tprnfor=True`. QE UPFs must be
explicitly PBE-marked and pinned by the approved manifest. Set `PHONEB_PSEUDO_DIR` to the directory containing the UPF or PSP8 files for the examples below.

### LAMMPS

LAMMPS does not guess a potential. Supply `pair_style`, `pair_coeff`, units,
species order, and masses explicitly:

```python
from phoneb import calculators

factory = calculators.lammps(
    parameters={
        "units": "metal",
        "specorder": ["Ar"],
        "masses": ["1 39.948"],
        "pair_style": "lj/cut 10.0",
        "pair_coeff": ["* * 0.0103 3.4 10.0"],
    },
    command="srun --exclusive -n 1 lmp_mpi",
)
calculators.attach(images, workdir="runs/lammps", factory=factory)
```

The factory sets an image-local `tmp_dir`. Do not use a shared LAMMPS
temporary directory in concurrent workers.

### CP2K

Use `calculators.cp2k` with an explicit shell command and basis/potential:

```python
from phoneb import calculators

factory = calculators.cp2k(
    parameters={
        "basis_set": "DZVP-MOLOPT-SR-GTH",
        "pseudo_potential": "GTH-PBE",
        "cutoff_ry": 800,
        "xc": "PBE",
        "max_scf": 200,
        "inp": "&FORCE_EVAL\\n  &DFT\\n    &SCF\\n      &OT\\n      &END OT\\n    &END SCF\\n  &END DFT\\n&END FORCE_EVAL",
    },
    command="mpirun -np 16 cp2k_shell.psmp",
)
```

CP2K rejects `PROJECT` paths longer than 80 characters. PhoNEB therefore uses
a deterministic short per-image alias when a shared directory path is long and copies
`.inp`, `.out`, and `.pos` back to the image directory. A CP2K smoke pass is
still not a basis/cutoff convergence result; complete that gate for a material
before comparing barriers.

`cutoff_ry` is converted explicitly at the backend boundary; a bare ASE
`cutoff` is in eV and must not be documented as Ry. The CP2K calculator is
lazy and ephemeral: attaching a 29-image path starts no shell, and each active
worker starts one MPI shell only for its own evaluation, then closes it. Thus
`IMAGE_WORKERS`, not total image count, bounds live MPI worlds. Start with one worker and check CPU affinity before running multiple MPI
instances. Each instance needs its own set of cores.

### ABINIT

ABINIT uses the ASE `AbinitProfile` and requires an explicit pseudopotential
directory. The factory does not download or infer pseudopotentials:

```python
from phoneb import calculators

factory = calculators.abinit(
    parameters={"ecut": 1400, "toldfe": 1.0e-7, "pps": "psp8", "kpts": (4, 4, 3)},
    command="mpiexec.hydra -bootstrap slurm -n 8 abinit",
    pp_paths="${PHONEB_PSEUDO_DIR}",
    pseudopotential_manifest="examples/material_profiles/abinit_gan_pseudodojo_sr_manifest.json",
)
```

The example manifest identifies the Ga and N pseudopotentials. Supply the corresponding PSP8 files separately.

## 4. Modes and phonons

Use `interpolate(..., mode=trial)` to perturb the initial band.
Use `selected=[3, 4]` with `reference` and `modes` to restrict the band.
`release` reoptimizes the band for each cumulative selection, e.g.
`[[3], [3, 4], "all"]`. The last stage retains the same lattice constraints.
The [worked example](CELL_AND_MODES.md) gives both Python and JSON inputs.

### Projection of an existing band

At a stationary endpoint, generate or load Gamma force constants and use
`examples/analyze_path_gamma_modes.py`. It reports:

- mass-weighted normal coordinates for every path image;
- degenerate mode subspaces rather than arbitrary vectors inside a degeneracy;
- segment tangent overlaps;
- VCNEB reaction coordinate and segment lengths;
- per-image squared-amplitude contribution fractions and dominant modes.

By default the script removes each image's mass-weighted rigid translation
before projection. It identifies the three acoustic eigenvectors by their
subspace overlap with ideal mass-weighted translations (minimum principal
overlap 0.99), **not** by demanding exactly zero finite-displacement
frequencies. An unresolved translation
subspace is an error when optical modes are requested; check the force
constants, acoustic sum rule, and endpoint mapping rather than silently
classifying a soft optical mode as acoustic. `--include-translations` retains
all mode labels in the ranking, whereas `--keep-translations` also retains
rigid path displacement; these options serve different purposes.

The cell degrees of freedom are reported separately. A Gamma mode projection
does not prove that a non-stationary path image is a saddle or that the mode is
the unique reaction coordinate. Preserve the endpoint mapping and any
fractional gauge translation in the command line and manifest.

### Project an ASE trajectory

Supply your endpoint structure, saved band and Gamma force constants.
For a seven-image band with the same atom order and origin as the reference
and force constants in eV/Å², use

```bash
python examples/analyze_path_gamma_modes.py --reference endpoint.cif --trajectory band.traj --force-constants force_constants.npz --n-images 7 --output mode_projection.json
```

Use `--reference-permutation` and `--reference-translation` when the atom
ordering or origin differs. The amplitudes are mass-weighted atomic
projections in the reference cell. The cell strain is recorded separately.

### What a two-coordinate surface means

- A **frozen cut** evaluates actual static calculator points after varying
  only the declared coordinates. All omitted atomic modes and the cell follow
  a stated fixed rule. Interpolation may be drawn only within the sampled
  domain and must have an independent error check. Projecting a variable-cell
  path onto this plane does not put the path *on* the frozen surface.
- A **conditional surface** relaxes the explicitly declared remaining degrees
  of freedom at each fixed coordinate. Audit orthogonal force and stress,
  competing starts/branches, curvature where stability is claimed, and
  preselected holdout energies **and structures**. A converged local branch
  is not automatically the global lower envelope.
- A **path-adapted cut** uses path position `s` and a declared transverse
  coordinate. It can display a central segment without claiming to cover the
  endpoints or to use two global endpoint phonon modes. At nonzero external
  pressure compare `H = E + PV`, with one pressure and one formula-unit
  normalization throughout; the plotted 2D values are not finite-temperature
  free energies.

For an explicitly prescribed substrate, use `ClampedModeCoordinates` with
`CalculatorModeEvaluator` to retain exactly the same fixed two cell vectors
and permitted open-row deformation as the endpoint/path calculation.
The [clamped mode-evaluation guide](CLAMPED_MODE_EVALUATIONS.md)
defines the common reference, unwrapped atom registration, scaled-cell units,
SCF checks and restart requirements.

## 5. Running with external calculators

Request enough MPI ranks for the active images. The product of the worker
count and the number of ranks per image must fit the allocation. Keep the
initial and final structures, calculator inputs, software version and
convergence settings with each result.

## 6. Checking path results

The [local strain-work API](STRAIN_WORK.md) computes the work of ASE forces and tensile stress
along a continuous displacement in physical units. It launches no calculator. Keep
imposed-cell partials, released-coordinate residual work, well-energy shifts
and actual barrier response separate.

For each image record the energy, forces, stress, electronic convergence
and atom order. Compare barriers at the same pressure and with the same
mechanical boundary conditions.
