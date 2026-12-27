# Upgrading to PhoNEB 0.2.0

## Moving from 0.1.0

**Check the periodic branch of your starting path.** `ph.interpolate` now
defaults to `mic=True`, including calls with `mode=`. For a short hop from
0.95 to 0.05 along one periodic direction of a cubic cell, the final
unwrapped coordinate is 1.05. For a deliberate whole-cell translation
from 0.2 to 1.2, the nearest image would give zero motion. Use the
following call to preserve the original displacement.

```python
images = ph.interpolate(initial, final, 7, mic=False)
```

The older `interpolate_vcneb` and `mode_guided_path` entry points keep
their `mic=False` defaults. JSON retains `"mic": true`. The new default
only applies when building an initial path. Existing chains passed to
`PhoNEB`, `relax` or `release` keep their supplied periodic branches.

With MIC enabled, matching, displacement reports and interpolation now
use Cartesian distances in the mean endpoint cell after any alignment.
Only periodic lattice vectors can shift. In a skew cell, independently
rounding fractional components can miss a shorter image. This correction
can change **both Python and JSON paths**, even if you already requested
`mic=True`. Check atom identities and view the initial chain. For exact
reproduction of an old branch, keep the original chain or use 0.1.0.
A short periodic displacement alone cannot identify a reaction mechanism.

**Use `calculator=` in new scripts.** The previous `calculator_factory=`
keyword is still supported by `ph.relax` and `ph.release`. Supply one
spelling. The callable receives `(index, atoms, directory)` and returns
a fresh ASE calculator for each image. You can omit it in `ph.relax`
when each image already has a calculator. Give file-based calculators
a fresh `workdir`. See the [two complete examples](../examples/al_vacancy/README.md).

## Python and JSON

Python is the shortest route for new scripts. The schema 1 JSON workflow
remains supported. Choose matching options explicitly when switching.

| Choice | Python 0.2.0 | JSON schema 1 |
|---|---|---|
| Atom correspondence | `mapping=None` keeps order by default | `"mapping": "auto"` |
| Common translation | `align_translation=False` | `"align_translation": true` |
| Minimum image | `mic=True` | `"mic": true` |
| Cell interpolation | `cell_interpolation="linear"` | `"cell_interpolation": "log_strain"` except with fixed axes |
| Cell orientation | `align_cells=True` | `"align_cells": true` except with fixed axes |
| Mechanical boundary | `cell=` is required when optimizing | Omission retains full cell freedom |
| Force tolerance in eV/Å | `fmax=0.10` | `"fmax_ev_per_angstrom": 0.10` |
| Parallel image evaluation | `image_executor=ph.ThreadedCalculatorExecutor(2)` | `"image_workers": 2` |

Image evaluation is serial by default. The last row shows a two-worker
example. Ensure the calculator supports concurrent use in separate
directories. With `fixed_axes`, use `align_cells=False` and
`cell_interpolation="linear"` for pre-registered endpoints, as JSON does.

To reproduce the usual JSON path preparation in Python without fixed axes,
use the same input structures, image count and the following options.

```python
images = ph.interpolate(
    initial, final, 7, mapping="auto", align_translation=True,
    mic=True, align_cells=True, cell_interpolation="log_strain",
)
```

To preserve the input atom order in JSON, set `"mapping": "identity"`
and `"align_translation": false` together. Translation alignment may
otherwise reassign like atoms. The CLI now warns if that happens with
identity mapping. Check `images[0].info["vcneb_path_metadata"]`.

## Optimization and analysis

- `ph.relax` accepts `maxstep=` directly. Pass it once, either directly or
  inside `optimizer_kwargs`.
- Use `gamma.optical_groups()` to inspect degenerate groups and
  `gamma.project_path(images, reference=reference)` to project a continuous
  path. Group indices refer to the loaded mode basis.
- Use `from phoneb.path import read_chain_with_results` to analyze a stored
  chain with its energies and forces. `ph.read_chain_trajectory` makes
  geometry copies suitable for attaching new calculators. See
  [reading a saved chain](CELL_AND_MODES.md#read-a-saved-chain).
- In `examples/analyze_path_gamma_modes.py`, `--work-pressure-gpa` now
  raises `ValueError` for an incomplete input with no full chain. The
  previous script raised `IndexError`. Both exit without producing results.

## Moving from pre-0.1 Python calls

| Earlier Python call | Recommended call |
|---|---|
| `VCNEB(images)` | `PhoNEB(images, cell="unfixed")` |
| `interpolate_vcneb(a, b, n)` | `interpolate(a, b, n, mic=False)` |
| `mode_guided_path(a, b, n, trial)` | `interpolate(a, b, n, mode=trial, mic=False)` |
| `chain, opt = run_vcneb(images)` | `r = relax(images, cell="unfixed")`, then `r.band` and `r.optimizer` |
| `phonon_subspace(...)` | Pass `reference`, `modes` and `selected` directly to `PhoNEB` or `relax` |
| `run_phonon_release(..., variable_cell=False)` | `r = release(..., cell="fixed")`, then `r.stages` and `r.bands` |

The new entry points require `cell`. `"variable"` and `"unfixed"` mean the same
thing. See [partial cells](CELL_AND_MODES.md). Use `pressure_gpa` in GPa.
The older low-level `VCNEB(pressure=...)` takes eV/Å³. For an old value `p`,
pass `pressure_gpa=p/ase.units.GPa`.

The new `release` and `relax` factories receive `(index, atoms, directory)`.
Earlier `run_phonon_release` callbacks receive `(stage, index, atoms)`.
Update the callback when switching APIs. Use `"all"` for the last stage.
Explicit imports of earlier names still resolve on demand. Wildcard imports
now expose only the six main objects and the version.

Existing schema 1 JSON accepts `cell_mode="full"` or `"fixed"`. Use `cell` for
new configurations. Omitted lattice settings in old JSON retain the full-cell
default. An explicit `climb=false` conflicts with `climb_after`. Delayed CI
must actually activate for the result to count as converged. Run in a new
directory when changing settings or versions. Keep historical results in place.
