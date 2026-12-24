# Moving to PhoNEB 0.1.0

| Earlier Python call | Recommended call |
|---|---|
| `VCNEB(images)` | `PhoNEB(images, cell="unfixed")` |
| `interpolate_vcneb(a, b, n)` | `interpolate(a, b, n)` |
| `mode_guided_path(a, b, n, trial)` | `interpolate(a, b, n, mode=trial)` |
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
