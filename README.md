# PhoNEB

**Phonon-guided variable-cell nudged elastic band calculations for crystal phase transitions**

PhoNEB calculates transition paths while the atoms and lattice relax together.
It lets you test how well a few phonon modes reproduce a barrier. Choose the
modes, relax the band, then release more modes at the same pressure and with
the same endpoints. Compare each barrier with the fully relaxed result.

PhoNEB uses the [Atomic Simulation Environment (ASE)](https://ase-lib.org/).
Variable-cell calculations require a calculator that returns energy, forces
and stress.

## Install

Use Python 3.10 or later.

```bash
python -m pip install phoneb
phoneb --version
```

## Build your first path

This example creates five images between two periodic structures. A trial
displacement moves the two atoms in opposite directions perpendicular to
the endpoint displacement. You can run it immediately after installation.

```python
from ase import Atoms
from phoneb import Mode, mode_guided_path

start = Atoms("Si2", positions=[[1, 1, 1], [3, 1, 1]], cell=[6, 6, 6], pbc=True)
end = start.copy()
end.positions[1, 0] += 0.2

mode = Mode([[0, 1, 0], [0, -1, 0]])
images = mode_guided_path(start, end, 5, mode, amplitude=0.1)
print(images[2].positions.round(3))
```

At the midpoint the two y coordinates are 1.071 and 0.929 Å. Both endpoints
stay fixed. The mode shapes the starting path. To calculate a barrier,
attach a calculator to each image and relax the band.

## Choose which motions can relax

- Use `run_vcneb` to optimize a band with the selected cell degrees of freedom.
- Choose `phonon_subspace` to restrict the internal degrees of freedom during optimization.
- Use `run_phonon_release` to release groups of modes in sequence and reoptimize at each step.

For an analytic example, see [the mode release test](https://github.com/xdzhu/PhoNEB/blob/main/tests/test_phonon_release.py).
It compares three nested bands with an independent ASE calculation.

## Run from the command line

Run `phoneb init` to create `phoneb.json`. Set the endpoints and calculator,
then use `phoneb validate-config` and `phoneb prepare` to inspect the band.
The [Cu example](https://github.com/xdzhu/PhoNEB/blob/main/examples/quickstart/ase_cu_fixed/README.md)
runs a full calculation with ASE's built-in EMT calculator.

## Resources

- [User manual](https://github.com/xdzhu/PhoNEB/blob/main/docs/USER_MANUAL.md) and [mechanical boundary conditions](https://github.com/xdzhu/PhoNEB/blob/main/docs/EPITAXIAL_BOUNDARY.md)
- [Theory and force conventions](https://github.com/xdzhu/PhoNEB/blob/main/docs/theory.md)
- [Examples](https://github.com/xdzhu/PhoNEB/tree/main/examples)
- [License](https://github.com/xdzhu/PhoNEB/blob/main/LICENSE) · GPL-3.0-or-later

External electronic structure calculations require an ASE calculator, its executable
and the corresponding potential files.
