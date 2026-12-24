# PhoNEB

**Phonon-guided variable-cell nudged elastic band calculations for crystal phase transitions**

How many internal coordinates are needed to reproduce a transition barrier?
PhoNEB lets you reoptimize a path in selected phonon subspaces and compare
its barrier with a fully relaxed path at the same pressure and endpoints.
Atomic displacements use a common reference cell. The lattice can relax
independently under the chosen mechanical boundary conditions.

## Install

Use Python 3.10 or later. Install in a fresh environment with

```bash
python -m pip install "phoneb[mode,plot]==0.0.3"
phoneb --version
```

**Upgrading from PhoNEB 0.0.1 or VARNEB?** The earlier PhoNEB release depends on
VARNEB, which also provides `vcneb` and the legacy console commands. Use a fresh environment or
follow the [migration instructions](https://github.com/xdzhu/PhoNEB/blob/main/README_VCNEB.md)
before installing this release.

For a source checkout, run `python -m pip install ".[mode,plot]"` in the
repository root. Then try `python examples/run_toy_vcneb.py`.
The analytic example gives a barrier of about 0.25 eV. The
[Cu example](https://github.com/xdzhu/PhoNEB/blob/main/examples/quickstart/ase_cu_fixed/README.md) runs the command-line
workflow with the EMT calculator provided by ASE.

## Test a set of phonons

```python
from phoneb import mode_guided_path, phonon_subspace, run_phonon_release
```

- Choose `mode_guided_path` to modify only the starting band.
- Choose `phonon_subspace` to restrict the internal degrees of freedom during optimization.
- Use `run_phonon_release` to release groups of modes in sequence and reoptimize at each step.

For an analytic example, see [the mode release test](https://github.com/xdzhu/PhoNEB/blob/main/tests/test_phonon_release.py).
It compares three nested bands with an independent ASE calculation.

## Resources

- [User manual](https://github.com/xdzhu/PhoNEB/blob/main/docs/USER_MANUAL.md) and [mechanical boundary conditions](https://github.com/xdzhu/PhoNEB/blob/main/docs/EPITAXIAL_BOUNDARY.md)
- [Theory and force conventions](https://github.com/xdzhu/PhoNEB/blob/main/docs/theory.md)
- [Compatibility and migration](https://github.com/xdzhu/PhoNEB/blob/main/README_VCNEB.md)
- [License](https://github.com/xdzhu/PhoNEB/blob/main/LICENSE) · GPL-3.0-or-later

Install the test dependencies with `python -m pip install ".[dev,mode,plot]" "ase==3.28.0"`
and run `python -m pytest -q -s tests`. External electronic structure calculations
require an ASE calculator, its executable and the corresponding potential files.
