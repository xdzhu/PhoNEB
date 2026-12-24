# PhoNEB examples

From the repository root, install `python -m pip install ".[mode,plot]"`.

```bash
phoneb demo
python examples/compare_cell_boundaries.py
python examples/run_toy_phoneb.py
python examples/run_release_and_refine.py
```

The demo and cell comparison are described in [the guide](../../docs/CELL_AND_MODES.md).
The toy example uses an analytic potential with a 0.25 eV barrier.
The refinement example relaxes a constrained band and then releases the constraint.
The [Cu example](ase_cu_fixed/README.md) demonstrates the command line.
