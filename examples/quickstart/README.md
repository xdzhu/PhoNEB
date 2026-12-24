# PhoNEB examples

From the repository root, install `python -m pip install ".[mode,plot]"`.

```bash
python examples/run_toy_phoneb.py
python examples/run_release_and_refine.py
```

The first example uses an analytic potential with a 0.25 eV barrier.
The second relaxes a constrained band and then releases the constraint.
The [Cu example](ase_cu_fixed/README.md) demonstrates the command line.
