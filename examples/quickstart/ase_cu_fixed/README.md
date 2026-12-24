# Run PhoNEB on copper

After installing PhoNEB, run these commands from the repository root.

```bash
cd examples/quickstart/ase_cu_fixed
phoneb validate-config
phoneb prepare
phoneb run --execute
```

PhoNEB reads `phoneb.json` in this directory. The Cu endpoints differ by a
lattice translation, so the expected barrier is zero. This three-image
example uses ASE's EMT calculator and runs locally.

Inspect `run/initial-phoneb.traj` for the initial band and
`run/phoneb_summary.json` for the result. The summary should report
`converged` and a maximum force below 0.10 eV/Å. To repeat the calculation,
set `workdir` to a new directory in `phoneb.json`.
