# Upgrading to PhoNEB 0.0.4

Use `python -m pip install --upgrade phoneb` to update an environment that
contains only PhoNEB 0.0.3. The new distribution installs the `phoneb`
Python package and the `phoneb` command. It leaves the names `vcneb` and
`varneb` to the separate VARNEB distribution.

If your environment also contains VARNEB or the 0.0.1 wrapper, use a fresh
environment for PhoNEB. Earlier releases could claim the same files in
`vcneb/`. Reinstall the original package in its own environment if needed.

## Updating a script

- Replace `from vcneb import VCNEB, run_vcneb` with `from phoneb import VCNEB, run_vcneb`.
- Use `phoneb` or `python -m phoneb` for the command line. Use `python -m phoneb.material_runner` for the advanced driver.
- Name the configuration `phoneb.json` or supply an explicit path. Update factory imports such as `phoneb.backends:make_ase_cp2k_factory`.
- Choose a new work directory. Preparation writes `initial-phoneb.traj` and `phoneb_preflight.json`. Execution writes `phoneb_run_preflight.json`, `phoneb.opt.log`, `phoneb.traj` and `phoneb_summary.json`.
- To continue a previous run, supply the saved trajectory explicitly with `--resume-snapshot` in a new directory. Read objects serialized with the old module names in their original environment.

The class `VCNEB` and the functions `interpolate_vcneb` and `run_vcneb` retain their names.
