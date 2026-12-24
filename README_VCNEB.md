# Migrating from VARNEB to PhoNEB

PhoNEB 0.0.1 used VARNEB 0.0.2 as its implementation. PhoNEB 0.0.3
provides its own implementation and the legacy module and commands.
A fresh virtual environment is the simplest way to keep the older
distribution for another project.

### Upgrade an existing environment

Check which interpreter you are using with `python -m pip --version`.
In the environment you want to migrate, remove the old distributions
before installing PhoNEB. If only VARNEB is installed, omit `phoneb`
from the uninstall command.

```bash
python -m pip uninstall phoneb varneb
python -m pip install "phoneb[mode,plot]==0.0.3"
python -c "import phoneb, vcneb; assert phoneb.VCNEB is vcneb.VCNEB"
phoneb --version
python -m pip check
```

An ordinary `pip install -U phoneb` can leave the old `varneb` distribution
installed. Both distributions then own the same legacy files. If you already
upgraded this way, repeat the steps above to restore all three commands.
If another application requires `varneb` as a distribution, keep it in a
separate environment. The original package remains available on PyPI.

### Existing scripts

| Existing use | PhoNEB equivalent |
|---|---|
| `from vcneb import VCNEB, run_vcneb` | `from phoneb import VCNEB, run_vcneb` |
| `from vcneb.core import VCNEB` | `from phoneb.core import VCNEB` |
| `varneb` or `vcneb` | `phoneb` |
| `python -m vcneb.material_runner` | `python -m phoneb.material_runner` |
| `varneb prepare` | `phoneb prepare varneb.json` |

The old imports and commands still work. The two older commands default to
`varneb.json`. The new command defaults to `phoneb.json`. Pass the path
explicitly to reuse an existing file. Keep the original filenames for
restarts, including `varneb_preflight.json`, `vcneb.traj` and
`vcneb_summary.json`. Existing factory symbols and saved subspace records
remain valid. The term VCNEB refers to the variable-cell method.
