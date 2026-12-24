"""Source compatibility for scripts and serialized classes using vcneb."""

from importlib import import_module as _import
from pkgutil import iter_modules as _modules
import sys as _sys

import phoneb as _phoneb
from phoneb import *  # noqa: F401,F403
from phoneb import __all__, __version__

# Both spellings must resolve to the same classes, including those used in
# isinstance checks and trajectory postprocessing. CLI modules have their
# own entry points so python -m vcneb.material_runner remains executable.
for _, _name, _ in _modules(_phoneb.__path__):
    if _name not in {"__main__", "cli", "material_runner"}:
        _module = _import(f"phoneb.{_name}")
        _sys.modules[f"{__name__}.{_name}"] = _module
        globals()[_name] = _module
