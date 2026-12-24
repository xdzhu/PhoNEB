"""Allow both module execution and old imports of the material runner."""

import sys
from phoneb import material_runner as _runner

if __name__ == "__main__":
    _runner.main([*sys.argv[1:], "--legacy-label"])
else:
    sys.modules[__name__] = _runner
