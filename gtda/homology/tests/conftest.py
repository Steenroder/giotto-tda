# Stub out C extensions and packages unavailable on Python 3.14 (no wheels).
# This conftest is loaded by pytest before any test module in this directory.
import sys
import types
from unittest.mock import MagicMock

# Packages that only have CPython 3.12 wheels
for _name in ("gph", "pyflagser"):
    if _name not in sys.modules:
        sys.modules[_name] = MagicMock()

# gtda.externals.modules is a real directory but its .so files are cpython-312
# only. Register it as a real package stub first, then stub each .so module.
_ext_modules_pkg = types.ModuleType("gtda.externals.modules")
_ext_modules_pkg.__path__ = []
sys.modules.setdefault("gtda.externals.modules", _ext_modules_pkg)

_gtda_so_modules = [
    "gtda_bottleneck",
    "gtda_wasserstein",
    "gtda_cubical_complex",
    "gtda_periodic_cubical_complex",
    "gtda_persistent_cohomology",
    "gtda_simplex_tree",
    "gtda_sparse_rips_complex",
    "gtda_strong_witness_complex",
    "gtda_witness_complex",
    "gtda_cech_complex",
]
for _so in _gtda_so_modules:
    _full = f"gtda.externals.modules.{_so}"
    if _full not in sys.modules:
        sys.modules[_full] = MagicMock()
