"""Backward-compatibility alias for ``engine.characters.two_d._prim_mouths``."""

import sys as _sys
from .two_d import _prim_mouths as _impl

_sys.modules[__name__] = _impl
