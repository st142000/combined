"""Backward-compatibility alias for ``engine.characters.two_d._prim_torso``."""

import sys as _sys
from .two_d import _prim_torso as _impl

_sys.modules[__name__] = _impl
