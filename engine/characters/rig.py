"""Backward-compatibility alias for ``engine.characters.two_d.rig``."""

import sys as _sys
from .two_d import rig as _impl

_sys.modules[__name__] = _impl
