"""Backward-compatibility alias for ``engine.characters.two_d.hands``."""

import sys as _sys
from .two_d import hands as _impl

_sys.modules[__name__] = _impl
