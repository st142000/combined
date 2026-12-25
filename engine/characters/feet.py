"""Backward-compatibility alias for ``engine.characters.two_d.feet``."""

import sys as _sys
from .two_d import feet as _impl

_sys.modules[__name__] = _impl
