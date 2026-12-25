"""Backward-compatibility alias for ``engine.characters.two_d.accessories``."""

import sys as _sys
from .two_d import accessories as _impl

_sys.modules[__name__] = _impl
