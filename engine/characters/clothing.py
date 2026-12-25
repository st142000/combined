"""Backward-compatibility alias for ``engine.characters.two_d.clothing``."""

import sys as _sys
from .two_d import clothing as _impl

_sys.modules[__name__] = _impl
