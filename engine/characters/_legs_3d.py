"""Backward-compatibility alias for ``engine.characters.three_d.legs``."""

import sys as _sys
from .three_d import legs as _impl

_sys.modules[__name__] = _impl
