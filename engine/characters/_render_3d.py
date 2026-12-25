"""Backward-compatibility alias for ``engine.characters.three_d.renderer``."""

import sys as _sys
from .three_d import renderer as _impl

_sys.modules[__name__] = _impl
