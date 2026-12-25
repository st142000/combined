"""Backward-compatibility alias for ``engine.characters.three_d.skinning``."""

import sys as _sys
from .three_d import skinning as _impl

_sys.modules[__name__] = _impl
