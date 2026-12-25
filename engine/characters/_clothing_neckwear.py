"""Backward-compatibility alias for ``engine.characters.two_d._clothing_neckwear``."""

import sys as _sys
from .two_d import _clothing_neckwear as _impl

_sys.modules[__name__] = _impl
