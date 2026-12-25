"""Backward-compatibility alias for ``engine.characters.two_d._clothing_casual``."""

import sys as _sys
from .two_d import _clothing_casual as _impl

_sys.modules[__name__] = _impl
