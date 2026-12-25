"""Backward-compatibility alias for ``engine.characters.three_d.head``."""

import sys as _sys
from .three_d import head as _impl

_sys.modules[__name__] = _impl
