"""Backward-compatibility alias for ``engine.characters.three_d.body``."""

import sys as _sys
from .three_d import body as _impl

_sys.modules[__name__] = _impl
