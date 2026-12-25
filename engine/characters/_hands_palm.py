"""Backward-compatibility alias for ``engine.characters.two_d._hands_palm``."""

import sys as _sys
from .two_d import _hands_palm as _impl

_sys.modules[__name__] = _impl
