"""Backward-compatibility alias for ``engine.characters.two_d._hands_sleeves``."""

import sys as _sys
from .two_d import _hands_sleeves as _impl

_sys.modules[__name__] = _impl
