"""Backward-compatibility alias for ``engine.characters.two_d._acc_hats``."""

import sys as _sys
from .two_d import _acc_hats as _impl

_sys.modules[__name__] = _impl
