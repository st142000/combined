"""Backward-compatibility alias for ``engine.characters.two_d._acc_glasses``."""

import sys as _sys
from .two_d import _acc_glasses as _impl

_sys.modules[__name__] = _impl
