"""Backward-compatibility alias for ``engine.characters.two_d._rig_idle``."""

import sys as _sys
from .two_d import _rig_idle as _impl

_sys.modules[__name__] = _impl
