"""Backward-compatibility alias for ``engine.characters.two_d._rig_stamps``."""

import sys as _sys
from .two_d import _rig_stamps as _impl

_sys.modules[__name__] = _impl
