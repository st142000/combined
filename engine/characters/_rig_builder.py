"""Backward-compatibility alias for ``engine.characters.two_d._rig_builder``."""

import sys as _sys
from .two_d import _rig_builder as _impl

_sys.modules[__name__] = _impl
