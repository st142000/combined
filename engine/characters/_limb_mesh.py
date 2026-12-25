"""Backward-compatibility alias for ``engine.characters.two_d._limb_mesh``."""

import sys as _sys
from .two_d import _limb_mesh as _impl

_sys.modules[__name__] = _impl
