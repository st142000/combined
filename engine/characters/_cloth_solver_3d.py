"""Backward-compatibility alias for ``engine.characters.three_d.cloth_solver``."""

import sys as _sys
from .three_d import cloth_solver as _impl

_sys.modules[__name__] = _impl
