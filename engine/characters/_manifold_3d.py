"""Backward-compatibility alias for ``engine.characters.three_d.manifold``."""

import sys as _sys
from .three_d import manifold as _impl

_sys.modules[__name__] = _impl
