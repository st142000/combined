"""Backward-compatibility alias for ``engine.characters.two_d._hair_back``."""

import sys as _sys
from .two_d import _hair_back as _impl

_sys.modules[__name__] = _impl
