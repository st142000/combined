"""Backward-compatibility alias for ``engine.characters.three_d.head_asset``."""

import sys as _sys
from .three_d import head_asset as _impl

_sys.modules[__name__] = _impl
