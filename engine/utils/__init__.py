"""
Engine Utilities Subsystem
Provides easing functions, timing curves, and JIT hardware acceleration.
"""
from .easing import Easing
from .jit import jit_fast, is_numba_available
from .math import clamp, lerp_color
from .opts import expose_opts_signature, extract_opts, mirror_opts_signature, resolve_addon, resolve_named_preset, split_opts

__all__ = [
    "Easing",
    "clamp",
    "expose_opts_signature",
    "extract_opts",
    "is_numba_available",
    "jit_fast",
    "lerp_color",
    "mirror_opts_signature",
    "resolve_addon",
    "resolve_named_preset",
    "split_opts",
]
