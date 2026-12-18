"""
Centralized Numba JIT acceleration bridge with transparent fallback.
Provides fastmath compilation for mathematical hotspots (optics, waves, physics, 3D projection, particles).
"""

import os

__all__ = [
    "NUMBA_AVAILABLE",
    "is_numba_available",
    "jit_fast",
    "njit",
    "prange",
]


def _identity_decorator(func):
    """Return ``func`` unchanged when Numba is unavailable."""
    return func


# Allows disabling numba via environment variable (e.g. NUMBA_DISABLE=1) for debugging
_NUMBA_ENV_DISABLE = os.environ.get("NUMBA_DISABLE", "0").strip().lower() in ("1", "true", "yes")

try:
    if _NUMBA_ENV_DISABLE:
        raise ImportError("Numba disabled by NUMBA_DISABLE environment variable")
    from numba import njit, prange

    NUMBA_AVAILABLE = True
except (ImportError, OSError, RuntimeError):
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):
        """Fallback decorator when Numba is not installed or disabled."""
        del kwargs
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return _identity_decorator

    prange = range


def jit_fast(*args, **kwargs):
    """
    Standard JIT decorator for mathematical acceleration in the custom engine.
    Applies fastmath=True by default for maximum vectorization and floating-point speed.
    """
    if "fastmath" not in kwargs:
        kwargs["fastmath"] = True
    if len(args) == 1 and callable(args[0]):
        return njit(**kwargs)(args[0])
    return njit(*args, **kwargs)


def is_numba_available() -> bool:
    """Returns True if Numba JIT acceleration is active."""
    return NUMBA_AVAILABLE
