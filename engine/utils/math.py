"""Shared lightweight math and color utilities."""

from typing import Tuple

__all__ = ["clamp", "lerp_color"]


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """Clamp numeric value v to the closed interval [lo, hi]."""
    return max(lo, min(hi, v))


def lerp_color(
    a: Tuple[int, int, int],
    b: Tuple[int, int, int],
    t: float,
) -> Tuple[int, int, int]:
    """Linearly interpolate between two RGB color tuples at fraction t in [0, 1]."""
    t = clamp(t, 0.0, 1.0)
    return (
        max(0, min(255, int(round(a[0] + (b[0] - a[0]) * t)))),
        max(0, min(255, int(round(a[1] + (b[1] - a[1]) * t)))),
        max(0, min(255, int(round(a[2] + (b[2] - a[2]) * t)))),
    )
