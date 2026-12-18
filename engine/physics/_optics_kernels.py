"""Numba JIT geometric reflection, Snell's-law refraction, and intersection kernels."""

import math
from typing import Optional, Tuple

from engine.utils.jit import jit_fast

__all__ = [
    "_clamp",
    "_lerp_color",
    "_normalize",
    "_ray_circle_intersect",
    "_ray_circle_intersect_jit",
    "_ray_segment_intersect",
    "_ray_segment_intersect_jit",
    "_reflect",
    "_refract",
]


def _clamp(v: float, lo: float, hi: float) -> float:
    """Clamps ``v`` to inclusive range ``[lo, hi]``."""
    return max(lo, min(hi, v))


def _lerp_color(a: Tuple[int, int, int], b: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    """Linearly interpolates between two RGB tuples by clamped fraction ``t``."""
    t = _clamp(t, 0.0, 1.0)
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


@jit_fast
def _normalize(dx: float, dy: float) -> Tuple[float, float]:
    """Returns unit direction vector ``(dx, dy)`` or ``(0.0, 0.0)`` when zero-length."""
    d = math.hypot(dx, dy)
    if d < 1e-9:
        return 0.0, 0.0
    return dx / d, dy / d


@jit_fast
def _reflect(dx: float, dy: float, nx: float, ny: float) -> Tuple[float, float]:
    """Reflects direction ``(dx, dy)`` about unit surface normal ``(nx, ny)``."""
    dot = dx * nx + dy * ny
    return dx - 2.0 * dot * nx, dy - 2.0 * dot * ny


@jit_fast
def _refract(dx: float, dy: float, nx: float, ny: float, n1: float, n2: float) -> Tuple[float, float, bool]:
    """Computes Snell's-law refraction direction and total internal reflection flag."""
    cos_i = -(dx * nx + dy * ny)
    if cos_i < 0.0:
        nx, ny = -nx, -ny
        cos_i = -cos_i
    ratio = n1 / n2
    sin2_t = ratio ** 2 * (1.0 - cos_i ** 2)
    if sin2_t > 1.0:
        dot = dx * nx + dy * ny
        return dx - 2.0 * dot * nx, dy - 2.0 * dot * ny, True
    cos_t = math.sqrt(1.0 - sin2_t)
    return ratio * dx + (ratio * cos_i - cos_t) * nx, ratio * dy + (ratio * cos_i - cos_t) * ny, False


@jit_fast
def _ray_segment_intersect_jit(ox: float, oy: float, dx: float, dy: float, ax: float, ay: float, bx: float, by: float):
    """Computes 2D ray-segment intersection ``(hit, t, s, nx, ny)``."""
    sx, sy = bx - ax, by - ay
    denom = dx * sy - dy * sx
    if abs(denom) < 1e-9:
        return False, 0.0, 0.0, 0.0, 0.0
    t = ((ax - ox) * sy - (ay - oy) * sx) / denom
    s = ((ax - ox) * dy - (ay - oy) * dx) / denom
    if t > 1e-4 and -1e-6 <= s <= 1.0 + 1e-6:
        d = math.hypot(-sy, sx)
        nx, ny = (0.0, 0.0) if d < 1e-9 else (-sy / d, sx / d)
        return True, t, max(0.0, min(1.0, s)), nx, ny
    return False, 0.0, 0.0, 0.0, 0.0


def _ray_segment_intersect(ox, oy, dx, dy, ax, ay, bx, by) -> Optional[Tuple[float, float, float, float]]:
    """Ray-segment intersection returning ``(t, s, nx, ny)`` or ``None``."""
    hit, t, s, nx, ny = _ray_segment_intersect_jit(ox, oy, dx, dy, ax, ay, bx, by)
    return (t, s, nx, ny) if hit else None


@jit_fast
def _ray_circle_intersect_jit(ox: float, oy: float, dx: float, dy: float, cx: float, cy: float, r: float):
    """Computes smallest positive ray-circle intersection ``(hit, t, nx, ny)``."""
    fx, fy = ox - cx, oy - cy
    a = dx * dx + dy * dy
    b = 2.0 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - r * r
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return False, 0.0, 0.0, 0.0
    sq = math.sqrt(disc)
    t1, t2 = (-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)
    t = t1 if t1 > 1e-4 else -1.0
    if t2 > 1e-4 and (t < 0.0 or t2 < t):
        t = t2
    if t < 0.0:
        return False, 0.0, 0.0, 0.0
    hx, hy = ox + dx * t - cx, oy + dy * t - cy
    d = math.hypot(hx, hy)
    nx, ny = (0.0, 0.0) if d < 1e-9 else (hx / d, hy / d)
    return True, t, nx, ny


def _ray_circle_intersect(ox, oy, dx, dy, cx, cy, r) -> Optional[Tuple[float, float, float]]:
    """Ray-circle intersection returning ``(t, nx, ny)`` or ``None``."""
    hit, t, nx, ny = _ray_circle_intersect_jit(ox, oy, dx, dy, cx, cy, r)
    return (t, nx, ny) if hit else None
