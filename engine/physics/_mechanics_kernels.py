"""Numba physics kernels and shared spring-coil rendering helpers for classical mechanics."""

import math
from typing import List, Tuple
import numpy as np
import skia

from engine.core.surface import Surface
from engine.utils.jit import jit_fast

__all__ = [
    "_clamp",
    "_dist",
    "_double_pendulum_deriv_jit",
    "_draw_spring_segments",
    "_lerp",
    "_lerp_color",
    "_norm",
    "_rk4_double_jit",
    "_spring_chain_step_kernel",
]


def _clamp(v: float, lo: float, hi: float) -> float:
    """Clamps ``v`` to inclusive range ``[lo, hi]``."""
    return max(lo, min(hi, v))


def _lerp(a: float, b: float, t: float) -> float:
    """Linearly interpolates from ``a`` to ``b`` at fraction ``t``."""
    return a + (b - a) * t


def _lerp_color(a: Tuple[int, int, int], b: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    """Linearly interpolates two 3-channel RGB tuples."""
    return tuple(int(_lerp(a[i], b[i], t)) for i in range(3))


@jit_fast
def _dist(ax: float, ay: float, bx: float, by: float) -> float:
    """Returns 2D Euclidean distance between ``(ax, ay)`` and ``(bx, by)``."""
    return math.hypot(bx - ax, by - ay)


@jit_fast
def _norm(dx: float, dy: float) -> Tuple[float, float]:
    """Normalizes 2D vector ``(dx, dy)`` or returns ``(0.0, 0.0)`` when degenerate."""
    d = math.hypot(dx, dy)
    if d < 1e-9:
        return 0.0, 0.0
    return dx / d, dy / d


@jit_fast
def _double_pendulum_deriv_jit(th1, dth1, th2, dth2, g, L1, L2, m1, m2, damping):
    """Evaluates Lagrangian angular derivatives for a damped planar double pendulum."""
    d = th1 - th2
    cos_d, sin_d = math.cos(d), math.sin(d)
    den1 = (m1 + m2) * L1 - m2 * L1 * cos_d * cos_d
    den2 = (L2 / L1) * den1
    ddth1 = (
        (m2 * L1 * dth1 * dth1 * sin_d * cos_d + m2 * g * math.sin(th2) * cos_d + m2 * L2 * dth2 * dth2 * sin_d - (m1 + m2) * g * math.sin(th1)) / den1
        - damping * dth1
    )
    ddth2 = (
        (-m2 * L2 * dth2 * dth2 * sin_d * cos_d + (m1 + m2) * g * math.sin(th1) * cos_d - (m1 + m2) * L1 * dth1 * dth1 * sin_d - (m1 + m2) * g * math.sin(th2)) / den2
        - damping * dth2
    )
    return dth1, ddth1, dth2, ddth2


@jit_fast
def _rk4_double_jit(th1, w1, th2, w2, dt, g, L1, L2, m1, m2, damping):
    """Performs one 4th-order Runge-Kutta integration step on double pendulum state."""
    k1_0, k1_1, k1_2, k1_3 = _double_pendulum_deriv_jit(th1, w1, th2, w2, g, L1, L2, m1, m2, damping)
    k2_0, k2_1, k2_2, k2_3 = _double_pendulum_deriv_jit(th1 + 0.5 * dt * k1_0, w1 + 0.5 * dt * k1_1, th2 + 0.5 * dt * k1_2, w2 + 0.5 * dt * k1_3, g, L1, L2, m1, m2, damping)
    k3_0, k3_1, k3_2, k3_3 = _double_pendulum_deriv_jit(th1 + 0.5 * dt * k2_0, w1 + 0.5 * dt * k2_1, th2 + 0.5 * dt * k2_2, w2 + 0.5 * dt * k2_3, g, L1, L2, m1, m2, damping)
    k4_0, k4_1, k4_2, k4_3 = _double_pendulum_deriv_jit(th1 + dt * k3_0, w1 + dt * k3_1, th2 + dt * k3_2, w2 + dt * k3_3, g, L1, L2, m1, m2, damping)
    dt6 = dt / 6.0
    return (
        th1 + dt6 * (k1_0 + 2.0 * k2_0 + 2.0 * k3_0 + k4_0),
        w1 + dt6 * (k1_1 + 2.0 * k2_1 + 2.0 * k3_1 + k4_1),
        th2 + dt6 * (k1_2 + 2.0 * k2_2 + 2.0 * k3_2 + k4_2),
        w2 + dt6 * (k1_3 + 2.0 * k2_3 + 2.0 * k3_3 + k4_3),
    )


@jit_fast
def _spring_chain_step_kernel(
    nodes_x,
    nodes_y,
    vel_x,
    vel_y,
    n_masses: int,
    phys_params: Tuple[float, float, float, float, float, float, float],
    substeps: int = 4,
):
    """Symplectic-Euler sub-stepped integration kernel for a linear mass-spring chain."""
    k, c, mass, gx, gy, rest_len, dt = phys_params
    sub_dt = dt / float(substeps)
    inv_mass = 1.0 / max(1e-6, mass)
    acc_x = np.empty(n_masses, dtype=np.float64)
    acc_y = np.empty(n_masses, dtype=np.float64)

    for _ in range(substeps):
        for i in range(n_masses):
            mi = i + 1
            ax, ay = gx, gy
            cx, cy = nodes_x[mi], nodes_y[mi]
            for j in (mi - 1, mi + 1):
                dx, dy = nodes_x[j] - cx, nodes_y[j] - cy
                dist = math.hypot(dx, dy)
                if dist < 1e-6:
                    continue
                ux, uy = dx / dist, dy / dist
                ext = dist - rest_len
                rel_vx = vel_x[i] - (vel_x[j - 1] if 1 <= j <= n_masses else 0.0)
                rel_vy = vel_y[i] - (vel_y[j - 1] if 1 <= j <= n_masses else 0.0)
                damp_proj = rel_vx * ux + rel_vy * uy
                ax += ((k * ext) * ux - c * damp_proj * ux) * inv_mass
                ay += ((k * ext) * uy - c * damp_proj * uy) * inv_mass
            acc_x[i], acc_y[i] = ax, ay
        for i in range(n_masses):
            vel_x[i] += acc_x[i] * sub_dt
            vel_y[i] += acc_y[i] * sub_dt
            nodes_x[i + 1] += vel_x[i] * sub_dt
            nodes_y[i + 1] += vel_y[i] * sub_dt


def _draw_spring_segments(
    surface: Surface,
    pts: List[Tuple[float, float]],
    color: Tuple[int, int, int],
    alpha: int,
    stroke: int,
) -> None:
    """Strokes an anti-aliased continuous Skia polyline path for spring coils."""
    if len(pts) < 2:
        return
    path = skia.Path()
    path.moveTo(float(pts[0][0]), float(pts[0][1]))
    for px, py in pts[1:]:
        path.lineTo(float(px), float(py))
    surface.canvas.drawPath(
        path,
        skia.Paint(
            Color=skia.ColorSetARGB(int(alpha), *color[:3]),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=stroke,
            StrokeCap=skia.Paint.kRound_Cap,
            StrokeJoin=skia.Paint.kRound_Join,
            AntiAlias=True,
        ),
    )
