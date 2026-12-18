"""Numba JIT kernels and low-level shape mesh helpers for particle simulations."""

import math
from typing import Tuple
import numpy as np

from engine.utils.jit import jit_fast

__all__ = [
    "_batch_update_particle_field_kernel",
    "_batch_update_particles_kernel",
    "_build_particle_mesh_kernel",
]


@jit_fast
def _batch_update_particles_kernel(xs, ys, vxs, vys, ages, angles, spins, dt, gx, gy, drag):
    """Advances live emitter particle positions, velocities, spin angles, and ages in bulk."""
    n = xs.shape[0]
    factor = max(0.0, 1.0 - drag * dt)
    for i in range(n):
        vxs[i] = (vxs[i] + gx * dt) * factor
        vys[i] = (vys[i] + gy * dt) * factor
        xs[i] += vxs[i] * dt
        ys[i] += vys[i] * dt
        angles[i] += spins[i] * dt
        ages[i] += dt


@jit_fast
def _batch_update_particle_field_kernel(xs, ys, vxs, vys, dt, x_min, x_max, y_min, y_max):
    """Advances ambient field particles with toroidal edge wrapping across the bounding box."""
    n = xs.shape[0]
    for i in range(n):
        nx = xs[i] + vxs[i] * dt
        ny = ys[i] + vys[i] * dt
        if nx > x_max:
            nx = x_min
        elif nx < x_min:
            nx = x_max
        if ny > y_max:
            ny = y_min
        elif ny < y_min:
            ny = y_max
        xs[i] = nx
        ys[i] = ny


@jit_fast
def _write_vertex(out, ptr, x, y, cr, cg, cb, ca):
    """Writes one colored 2D mesh vertex into ``out[ptr]`` and returns ``ptr + 1``."""
    out[ptr, 0] = x
    out[ptr, 1] = y
    out[ptr, 2] = cr
    out[ptr, 3] = cg
    out[ptr, 4] = cb
    out[ptr, 5] = ca
    return ptr + 1


@jit_fast
def _emit_quad_tris(out, ptr, coords, cr, cg, cb, ca):
    """Emits two triangles for a quad given flattened 8-float corner array ``coords``."""
    x0, y0, x1, y1, x2, y2, x3, y3 = coords
    ptr = _write_vertex(out, ptr, x0, y0, cr, cg, cb, ca)
    ptr = _write_vertex(out, ptr, x1, y1, cr, cg, cb, ca)
    ptr = _write_vertex(out, ptr, x2, y2, cr, cg, cb, ca)
    ptr = _write_vertex(out, ptr, x0, y0, cr, cg, cb, ca)
    ptr = _write_vertex(out, ptr, x2, y2, cr, cg, cb, ca)
    return _write_vertex(out, ptr, x3, y3, cr, cg, cb, ca)


@jit_fast
def _emit_circle_tris(out, ptr, cx, cy, r, seg, cr, cg, cb, ca):
    """Emits a ``seg``-slice triangle fan circle into ``out``."""
    step_ang = 2.0 * math.pi / float(seg)
    for s in range(seg):
        a1 = s * step_ang
        a2 = (s + 1) * step_ang
        ptr = _write_vertex(out, ptr, cx, cy, cr, cg, cb, ca)
        ptr = _write_vertex(out, ptr, cx + r * math.cos(a1), cy + r * math.sin(a1), cr, cg, cb, ca)
        ptr = _write_vertex(out, ptr, cx + r * math.cos(a2), cy + r * math.sin(a2), cr, cg, cb, ca)
    return ptr


@jit_fast
def _build_particle_mesh_kernel(
    xs, ys, radii, colors, alphas, angles, vxs, vys, shapes,
    view_box: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    seg: int = 12,
):
    """Builds indexed triangle vertex buffers ``(N, 6)`` for circle, square, and spark particles."""
    origin_x, origin_y, hw, hh = view_box
    n = len(xs)
    out = np.zeros((n * 36, 6), dtype=np.float32)
    ptr = 0
    for i in range(n):
        r, ca = radii[i], alphas[i]
        if r <= 0.0 or ca <= 0.0:
            continue
        cx, cy = xs[i] - origin_x - hw, ys[i] - origin_y - hh
        cr, cg, cb = colors[i, 0] / 255.0, colors[i, 1] / 255.0, colors[i, 2] / 255.0
        sh = shapes[i]
        if sh == 1:
            rad = math.radians(angles[i])
            ca_r, sa_r = math.cos(rad), math.sin(rad)
            coords = (
                cx + (-r * ca_r + r * sa_r), cy + (-r * sa_r - r * ca_r),
                cx + (r * ca_r + r * sa_r), cy + (r * sa_r - r * ca_r),
                cx + (r * ca_r - r * sa_r), cy + (r * sa_r + r * ca_r),
                cx + (-r * ca_r - r * sa_r), cy + (-r * sa_r + r * ca_r),
            )
            ptr = _emit_quad_tris(out, ptr, coords, cr, cg, cb, ca)
        elif sh == 2 and math.hypot(vxs[i], vys[i]) > 1e-3:
            spd = math.hypot(vxs[i], vys[i])
            nx, ny = vxs[i] / spd, vys[i] / spd
            px, py = -ny, nx
            tail_len, th = min(r * 4.0, 30.0), max(1.0, r * 0.3)
            ex, ey = cx - nx * tail_len, cy - ny * tail_len
            coords = (
                cx + px * th, cy + py * th, cx - px * th, cy - py * th,
                ex - px * th, ey - py * th, ex + px * th, ey + py * th,
            )
            ptr = _emit_quad_tris(out, ptr, coords, cr, cg, cb, ca)
        else:
            ptr = _emit_circle_tris(out, ptr, cx, cy, r, seg, cr, cg, cb, ca)
    return out[:ptr]
