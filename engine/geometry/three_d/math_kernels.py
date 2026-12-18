"""
Numba-Accelerated Vector Algebra, Rotation Matrices, and 3D Projection Kernels.
"""

import math
import numpy as np
from engine.utils.jit import jit_fast


@jit_fast
def _dot3(a, b):
    """Internal helper to dot3."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@jit_fast
def _cross3(a, b):
    """Internal helper to cross3."""
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


@jit_fast
def _norm3(v):
    """Internal helper to norm3."""
    d = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
    if d < 1e-9:
        return (0.0, 0.0, 0.0)
    return (v[0] / d, v[1] / d, v[2] / d)


@jit_fast
def _sub3(a, b):
    """Internal helper to sub3."""
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


@jit_fast
def _face_normal_jit(ax, ay, az, bx, by, bz, cx, cy, cz):
    """Internal helper to face normal jit."""
    abx, aby, abz = bx - ax, by - ay, bz - az
    acx, acy, acz = cx - ax, cy - ay, cz - az
    nx = aby * acz - abz * acy
    ny = abz * acx - abx * acz
    nz = abx * acy - aby * acx
    d = math.sqrt(nx * nx + ny * ny + nz * nz)
    if d < 1e-9:
        return (0.0, 0.0, 0.0)
    return (nx / d, ny / d, nz / d)


def _face_normal(verts, face):
    """Computes outward unit normal of a polygon face."""
    a, b, c = verts[face[0]], verts[face[1]], verts[face[2]]
    return _face_normal_jit(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2])


def _face_centroid(verts, face):
    """Internal helper to face centroid."""
    n = len(face)
    return (
        sum(verts[i][0] for i in face) / n,
        sum(verts[i][1] for i in face) / n,
        sum(verts[i][2] for i in face) / n,
    )


def _rot_x(a):
    """Internal helper to rot x."""
    c, s = math.cos(a), math.sin(a)
    return [(1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)]


def _rot_y(a):
    """Internal helper to rot y."""
    c, s = math.cos(a), math.sin(a)
    return [(c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)]


def _rot_z(a):
    """Internal helper to rot z."""
    c, s = math.cos(a), math.sin(a)
    return [(c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)]


def _mat_mul_vec(m, v):
    """Internal helper to mat mul vec."""
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def _mat_mul(a, b):
    """Internal helper to mat mul."""
    return [
        [sum(a[r][k] * b[k][c] for k in range(3)) for c in range(3)]
        for r in range(3)
    ]


def _rot_axis_angle(axis, angle_deg):
    """Rodrigues rotation matrix for an arbitrary 3D axis."""
    angle = math.radians(angle_deg)
    d = math.sqrt(axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2)
    ax, ay, az = (0.0, 0.0, 0.0) if d < 1e-9 else (axis[0] / d, axis[1] / d, axis[2] / d)
    c, s = math.cos(angle), math.sin(angle)
    t = 1.0 - c
    return [
        [t * ax * ax + c, t * ax * ay - s * az, t * ax * az + s * ay],
        [t * ax * ay + s * az, t * ay * ay + c, t * ay * az - s * ax],
        [t * ax * az - s * ay, t * ay * az + s * ax, t * az * az + c],
    ]


@jit_fast
def _batch_transform_and_project_kernel(verts, rot_mat, pos3d, cam_basis, cam_params):
    """Transform vertices to world space and perspective-project them using JIT."""
    n = verts.shape[0]
    world_verts = np.empty((n, 3), dtype=np.float64)
    proj_coords = np.empty((n, 3), dtype=np.float64)
    valid_mask = np.zeros(n, dtype=np.bool_)
    f, near, far, aspect, screen_w, screen_h = (
        cam_params[0], cam_params[1], cam_params[2], cam_params[3], cam_params[4], cam_params[5]
    )
    half_w = screen_w * 0.5
    half_h = screen_h * 0.5

    for i in range(n):
        vx, vy, vz = verts[i, 0], verts[i, 1], verts[i, 2]
        wx = rot_mat[0, 0] * vx + rot_mat[0, 1] * vy + rot_mat[0, 2] * vz + pos3d[0]
        wy = rot_mat[1, 0] * vx + rot_mat[1, 1] * vy + rot_mat[1, 2] * vz + pos3d[1]
        wz = rot_mat[2, 0] * vx + rot_mat[2, 1] * vy + rot_mat[2, 2] * vz + pos3d[2]
        world_verts[i, 0] = wx
        world_verts[i, 1] = wy
        world_verts[i, 2] = wz

        dx, dy, dz = wx - cam_basis[0, 0], wy - cam_basis[0, 1], wz - cam_basis[0, 2]
        cx = dx * cam_basis[1, 0] + dy * cam_basis[1, 1] + dz * cam_basis[1, 2]
        cy = dx * cam_basis[2, 0] + dy * cam_basis[2, 1] + dz * cam_basis[2, 2]
        cz = dx * cam_basis[3, 0] + dy * cam_basis[3, 1] + dz * cam_basis[3, 2]

        if cz >= near and cz <= far:
            proj_coords[i, 0] = (cx / (cz * aspect)) * f * half_w + half_w
            proj_coords[i, 1] = -(cy / cz) * f * half_h + half_h
            proj_coords[i, 2] = cz
            valid_mask[i] = True
    return world_verts, proj_coords, valid_mask


@jit_fast
def _batch_world_verts_kernel(verts, rot_mat, pos3d):
    """Internal helper to batch world verts kernel."""
    n = verts.shape[0]
    out = np.empty((n, 3), dtype=np.float64)
    for i in range(n):
        vx, vy, vz = verts[i, 0], verts[i, 1], verts[i, 2]
        out[i, 0] = rot_mat[0, 0] * vx + rot_mat[0, 1] * vy + rot_mat[0, 2] * vz + pos3d[0]
        out[i, 1] = rot_mat[1, 0] * vx + rot_mat[1, 1] * vy + rot_mat[1, 2] * vz + pos3d[1]
        out[i, 2] = rot_mat[2, 0] * vx + rot_mat[2, 1] * vy + rot_mat[2, 2] * vz + pos3d[2]
    return out


__all__ = [
    "_dot3",
    "_cross3",
    "_norm3",
    "_sub3",
    "_face_normal_jit",
    "_face_normal",
    "_face_centroid",
    "_rot_x",
    "_rot_y",
    "_rot_z",
    "_mat_mul_vec",
    "_mat_mul",
    "_rot_axis_angle",
    "_batch_transform_and_project_kernel",
    "_batch_world_verts_kernel",
]
