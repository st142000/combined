"""Procedural hardware-3D primitive builders for `GL3DMesh`."""

import math
from typing import Callable, List, Optional, Tuple
import numpy as np

from .gl_material import GL3DMaterial


def _append_disc_cap(
    buffers: Tuple[List, List, List, List, List, List],
    disc_spec: Tuple[float, float, float, Tuple[float, float, float]],
    segments: int,
    flip_winding: bool,
) -> None:
    """Appends a fan-triangulated circular cap disc onto mesh attribute lists."""
    verts, normals, colors, uvs, indices, wire_indices = buffers
    radius, y, ny, (r, g, b) = disc_spec
    center_idx = len(verts)
    verts.append([0.0, y, 0.0])
    normals.append([0.0, ny, 0.0])
    colors.append([r, g, b, 1.0])
    uvs.append([0.5, 0.5])

    start_idx = len(verts)
    for i in range(segments):
        theta = 2.0 * math.pi * i / float(segments)
        ct, st = math.cos(theta), math.sin(theta)
        verts.append([radius * ct, y, radius * st])
        normals.append([0.0, ny, 0.0])
        colors.append([r, g, b, 1.0])
        uvs.append([0.5 + 0.5 * ct, 0.5 + 0.5 * st])

    for i in range(segments):
        ni = (i + 1) % segments
        indices.extend([center_idx, start_idx + ni, start_idx + i] if flip_winding else [center_idx, start_idx + i, start_idx + ni])
        wire_indices.extend([start_idx + i, start_idx + ni])


class _GL3DPrimitiveMixin:
    """Classmethod factories generating illuminated procedural `GL3DMesh` solids."""

    @classmethod
    def cube(
        cls,
        size: float = 120.0,
        color: Tuple[int, int, int] = (0, 229, 255),
        material: Optional[GL3DMaterial] = None,
        **kwargs,
    ) -> "GL3DMesh":
        """Constructs an illuminated 3D cube with independent per-face normals."""
        h = float(size) * 0.5
        r, g, b = [c / 255.0 for c in color[:3]]
        raw_faces = [
            ([-h, -h,  h], [ h, -h,  h], [ h,  h,  h], [-h,  h,  h], [0, 0, 1]),
            ([ h, -h, -h], [-h, -h, -h], [-h,  h, -h], [ h,  h, -h], [0, 0, -1]),
            ([-h,  h,  h], [ h,  h,  h], [ h,  h, -h], [-h,  h, -h], [0, 1, 0]),
            ([-h, -h, -h], [ h, -h, -h], [ h, -h,  h], [-h, -h,  h], [0, -1, 0]),
            ([ h, -h,  h], [ h, -h, -h], [ h,  h, -h], [ h,  h,  h], [1, 0, 0]),
            ([-h, -h, -h], [-h, -h,  h], [-h,  h,  h], [-h,  h, -h], [-1, 0, 0]),
        ]
        verts, normals, colors, uvs, indices, wire_indices = [], [], [], [], [], []
        face_uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        for vert_idx, (p0, p1, p2, p3, n) in enumerate(raw_faces):
            vi = vert_idx * 4
            verts.extend([p0, p1, p2, p3])
            normals.extend([n, n, n, n])
            colors.extend([[r, g, b, 1.0]] * 4)
            uvs.extend(face_uvs)
            indices.extend([vi, vi + 1, vi + 2, vi, vi + 2, vi + 3])
            wire_indices.extend([vi, vi + 1, vi + 1, vi + 2, vi + 2, vi + 3, vi + 3, vi])
        return cls(
            np.array(verts, "f4"), np.array(normals, "f4"), np.array(colors, "f4"),
            np.array(indices, "u4"), np.array(wire_indices, "u4"), uvs=np.array(uvs, "f4"),
            material=material or GL3DMaterial.neon(color), **kwargs,
        )

    @classmethod
    def sphere(
        cls,
        radius: float = 100.0,
        lat_div: int = 24,
        lon_div: int = 36,
        color: Tuple[int, int, int] = (0, 245, 160),
        material: Optional[GL3DMaterial] = None,
        **kwargs,
    ) -> "GL3DMesh":
        """Constructs a smooth UV sphere with analytic per-vertex normals and seam-free UVs."""
        r, g, b = [c / 255.0 for c in color[:3]]
        verts, normals, colors, uvs, indices, wire_indices = [], [], [], [], [], []
        cols = lon_div + 1
        for i in range(lat_div + 1):
            v_uv = 1.0 - (i / float(lat_div))
            theta = math.pi * (-0.5 + i / float(lat_div))
            cos_t, sin_t = math.cos(theta), math.sin(theta)
            for j in range(lon_div + 1):
                phi = 2.0 * math.pi * (j % lon_div) / float(lon_div)
                nx, ny, nz = cos_t * math.cos(phi), sin_t, cos_t * math.sin(phi)
                verts.append([radius * nx, radius * ny, radius * nz])
                normals.append([nx, ny, nz])
                colors.append([r, g, b, 1.0])
                uvs.append([j / float(lon_div), v_uv])
        for i in range(lat_div):
            for j in range(lon_div):
                a, b_i, c, d = i * cols + j, i * cols + (j + 1), (i + 1) * cols + (j + 1), (i + 1) * cols + j
                indices.extend([a, b_i, c, a, c, d])
                wire_indices.extend([a, b_i, a, d])
        return cls(
            np.array(verts, "f4"), np.array(normals, "f4"), np.array(colors, "f4"),
            np.array(indices, "u4"), np.array(wire_indices, "u4"), uvs=np.array(uvs, "f4"),
            material=material or GL3DMaterial.neon(color), **kwargs,
        )

    @classmethod
    def torus(
        cls,
        R: float = 110.0,
        r: float = 38.0,
        major_div: int = 32,
        minor_div: int = 20,
        color: Tuple[int, int, int] = (255, 90, 160),
        material: Optional[GL3DMaterial] = None,
        **kwargs,
    ) -> "GL3DMesh":
        """Constructs an illuminated 3D torus with smooth donut curvature and seam-free UVs."""
        cr, cg, cb = [c / 255.0 for c in color[:3]]
        verts, normals, colors, uvs, indices, wire_indices = [], [], [], [], [], []
        cols = minor_div + 1
        for i in range(major_div + 1):
            theta = 2.0 * math.pi * (i % major_div) / float(major_div)
            cos_t, sin_t = math.cos(theta), math.sin(theta)
            for j in range(minor_div + 1):
                phi = 2.0 * math.pi * (j % minor_div) / float(minor_div)
                cos_p, sin_p = math.cos(phi), math.sin(phi)
                verts.append([(R + r * cos_p) * cos_t, (R + r * cos_p) * sin_t, r * sin_p])
                normals.append([cos_p * cos_t, cos_p * sin_t, sin_p])
                colors.append([cr, cg, cb, 1.0])
                uvs.append([i / float(major_div), j / float(minor_div)])
        for i in range(major_div):
            for j in range(minor_div):
                a, b_i, c, d = i * cols + j, i * cols + (j + 1), (i + 1) * cols + (j + 1), (i + 1) * cols + j
                indices.extend([a, b_i, c, a, c, d])
                wire_indices.extend([a, b_i, a, d])
        return cls(
            np.array(verts, "f4"), np.array(normals, "f4"), np.array(colors, "f4"),
            np.array(indices, "u4"), np.array(wire_indices, "u4"), uvs=np.array(uvs, "f4"),
            material=material or GL3DMaterial.neon(color), **kwargs,
        )

    @classmethod
    def cylinder(
        cls,
        radius: float = 60.0,
        height: float = 140.0,
        segments: int = 32,
        color: Tuple[int, int, int] = (0, 200, 255),
        material: Optional[GL3DMaterial] = None,
        **kwargs,
    ) -> "GL3DMesh":
        """Constructs an illuminated 3D cylinder with top/bottom end caps, outward side normals, and UVs."""
        rgb = tuple(c / 255.0 for c in color[:3])
        r, g, b = rgb
        h2 = float(height) * 0.5
        verts, normals, colors, uvs, indices, wire_indices = [], [], [], [], [], []
        for i in range(segments + 1):
            u_uv = i / float(segments)
            theta = 2.0 * math.pi * (i % segments) / float(segments)
            ct, st = math.cos(theta), math.sin(theta)
            for y_pos, v_uv in ((h2, 1.0), (-h2, 0.0)):
                verts.append([radius * ct, y_pos, radius * st])
                normals.append([ct, 0.0, st])
                colors.append([r, g, b, 1.0])
                uvs.append([u_uv, v_uv])
        for i in range(segments):
            i0, i1, i2, i3 = i * 2, i * 2 + 1, (i + 1) * 2, (i + 1) * 2 + 1
            indices.extend([i0, i1, i2, i2, i1, i3])
            wire_indices.extend([i0, i2, i1, i3])

        bufs = (verts, normals, colors, uvs, indices, wire_indices)
        _append_disc_cap(bufs, (radius, h2, 1.0, rgb), segments, flip_winding=True)
        _append_disc_cap(bufs, (radius, -h2, -1.0, rgb), segments, flip_winding=False)
        return cls(
            np.array(verts, "f4"), np.array(normals, "f4"), np.array(colors, "f4"),
            np.array(indices, "u4"), np.array(wire_indices, "u4"), uvs=np.array(uvs, "f4"),
            material=material or GL3DMaterial.neon(color), **kwargs,
        )

    @classmethod
    def cone(
        cls,
        radius: float = 60.0,
        height: float = 140.0,
        segments: int = 32,
        color: Tuple[int, int, int] = (255, 120, 50),
        material: Optional[GL3DMaterial] = None,
        **kwargs,
    ) -> "GL3DMesh":
        """Constructs an illuminated 3D cone with circular base, sharp apex, and UVs."""
        rgb = tuple(c / 255.0 for c in color[:3])
        r, g, b = rgb
        h2 = float(height) * 0.5
        slope = radius / float(max(1e-5, height))
        n_len = math.hypot(1.0, slope)
        ny, nr = slope / n_len, 1.0 / n_len
        verts, normals, colors, uvs, indices, wire_indices = [], [], [], [], [], []
        _append_disc_cap((verts, normals, colors, uvs, indices, wire_indices), (radius, -h2, -1.0, rgb), segments, flip_winding=False)

        apex = [0.0, h2, 0.0]
        for i in range(segments):
            t0 = 2.0 * math.pi * i / float(segments)
            t1 = 2.0 * math.pi * (i + 1) / float(segments)
            tm = (t0 + t1) * 0.5
            n_face = [nr * math.cos(tm), ny, nr * math.sin(tm)]
            u0, u1 = i / float(segments), (i + 1) / float(segments)
            idx = len(verts)
            verts.extend([apex, [radius * math.cos(t0), -h2, radius * math.sin(t0)], [radius * math.cos(t1), -h2, radius * math.sin(t1)]])
            normals.extend([n_face, n_face, n_face])
            colors.extend([[r, g, b, 1.0]] * 3)
            uvs.extend([[(u0 + u1) * 0.5, 1.0], [u0, 0.0], [u1, 0.0]])
            indices.extend([idx, idx + 1, idx + 2])
            wire_indices.extend([idx, idx + 1, idx + 1, idx + 2, idx + 2, idx])
        return cls(
            np.array(verts, "f4"), np.array(normals, "f4"), np.array(colors, "f4"),
            np.array(indices, "u4"), np.array(wire_indices, "u4"), uvs=np.array(uvs, "f4"),
            material=material or GL3DMaterial.neon(color), **kwargs,
        )

    @classmethod
    def parametric_surface(
        cls,
        func_xy: Callable[[float, float], float],
        x_range: Tuple[float, float] = (-2.0, 2.0),
        y_range: Tuple[float, float] = (-2.0, 2.0),
        div_x: int = 36,
        div_y: int = 36,
        scale: Tuple[float, float, float] = (80.0, 80.0, 45.0),
        colormap: Optional[Callable[[float], Tuple[float, float, float]]] = None,
        material: Optional[GL3DMaterial] = None,
        **kwargs,
    ) -> "GL3DMesh":
        """Constructs an illuminated 3D parametric surface z = f(x, y) with finite-difference normals."""
        x0, x1 = x_range
        y0, y1 = y_range
        sx, sy, sz = scale
        xs, ys = np.linspace(x0, x1, div_x + 1), np.linspace(y0, y1, div_y + 1)
        grid_z = np.array([[float(func_xy(x, y)) for x in xs] for y in ys], dtype=np.float32)
        z_min, z_span = float(np.min(grid_z)), max(1e-5, float(np.max(grid_z)) - float(np.min(grid_z)))
        dx_step, dy_step = (x1 - x0) / div_x, (y1 - y0) / div_y

        verts, normals, colors, uvs, indices, wire_indices = [], [], [], [], [], []
        for iy, y in enumerate(ys):
            for ix, x in enumerate(xs):
                z = grid_z[iy, ix]
                verts.append([x * sx, y * sy, z * sz])
                uvs.append([ix / float(div_x), iy / float(div_y)])
                dz_dx = (grid_z[iy, min(div_x, ix + 1)] - grid_z[iy, max(0, ix - 1)]) / (2.0 * dx_step if 0 < ix < div_x else dx_step)
                dz_dy = (grid_z[min(div_y, iy + 1), ix] - grid_z[max(0, iy - 1), ix]) / (2.0 * dy_step if 0 < iy < div_y else dy_step)
                n_un = np.array([-dz_dx * sz / sx, -dz_dy * sz / sy, 1.0], dtype=np.float32)
                normals.append((n_un / max(1e-7, float(np.linalg.norm(n_un)))).tolist())
                t = (z - z_min) / z_span
                c_rgb = colormap(t) if colormap else (0.1 + 0.9 * t, 0.9 - 0.6 * t, 1.0 - 0.3 * t)
                colors.append([c_rgb[0], c_rgb[1], c_rgb[2], 1.0])

        for iy in range(div_y):
            for ix in range(div_x):
                p0, p1 = iy * (div_x + 1) + ix, iy * (div_x + 1) + (ix + 1)
                p2, p3 = (iy + 1) * (div_x + 1) + (ix + 1), (iy + 1) * (div_x + 1) + ix
                indices.extend([p0, p1, p2, p0, p2, p3])
                wire_indices.extend([p0, p1, p0, p3])

        mat = material or GL3DMaterial(
            ambient=0.3, specular_strength=0.7, shininess=36.0,
            show_faces=True, show_wireframe=True, wire_color=(0.9, 0.9, 1.0, 0.45),
        )
        return cls(
            np.array(verts, "f4"), np.array(normals, "f4"), np.array(colors, "f4"),
            np.array(indices, "u4"), np.array(wire_indices, "u4"), uvs=np.array(uvs, "f4"),
            material=mat, **kwargs,
        )


__all__ = ["_append_disc_cap", "_GL3DPrimitiveMixin"]
