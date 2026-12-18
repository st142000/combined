"""
3D Procedural Wireframes and Auto-Rotation Wrappers
Provides `Wireframe` primitive factories and `RotatingObject`.
"""

import math
from typing import Dict, List, Optional

import numpy as np

from engine.core.surface import Surface
from engine.nodes import Node
from .base import _ensure_outward_faces
from .gl_mesh import GL3DMesh
from .mesh import Mesh3D


class Wireframe:
    """
    Static factory methods returning Mesh3D instances for common 3D primitives
    with analytical surface normals, proper triangulation, and wireframe edges.
    All sizes in logical px.
    """

    @staticmethod
    def cube(size=200, **kwargs):
        """Builds wireframe vertices, faces, edges, and normals for a cube."""
        h = size / 2
        verts = [
            (-h, -h, -h), (h, -h, -h), (h, h, -h), (-h, h, -h),
            (-h, -h, h), (h, -h, h), (h, h, h), (-h, h, h),
        ]
        faces = [
            [0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4],
            [2, 3, 7, 6], [0, 3, 7, 4], [1, 2, 6, 5],
        ]
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        faces = _ensure_outward_faces(verts, faces)
        return Mesh3D(verts=verts, faces=faces, edges=edges, shading="flat", **kwargs)

    @staticmethod
    def sphere(radius=120, lat_div=16, lon_div=24, **kwargs):
        """Builds wireframe vertices, faces, edges, and normals for a sphere."""
        lat_div = kwargs.pop("lats", lat_div)
        lon_div = kwargs.pop("longs", lon_div)
        verts, faces, edges, normals = [], [], [], []
        for i in range(lat_div + 1):
            lat = math.pi * (-0.5 + i / lat_div)
            for j in range(lon_div):
                lon = 2 * math.pi * j / lon_div
                nx = math.cos(lat) * math.cos(lon)
                ny = math.sin(lat)
                nz = math.cos(lat) * math.sin(lon)
                verts.append((radius * nx, radius * ny, radius * nz))
                normals.append([nx, ny, nz])

        for i in range(lat_div):
            for j in range(lon_div):
                a = i * lon_div + j
                b = i * lon_div + (j + 1) % lon_div
                c = (i + 1) * lon_div + (j + 1) % lon_div
                d = (i + 1) * lon_div + j
                faces.append([a, b, c, d])
                edges.extend([(a, b), (a, d)])

        faces = _ensure_outward_faces(verts, faces)
        return Mesh3D(verts=verts, faces=faces, edges=edges, _vertex_normals=normals, shading="smooth", **kwargs)

    @staticmethod
    def _icosphere_midpoint(verts: List, midpoint_cache: Dict, i1: int, i2: int, radius: float) -> int:
        """Internal helper to icosphere midpoint."""
        key = (min(i1, i2), max(i1, i2))
        if key in midpoint_cache:
            return midpoint_cache[key]
        mid = (np.array(verts[i1]) + np.array(verts[i2])) * 0.5
        mid = mid / np.linalg.norm(mid) * radius
        idx = len(verts)
        verts.append(mid.tolist())
        midpoint_cache[key] = idx
        return idx

    @staticmethod
    def icosphere(radius=120, subdivisions=2, **kwargs):
        """Constructs a regular geodesic icosphere with seamless analytical curvature."""
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        base_verts = [
            (-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0),
            (0, -1, phi), (0, 1, phi), (0, -1, -phi), (0, 1, -phi),
            (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1),
        ]
        verts = [list(np.array(v, dtype=np.float64) / np.linalg.norm(v) * radius) for v in base_verts]
        faces = [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ]
        midpoint_cache = {}
        for _ in range(subdivisions):
            new_faces = []
            for v1, v2, v3 in faces:
                a = Wireframe._icosphere_midpoint(verts, midpoint_cache, v1, v2, radius)
                b = Wireframe._icosphere_midpoint(verts, midpoint_cache, v2, v3, radius)
                c = Wireframe._icosphere_midpoint(verts, midpoint_cache, v3, v1, radius)
                new_faces.extend([[v1, a, c], [v2, b, a], [v3, c, b], [a, b, c]])
            faces = new_faces

        normals = [[v[0] / radius, v[1] / radius, v[2] / radius] for v in verts]
        edges = {(min(f[k], f[(k + 1) % len(f)]), max(f[k], f[(k + 1) % len(f)])) for f in faces for k in range(len(f))}
        return Mesh3D(verts=verts, faces=faces, edges=list(edges), _vertex_normals=normals, shading="smooth", **kwargs)

    @staticmethod
    def cylinder(radius=80, height=200, div=24, **kwargs):
        """Cylinder."""
        verts, faces, edges, normals = [], [], [], []
        h = height / 2.0
        for ring_y in (-h, h):
            for i in range(div):
                angle = 2.0 * math.pi * i / div
                ca, sa = math.cos(angle), math.sin(angle)
                verts.append((radius * ca, ring_y, radius * sa))
                normals.append([ca, 0.0, sa])
        for i in range(div):
            b1, b2, t1, t2 = i, (i + 1) % div, div + i, div + (i + 1) % div
            faces.append([b1, b2, t2, t1])
            edges.extend([(b1, b2), (t1, t2), (b1, t1)])
        b_center = len(verts)
        verts.append((0, -h, 0))
        normals.append([0.0, -1.0, 0.0])
        t_center = len(verts)
        verts.append((0, h, 0))
        normals.append([0.0, 1.0, 0.0])
        for i in range(div):
            faces.append([b_center, i, (i + 1) % div])
            faces.append([t_center, div + (i + 1) % div, div + i])
        faces = _ensure_outward_faces(verts, faces)
        return Mesh3D(verts=verts, faces=faces, edges=edges, _vertex_normals=normals, shading="smooth", **kwargs)

    @staticmethod
    def cone(radius=100, height=240, div=24, **kwargs):
        """Builds wireframe vertices, faces, edges, and normals for a cone."""
        verts, faces, edges, normals = [], [], [], []
        slant = math.sqrt(radius * radius + height * height)
        nr, ny = height / slant, radius / slant
        for i in range(div):
            angle = 2.0 * math.pi * i / div
            ca, sa = math.cos(angle), math.sin(angle)
            verts.append((radius * ca, 0.0, radius * sa))
            normals.append([ca * nr, ny, sa * nr])
        apex = len(verts)
        verts.append((0.0, float(height), 0.0))
        normals.append([0.0, 1.0, 0.0])
        b_center = len(verts)
        verts.append((0.0, 0.0, 0.0))
        normals.append([0.0, -1.0, 0.0])
        for i in range(div):
            ni = (i + 1) % div
            faces.extend([[i, ni, apex], [b_center, ni, i]])
            edges.extend([(i, ni), (i, apex)])
        faces = _ensure_outward_faces(verts, faces)
        return Mesh3D(verts=verts, faces=faces, edges=edges, _vertex_normals=normals, shading="smooth", **kwargs)

    @staticmethod
    def torus(R=140, r=50, major_div=32, minor_div=16, **kwargs):
        """Builds wireframe vertices, faces, edges, and normals for a torus."""
        verts, faces, edges, normals = [], [], [], []
        for i in range(major_div):
            theta = 2.0 * math.pi * i / major_div
            ct, st = math.cos(theta), math.sin(theta)
            for j in range(minor_div):
                phi = 2.0 * math.pi * j / minor_div
                cp, sp = math.cos(phi), math.sin(phi)
                verts.append(((R + r * cp) * ct, r * sp, (R + r * cp) * st))
                normals.append([cp * ct, sp, cp * st])
        for i in range(major_div):
            ni = (i + 1) % major_div
            for j in range(minor_div):
                nj = (j + 1) % minor_div
                a, b, c, d = i * minor_div + j, i * minor_div + nj, ni * minor_div + nj, ni * minor_div + j
                faces.append([a, b, c, d])
                edges.extend([(a, b), (a, d)])
        return Mesh3D(verts=verts, faces=faces, edges=edges, _vertex_normals=normals, shading="smooth", **kwargs)

    @staticmethod
    def plane(width=400, depth=400, div_w=8, div_d=8, **kwargs):
        """Builds wireframe vertices, faces, edges, and normals for a flat plane."""
        depth = kwargs.pop("height", depth)
        verts, faces, edges, normals = [], [], [], []
        for i in range(div_d + 1):
            for j in range(div_w + 1):
                verts.append((-width / 2 + j * width / div_w, 0.0, -depth / 2 + i * depth / div_d))
                normals.append([0.0, 1.0, 0.0])
        cols = div_w + 1
        for i in range(div_d):
            for j in range(div_w):
                a = i * cols + j
                faces.append([a, a + 1, (i + 1) * cols + j + 1, (i + 1) * cols + j])
                edges.extend([(a, a + 1), (a, (i + 1) * cols + j)])
        return Mesh3D(verts=verts, faces=faces, edges=edges, _vertex_normals=normals, shading="flat", **kwargs)

    @staticmethod
    def pyramid(base_size=150, height=200, **kwargs):
        """Constructs an illuminated 3D pyramid with square base."""
        base_size = kwargs.pop("base", base_size)
        h = base_size / 2.0
        verts = [(-h, 0.0, -h), (h, 0.0, -h), (h, 0.0, h), (-h, 0.0, h), (0.0, float(height), 0.0)]
        faces = [[0, 3, 2, 1], [0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]
        edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 4), (2, 4), (3, 4)]
        faces = _ensure_outward_faces(verts, faces)
        return Mesh3D(verts=verts, faces=faces, edges=edges, shading="flat", **kwargs)

    @staticmethod
    def prism(base_radius=100, height=200, sides=6, **kwargs):
        """Constructs a regular n-sided polygonal prism."""
        base_radius = kwargs.pop("radius", base_radius)
        h = height / 2.0
        verts, faces, edges = [], [], []
        for ring_y in (-h, h):
            for i in range(sides):
                ang = 2.0 * math.pi * i / sides
                verts.append((base_radius * math.cos(ang), ring_y, base_radius * math.sin(ang)))
        for i in range(sides):
            b1, b2, t1, t2 = i, (i + 1) % sides, sides + i, sides + (i + 1) % sides
            faces.append([b1, b2, t2, t1])
            edges.extend([(b1, b2), (t1, t2), (b1, t1)])
        faces.extend([list(range(sides)), [sides + i for i in reversed(range(sides))]])
        faces = _ensure_outward_faces(verts, faces)
        return Mesh3D(verts=verts, faces=faces, edges=edges, shading="flat", **kwargs)

    @staticmethod
    def arrow(length=150, shaft_radius=4, head_len=30, head_radius=12, div=16, **kwargs):
        """Constructs a sleek 3D vector arrow along +Z."""
        verts, faces, edges = [], [], []
        shaft_l = float(length) - float(head_len)
        for z in (0.0, shaft_l):
            for i in range(div):
                ang = 2.0 * math.pi * i / div
                verts.append((shaft_radius * math.cos(ang), shaft_radius * math.sin(ang), z))
        for i in range(div):
            b1, b2, t1, t2 = i, (i + 1) % div, div + i, div + (i + 1) % div
            faces.append([b1, b2, t2, t1])
            edges.extend([(b1, b2), (t1, t2), (b1, t1)])
        cone_base_start = len(verts)
        for i in range(div):
            ang = 2.0 * math.pi * i / div
            verts.append((head_radius * math.cos(ang), head_radius * math.sin(ang), shaft_l))
        apex = len(verts)
        verts.append((0.0, 0.0, float(length)))
        for i in range(div):
            ni = (i + 1) % div
            faces.append([cone_base_start + i, cone_base_start + ni, apex])
            edges.extend([(cone_base_start + i, cone_base_start + ni), (cone_base_start + i, apex)])
        return Mesh3D(verts=verts, faces=faces, edges=edges, shading="smooth", **kwargs)

    @staticmethod
    def car(size=40, **kwargs):
        """Builds a low-poly sedan wireframe."""
        L, W, H1, H2 = size * 0.8, size * 0.4, size * 0.2, size * 0.5
        verts = [
            (L, -H1, W), (L, -H1, -W), (-L, -H1, -W), (-L, -H1, W),
            (L, 0, W), (L, 0, -W), (-L, 0, -W), (-L, 0, W),
            (L * 0.3, H2, W * 0.8), (L * 0.3, H2, -W * 0.8),
            (-L * 0.5, H2, -W * 0.8), (-L * 0.5, H2, W * 0.8),
        ]
        faces = [
            [0, 1, 5, 4], [2, 3, 7, 6], [0, 4, 7, 3], [1, 2, 6, 5],
            [0, 3, 2, 1], [4, 5, 9, 8], [7, 6, 10, 11], [4, 8, 11, 7],
            [5, 6, 10, 9], [8, 9, 10, 11],
        ]
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
            (8, 9), (9, 10), (10, 11), (11, 8),
            (4, 8), (5, 9), (6, 10), (7, 11),
        ]
        faces = _ensure_outward_faces(verts, faces)
        return Mesh3D(verts=verts, faces=faces, edges=edges, shading="flat", **kwargs)


class RotatingObject(Node):
    """Wraps any Mesh3D or 3D object and auto-rotates it each update()."""

    def __init__(self, mesh=None, axis=(0, 1, 0), speed=45.0, cam=None, **kwargs):
        """Initialize instance state."""
        super().__init__(**kwargs)
        self.mesh = mesh
        self.axis = tuple(axis)
        self.speed = float(speed)
        self._angle = 0.0
        if cam is not None and mesh is not None:
            mesh.set_camera(cam)

    def set_camera(self, cam):
        """Set camera."""
        if self.mesh and hasattr(self.mesh, "set_camera"):
            self.mesh.set_camera(cam)
        return self

    def update(self, dt: float):
        """Advances continuous rotation angles by ``dt`` seconds."""
        super().update(dt)
        if self.mesh:
            self._angle += self.speed * dt
            if hasattr(self.mesh, "rotate"):
                self.mesh.rotate(self.axis, self.speed * dt)

    def to_gl_mesh(self) -> Optional[GL3DMesh]:
        """To gl mesh."""
        if self.mesh is None:
            return None
        if hasattr(self.mesh, "to_gl_mesh"):
            return self.mesh.to_gl_mesh()
        return GL3DMesh.from_mesh3d(self.mesh)

    def release(self):
        """Releases GPU buffer resources held by the wrapped mesh."""
        if self.mesh is not None and hasattr(self.mesh, "release"):
            self.mesh.release()

    def draw(self, surface: Surface, camera=None):
        """Renders the rotating wireframe mesh onto ``surface``."""
        if not self.visible or self.opacity <= 0 or self.mesh is None:
            return
        self.mesh.opacity = self.opacity
        self.mesh.draw(surface, camera)


__all__ = ["Wireframe", "RotatingObject"]
