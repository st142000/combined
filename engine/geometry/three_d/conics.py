"""
Engine 3D Geometry: Conics and Ruled Solids of Revolution
Ruled 3D solids of revolution — Cylinder, Cone, and Frustum — featuring smooth
lateral normals, concentric polar end-cap discs, and UV rim/generator grids.
"""

import math
from typing import Tuple, List

from .base import _Shape3DBase
from ._helpers import (
    _ensure_outward_faces,
    _build_tube_cylinder,
    _build_tube_sphere,
    _build_tube_ring,
    _append_polar_cap,
    _append_polar_cap_edges,
    _assign_cap_config,
)


class Cylinder3D(_Shape3DBase):
    """
    Animated 3D cylinder.

    Mathematical parameters
    ─────────────────────────
    radius  : Base circle radius (logical px).
    height  : Cylinder height (logical px).
    div     : Circular subdivision count.

    Derived properties
    ───────────────────
    volume, lateral_area, base_area, total_surface_area.
    """

    def __init__(self, radius: float = 100.0, height: float = 240.0, div: int = 48, height_div: int = 16, **opts):
        """Initialize instance state."""
        self.radius = float(radius)
        self.height = float(height)
        self.div = div
        self.height_div = height_div
        self.show_caps = bool(opts.pop("show_caps", True))
        self.show_cap_grid = bool(opts.pop("show_cap_grid", True))

        h_step = height / max(1, height_div)
        default_rings = max(3, int(round(radius / h_step))) if h_step > 0 else 6
        _assign_cap_config(self, opts, default_rings)
        self.show_equator = bool(opts.pop("show_equator", False))
        self.equator_color = opts.pop("equator_color", (255, 220, 60))
        opts.setdefault("sharp_corners", False)
        opts.setdefault("stroke_width", 1.2)
        super().__init__(**opts)

    def _build_geometry(self):
        """
        Builds a 3D cylinder with smooth radial normals, concentric polar end-cap discs,
        strictly outward CCW face winding, and closed circular UV rims & generators.
        """
        verts, faces, edges, normals = [], [], [], []
        h, r, d = self.height / 2.0, float(self.radius), max(6, int(self.div))
        h_div = max(1, int(self.height_div))
        cap_rings = max(1, int(self.cap_rings))

        for k in range(h_div + 1):
            ring_y = -h + (k / h_div) * (2.0 * h)
            for i in range(d):
                ang = 2.0 * math.pi * i / d
                cos_a, sin_a = math.cos(ang), math.sin(ang)
                verts.append((r * cos_a, ring_y, r * sin_a))
                normals.append((cos_a, 0.0, sin_a))

        is_grid_active = self.show_grid and self.show_wireframe
        lat_s = max(1, self.lat_step or self.grid_step or 1)
        lon_s = max(1, self.lon_step or self.grid_step or 1)
        cap_s = max(1, self.cap_step or lat_s)
        show_cap_grid = self.show_cap_grid

        for k in range(h_div):
            for i in range(d):
                ni = (i + 1) % d
                faces.append([k * d + i, (k + 1) * d + i, (k + 1) * d + ni, k * d + ni])

        if self.show_caps:
            bc_idx, bot_rings = _append_polar_cap(verts, normals, faces, -h, r, d, cap_rings, -1.0, flip_winding=False)
            tc_idx, top_rings = _append_polar_cap(verts, normals, faces, h, r, d, cap_rings, 1.0, flip_winding=True)

        faces = _ensure_outward_faces(verts, faces)
        spoke_s = max(1, int(self.cap_spoke_step)) if self.cap_spoke_step is not None else lon_s

        if is_grid_active:
            eq_k = h_div // 2
            show_eq = self.show_equator
            for k in range(h_div + 1):
                if (k % lat_s == 0) or (k == h_div) or (show_eq and k == eq_k):
                    for i in range(d):
                        edges.append((k * d + i, k * d + ((i + 1) % d)))
            for i in range(0, d, lon_s):
                for k in range(h_div):
                    edges.append((k * d + i, (k + 1) * d + i))
            if self.show_caps and show_cap_grid:
                _append_polar_cap_edges(edges, bc_idx, bot_rings, d, cap_rings, cap_s, spoke_s)
                _append_polar_cap_edges(edges, tc_idx, top_rings, d, cap_rings, cap_s, spoke_s)

        return verts, faces, edges, normals

    @property
    def volume(self) -> float:
        """Returns cylinder volume ``pi * r**2 * height``."""
        return math.pi * self.radius**2 * self.height

    @property
    def lateral_area(self) -> float:
        """Lateral area."""
        return 2 * math.pi * self.radius * self.height

    @property
    def base_area(self) -> float:
        """Base area."""
        return math.pi * self.radius**2

    @property
    def total_surface_area(self) -> float:
        """Total surface area."""
        return self.lateral_area + 2 * self.base_area

    @property
    def surface_area(self) -> float:
        """Surface area."""
        return self.total_surface_area

    @property
    def circumference(self) -> float:
        """Circumference."""
        return 2 * math.pi * self.radius


class Cone3D(_Shape3DBase):
    """
    Animated 3D cone.

    Mathematical parameters
    ─────────────────────────
    radius  : Base circle radius (logical px).
    height  : Cone height (apex above base, logical px).
    div     : Base circle subdivision count.

    Derived properties
    ───────────────────
    slant_height, volume, lateral_area, base_area, total_surface_area.
    """

    def __init__(self, radius: float = 120.0, height: float = 220.0, div: int = 48, height_div: int = 16, **opts):
        """Initialize instance state."""
        self.radius = float(radius)
        self.height = float(height)
        self.div = div
        self.height_div = height_div
        self.show_caps = bool(opts.pop("show_caps", True))
        self.show_cap_grid = bool(opts.pop("show_cap_grid", True))

        h_step = height / max(1, height_div)
        default_rings = max(3, int(round(radius / h_step))) if h_step > 0 else 6
        _assign_cap_config(self, opts, default_rings)
        opts.setdefault("sharp_corners", False)
        super().__init__(**opts)

    def _build_geometry(self):
        """
        Builds a 3D cone with continuous conical unit normals, singular apex convergence,
        concentric polar base cap topology, and closed circular UV rings & generators.
        """
        verts, faces, edges, normals = [], [], [], []
        r, d = float(self.radius), max(6, int(self.div))
        h = float(self.height)
        h_div = max(1, int(self.height_div))
        cap_rings = max(1, int(self.cap_rings))
        h2 = h / 2.0
        slant = math.hypot(r, h)
        nr = h / slant if slant > 1e-6 else 1.0
        ny = r / slant if slant > 1e-6 else 0.0

        for k in range(h_div):
            u = k / h_div
            curr_r = r * (1.0 - u)
            y = -h2 + u * h
            for i in range(d):
                ang = 2.0 * math.pi * i / d
                cos_a, sin_a = math.cos(ang), math.sin(ang)
                verts.append((curr_r * cos_a, y, curr_r * sin_a))
                normals.append((nr * cos_a, ny, nr * sin_a))

        apex = len(verts)
        verts.append((0.0, h2, 0.0))
        normals.append((0.0, 1.0, 0.0))

        for k in range(h_div - 1):
            for i in range(d):
                ni = (i + 1) % d
                faces.append([k * d + i, (k + 1) * d + i, (k + 1) * d + ni, k * d + ni])

        top_k = h_div - 1
        for i in range(d):
            ni = (i + 1) % d
            faces.append([top_k * d + i, apex, top_k * d + ni])

        bc_idx, bot_rings = (None, None)
        if self.show_caps:
            bc_idx, bot_rings = _append_polar_cap(verts, normals, faces, -h2, r, d, cap_rings, -1.0, flip_winding=False)

        faces = _ensure_outward_faces(verts, faces)

        if self.show_grid and self.show_wireframe:
            self._append_cone_grid_edges(edges, d, h_div, apex, bc_idx, bot_rings, cap_rings)

        return verts, faces, edges, normals

    def _append_cone_grid_edges(self, edges, d: int, h_div: int, apex: int, bc_idx, bot_rings, cap_rings: int) -> None:
        """Appends latitude/longitude wireframe edges and optional polar cap grid lines."""
        lat_s = max(1, self.lat_step or self.grid_step or 1)
        lon_s = max(1, self.lon_step or self.grid_step or 1)
        cap_s = max(1, self.cap_step or lat_s)
        spoke_s = max(1, int(self.cap_spoke_step)) if self.cap_spoke_step is not None else lon_s
        for k in range(h_div):
            if k % lat_s == 0:
                for i in range(d):
                    edges.append((k * d + i, k * d + ((i + 1) % d)))
        for i in range(0, d, lon_s):
            for k in range(h_div - 1):
                edges.append((k * d + i, (k + 1) * d + i))
            edges.append(((h_div - 1) * d + i, apex))
        if self.show_caps and self.show_cap_grid and bc_idx is not None:
            _append_polar_cap_edges(edges, bc_idx, bot_rings, d, cap_rings, cap_s, spoke_s)

    def _build_wireframe_tubes(self, radius: float) -> Tuple[List, List, List]:
        """Builds circular base tube rim, apex spherical ball joint, and 4 cardinal lateral tubes."""
        if not (self.show_grid and self.show_wireframe):
            return [], [], []

        all_verts, all_normals, all_indices = [], [], []
        r = self.radius
        h2 = self.height / 2.0
        apex = (0.0, h2, 0.0)

        v, n, idx = _build_tube_ring((0.0, -h2, 0.0), (0.0, 1.0, 0.0), r, radius, circle_div=64, tube_div=12, base_offset=len(all_verts))
        all_verts.extend(v); all_normals.extend(n); all_indices.extend(idx)

        v, n, idx = _build_tube_sphere(apex, radius, divs=12, lat_divs=8, base_offset=len(all_verts))
        all_verts.extend(v); all_normals.extend(n); all_indices.extend(idx)

        for k in range(4):
            ang = 2.0 * math.pi * k / 4.0
            p_base = (r * math.cos(ang), -h2, r * math.sin(ang))
            v, n, idx = _build_tube_cylinder(p_base, apex, radius, divs=12, base_offset=len(all_verts))
            all_verts.extend(v); all_normals.extend(n); all_indices.extend(idx)
            v_s, n_s, idx_s = _build_tube_sphere(p_base, radius, divs=12, lat_divs=8, base_offset=len(all_verts))
            all_verts.extend(v_s); all_normals.extend(n_s); all_indices.extend(idx_s)

        return all_verts, all_normals, all_indices

    @property
    def slant_height(self) -> float:
        """Slant height."""
        return math.hypot(self.radius, self.height)

    @property
    def volume(self) -> float:
        """Returns cone volume ``(1/3) * pi * r**2 * height``."""
        return (1 / 3) * math.pi * self.radius**2 * self.height

    @property
    def lateral_area(self) -> float:
        """Lateral area."""
        return math.pi * self.radius * self.slant_height

    @property
    def base_area(self) -> float:
        """Base area."""
        return math.pi * self.radius**2

    @property
    def total_surface_area(self) -> float:
        """Total surface area."""
        return self.lateral_area + self.base_area

    @property
    def surface_area(self) -> float:
        """Surface area."""
        return self.total_surface_area


class Frustum3D(_Shape3DBase):
    """
    Animated frustum (truncated cone).

    Mathematical parameters
    ─────────────────────────
    r_bottom : Base (bottom) circle radius.
    r_top    : Top circle radius (0 = normal cone).
    height   : Height of the frustum.
    div      : Circular subdivision count.

    Derived properties
    ───────────────────
    slant_height, volume, lateral_area, total_surface_area.
    """

    def __init__(self, r_bottom: float = 140.0, r_top: float = 70.0, height: float = 200.0, div: int = 32, height_div: int = 12, **opts):
        """Initialize instance state."""
        self.r_bottom, self.r_top, self.height = float(r_bottom), float(r_top), float(height)
        self.div = div
        self.height_div = height_div
        self.show_caps = bool(opts.pop("show_caps", True))
        self.show_cap_grid = bool(opts.pop("show_cap_grid", True))
        _assign_cap_config(self, opts, max(3, int(round(self.height_div / 2.0))))
        opts.setdefault("sharp_corners", False)
        super().__init__(**opts)

    def _build_geometry(self):
        """Internal helper to build geometry."""
        verts, faces, edges, normals = [], [], [], []
        rb, rt, h, d = self.r_bottom, self.r_top, self.height, self.div
        h_div = max(1, int(self.height_div))
        cap_rings = max(1, int(self.cap_rings))
        dr = rb - rt
        slant = math.hypot(dr, h)
        nr = h / slant if slant > 1e-6 else 1.0
        ny = dr / slant if slant > 1e-6 else 0.0
        h2 = h / 2.0

        for k in range(h_div + 1):
            u = k / h_div
            curr_r = rb + u * (rt - rb)
            y = -h2 + u * h
            for i in range(d):
                ang = 2 * math.pi * i / d
                cos_a, sin_a = math.cos(ang), math.sin(ang)
                verts.append((curr_r * cos_a, y, curr_r * sin_a))
                normals.append((nr * cos_a, ny, nr * sin_a))

        is_grid_active = self.show_grid and self.show_wireframe
        lat_s = max(1, self.lat_step or self.grid_step or 1)
        lon_s = max(1, self.lon_step or self.grid_step or 1)
        cap_s = max(1, self.cap_step or lat_s)
        show_cap_grid = self.show_cap_grid

        for k in range(h_div):
            for i in range(d):
                ni = (i + 1) % d
                a, b = k * d + i, k * d + ni
                c, d_idx = (k + 1) * d + ni, (k + 1) * d + i
                faces.append([a, d_idx, c, b])
                if is_grid_active:
                    if k % lat_s == 0:
                        edges.append((a, b))
                    if k == h_div - 1 and (k + 1) % lat_s == 0:
                        edges.append((d_idx, c))
                    if i % lon_s == 0:
                        edges.append((a, d_idx))

        if self.show_caps:
            bc_idx, bot_rings = _append_polar_cap(verts, normals, faces, -h2, rb, d, cap_rings, -1.0, flip_winding=False)
            tc_idx, top_rings = _append_polar_cap(verts, normals, faces, h2, rt, d, cap_rings, 1.0, flip_winding=True)
            if is_grid_active and show_cap_grid:
                spoke_s = max(1, self.cap_spoke_step or lon_s)
                _append_polar_cap_edges(edges, bc_idx, bot_rings, d, cap_rings, cap_s, spoke_s)
                _append_polar_cap_edges(edges, tc_idx, top_rings, d, cap_rings, cap_s, spoke_s)

        faces = _ensure_outward_faces(verts, faces)
        return verts, faces, edges, normals

    def _build_wireframe_tubes(self, radius: float) -> Tuple[List, List, List]:
        """Builds top/bottom circular tube rims and 4 lateral profile tubes."""
        if not (self.show_grid and self.show_wireframe):
            return [], [], []

        all_verts, all_normals, all_indices = [], [], []
        rb, rt, h2 = self.r_bottom, self.r_top, self.height / 2.0

        for y_rim, rad in ((-h2, rb), (h2, rt)):
            v, n, idx = _build_tube_ring((0.0, y_rim, 0.0), (0.0, 1.0, 0.0), rad, radius, circle_div=64, tube_div=12, base_offset=len(all_verts))
            all_verts.extend(v); all_normals.extend(n); all_indices.extend(idx)

        for k in range(4):
            ang = 2.0 * math.pi * k / 4.0
            p_b = (rb * math.cos(ang), -h2, rb * math.sin(ang))
            p_t = (rt * math.cos(ang), h2, rt * math.sin(ang))
            v, n, idx = _build_tube_cylinder(p_b, p_t, radius, divs=12, base_offset=len(all_verts))
            all_verts.extend(v); all_normals.extend(n); all_indices.extend(idx)
        return all_verts, all_normals, all_indices

    @property
    def slant_height(self) -> float:
        """Slant height."""
        return math.hypot(self.r_bottom - self.r_top, self.height)

    @property
    def volume(self) -> float:
        """Returns frustum volume ``(pi * h / 3) * (r_b**2 + r_b * r_t + r_t**2)``."""
        rb, rt, h = self.r_bottom, self.r_top, self.height
        return (math.pi * h / 3.0) * (rb * rb + rb * rt + rt * rt)

    @property
    def lateral_area(self) -> float:
        """Lateral area."""
        return math.pi * (self.r_bottom + self.r_top) * self.slant_height

    @property
    def total_surface_area(self) -> float:
        """Total surface area."""
        return self.lateral_area + math.pi * (self.r_bottom ** 2 + self.r_top ** 2)

    @property
    def surface_area(self) -> float:
        """Surface area."""
        return self.total_surface_area


__all__ = [
    "Cylinder3D",
    "Cone3D",
    "Frustum3D",
]
