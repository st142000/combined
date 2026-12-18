"""
Engine 3D Geometry: Quadrics (Sphere, Hemisphere, Capsule)
Continuous-curvature spherical and spherocylindrical 3D manifolds featuring
exact analytical normals, singular pole topology, and UV meridian/parallel grids.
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


class Sphere3D(_Shape3DBase):
    """
    Animated 3D sphere.

    Mathematical parameters
    ─────────────────────────
    radius   : Sphere radius in logical pixels.
    lat_div  : Number of latitude bands (resolution).
    lon_div  : Number of longitude segments (resolution).

    Derived properties
    ───────────────────
    volume, surface_area, circumference.

    Pedagogical features
    ─────────────────────
    show_equator   : Highlight the equatorial great-circle edge.
    equator_color  : RGB colour of the equator highlight.
    """

    def __init__(self, radius: float = 150.0, lat_div: int = 24, lon_div: int = 48, **opts):
        """Initialize instance state."""
        self.radius = radius
        self.lat_div = lat_div
        self.lon_div = lon_div
        self.show_equator = bool(opts.pop("show_equator", False))
        self.equator_color = opts.pop("equator_color", (255, 220, 60))
        opts.setdefault("sharp_corners", False)
        opts.setdefault("stroke_width", 1.2)
        super().__init__(**opts)

    @staticmethod
    def _ring_idx(ring_i: int, col_j: int, lon: int) -> int:
        """Internal helper to ring idx."""
        return 1 + (ring_i - 1) * lon + (col_j % lon)

    def _build_geometry(self):
        """
        Builds a mathematically exact quadric sphere with singular poles,
        analytical spherical normals, and smooth continuous UV grid lines.
        """
        verts, faces, edges, normals = [], [], [], []
        R = float(self.radius)
        lat = max(4, int(self.lat_div))
        lon = max(6, int(self.lon_div))

        verts.append((0.0, -R, 0.0))
        normals.append((0.0, -1.0, 0.0))

        for i in range(1, lat):
            phi = math.pi * (-0.5 + i / lat)
            cos_p, sin_p = math.cos(phi), math.sin(phi)
            y = R * sin_p
            for j in range(lon):
                theta = 2.0 * math.pi * j / lon
                nx = cos_p * math.cos(theta)
                nz = cos_p * math.sin(theta)
                verts.append((R * nx, y, R * nz))
                normals.append((nx, sin_p, nz))

        north_pole_idx = len(verts)
        verts.append((0.0, R, 0.0))
        normals.append((0.0, 1.0, 0.0))

        for j in range(lon):
            faces.append([0, self._ring_idx(1, j, lon), self._ring_idx(1, j + 1, lon)])

        for i in range(1, lat - 1):
            for j in range(lon):
                a = self._ring_idx(i, j, lon)
                b = self._ring_idx(i + 1, j, lon)
                c = self._ring_idx(i + 1, j + 1, lon)
                d = self._ring_idx(i, j + 1, lon)
                faces.append([a, b, c, d])

        for j in range(lon):
            p1 = self._ring_idx(lat - 1, j, lon)
            p2 = self._ring_idx(lat - 1, j + 1, lon)
            faces.append([north_pole_idx, p2, p1])

        faces = _ensure_outward_faces(verts, faces)

        if self.show_grid and self.show_wireframe:
            self._append_sphere_grid_edges(edges, lat, lon, north_pole_idx)

        return verts, faces, edges, normals

    def _append_sphere_grid_edges(self, edges, lat: int, lon: int, north_pole_idx: int) -> None:
        """Appends latitude and meridian grid edges for `Sphere3D`."""
        lat_s = max(1, self.lat_step or self.grid_step or 1)
        lon_s = max(1, self.lon_step or self.grid_step or 1)
        eq_i = lat // 2
        show_eq = self.show_equator

        for i in range(1, lat):
            if (i % lat_s == 0) or (show_eq and i == eq_i):
                for j in range(lon):
                    edges.append((self._ring_idx(i, j, lon), self._ring_idx(i, j + 1, lon)))

        for j in range(0, lon, lon_s):
            edges.append((0, self._ring_idx(1, j, lon)))
            for i in range(1, lat - 1):
                edges.append((self._ring_idx(i, j, lon), self._ring_idx(i + 1, j, lon)))
            edges.append((self._ring_idx(lat - 1, j, lon), north_pole_idx))

    @property
    def volume(self) -> float:
        """Returns sphere volume ``(4/3) * pi * r**3``."""
        return (4 / 3) * math.pi * self.radius**3

    @property
    def surface_area(self) -> float:
        """Surface area."""
        return 4 * math.pi * self.radius**2

    @property
    def circumference(self) -> float:
        """Circumference."""
        return 2 * math.pi * self.radius


class Hemisphere3D(_Shape3DBase):
    """
    Animated 3D hemisphere with a flat cap.

    Mathematical parameters
    ─────────────────────────
    radius   : Sphere radius in logical pixels.
    lat_div  : Number of latitude bands.
    lon_div  : Longitude segments.
    upper    : True = upper hemisphere (y > 0); False = lower (y < 0).

    Derived properties
    ───────────────────
    volume, curved_area, base_area, total_surface_area.
    """

    def __init__(self, radius: float = 150.0, lat_div: int = 16, lon_div: int = 32, upper: bool = True, **opts):
        """Initialize instance state."""
        self.radius = radius
        self.lat_div = lat_div
        self.lon_div = lon_div
        self.upper = upper
        _assign_cap_config(self, opts, max(3, int(round(lat_div / 2.0))))
        self.show_cap_grid = bool(opts.pop("show_cap_grid", True))
        opts.setdefault("sharp_corners", False)
        super().__init__(**opts)

    def _build_geometry(self):
        """Internal helper to build geometry."""
        verts, faces, edges, normals = [], [], [], []
        R, lat, lon = self.radius, self.lat_div, self.lon_div
        sign = 1 if self.upper else -1
        for i in range(lat + 1):
            phi = (math.pi / 2) * i / lat
            cos_p, sin_p = math.cos(sign * phi), math.sin(sign * phi)
            for j in range(lon):
                theta = 2 * math.pi * j / lon
                cos_t, sin_t = math.cos(theta), math.sin(theta)
                verts.append((R * cos_p * cos_t, R * sin_p, R * cos_p * sin_t))
                normals.append((cos_p * cos_t, sin_p, cos_p * sin_t))

        is_grid_active = self.show_grid and self.show_wireframe
        lat_s = max(1, self.lat_step or self.grid_step or 1)
        lon_s = max(1, self.lon_step or self.grid_step or 1)

        for i in range(lat):
            for j in range(lon):
                a = i * lon + j
                b = i * lon + (j + 1) % lon
                c = (i + 1) * lon + (j + 1) % lon
                d = (i + 1) * lon + j
                faces.append([a, d, c, b] if self.upper else [a, b, c, d])
                if is_grid_active:
                    if i > 0 and (i % lat_s == 0):
                        edges.append((a, b))
                    if j % lon_s == 0:
                        edges.append((a, d))

        cap_rings = max(1, int(self.cap_rings))
        cap_s = max(1, self.cap_step or lat_s)
        show_cap_grid = self.show_cap_grid

        bc_idx, bot_rings = _append_polar_cap(
            verts, normals, faces, 0.0, R, lon, cap_rings, -sign * 1.0, flip_winding=bool(self.upper),
        )
        faces = _ensure_outward_faces(verts, faces)

        if is_grid_active and show_cap_grid:
            spoke_s = max(1, self.cap_spoke_step or lon_s)
            _append_polar_cap_edges(edges, bc_idx, bot_rings, lon, cap_rings, cap_s, spoke_s, include_outer_ring=True)

        return verts, faces, edges, normals

    def _build_wireframe_tubes(self, radius: float) -> Tuple[List, List, List]:
        """Builds circular base tube rim, pole joint, and 4 meridian profile half-circle arcs."""
        if not (self.show_grid and self.show_wireframe):
            return [], [], []

        all_verts, all_normals, all_indices = [], [], []
        R = self.radius
        sign = 1.0 if self.upper else -1.0
        pole = (0.0, sign * R, 0.0)

        v, n, idx = _build_tube_ring((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), R, radius, circle_div=64, tube_div=12, base_offset=len(all_verts))
        all_verts.extend(v); all_normals.extend(n); all_indices.extend(idx)

        v, n, idx = _build_tube_sphere(pole, radius, divs=12, lat_divs=8, base_offset=len(all_verts))
        all_verts.extend(v); all_normals.extend(n); all_indices.extend(idx)

        arc_div = 24
        for k in range(4):
            theta = 2.0 * math.pi * k / 4.0
            cos_t, sin_t = math.cos(theta), math.sin(theta)
            arc_pts = [
                (R * math.cos(phi) * cos_t, sign * R * math.sin(phi), R * math.cos(phi) * sin_t)
                for phi in ((math.pi / 2.0) * i / float(arc_div) for i in range(arc_div + 1))
            ]
            for i in range(arc_div):
                v, n, idx = _build_tube_cylinder(arc_pts[i], arc_pts[i + 1], radius, divs=12, base_offset=len(all_verts))
                all_verts.extend(v); all_normals.extend(n); all_indices.extend(idx)
            v_s, n_s, idx_s = _build_tube_sphere(arc_pts[0], radius, divs=12, lat_divs=8, base_offset=len(all_verts))
            all_verts.extend(v_s); all_normals.extend(n_s); all_indices.extend(idx_s)

        return all_verts, all_normals, all_indices

    @property
    def volume(self) -> float:
        """Returns hemisphere volume ``(2/3) * pi * r**3``."""
        return (2 / 3) * math.pi * self.radius**3

    @property
    def curved_area(self) -> float:
        """Curved area."""
        return 2 * math.pi * self.radius**2

    @property
    def base_area(self) -> float:
        """Base area."""
        return math.pi * self.radius**2

    @property
    def total_surface_area(self) -> float:
        """Total surface area."""
        return self.curved_area + self.base_area

    @property
    def surface_area(self) -> float:
        """Surface area."""
        return self.total_surface_area


class Capsule3D(_Shape3DBase):
    """
    Parametric 3D Capsule / Pill.
    Constructed from a cylindrical body of height `cylinder_h` capped on both
    ends with hemispheres of radius `radius`. Supports continuous height
    subdivisions and longitudinal/latitudinal wireframe grid.
    """

    def __init__(self, radius: float = 70.0, cylinder_h: float = 140.0, div: int = 48, lat_div: int = 12, cylinder_div: int = 14, **opts):
        """Initialize instance state."""
        self.radius = float(radius)
        self.cylinder_h = float(cylinder_h)
        self.div = div
        self.lat_div = lat_div
        self.cylinder_div = cylinder_div
        self.show_equator = bool(opts.pop("show_equator", False))
        self.equator_color = opts.pop("equator_color", (255, 220, 60))
        opts.setdefault("sharp_corners", False)
        super().__init__(**opts)

    @staticmethod
    def _ring_idx(ring_num: int, lon_j: int, lon: int) -> int:
        """Internal helper to ring idx."""
        return 1 + ring_num * lon + (lon_j % lon)

    @staticmethod
    def _capsule_ring_specs(
        R: float, h_offset: float, hemi_lat: int, cy_div: int,
    ) -> Tuple[List[Tuple[float, float, float, float]], int, int]:
        """Build ordered capsule latitude rings (y, r_ring, ny, nr) from South to North."""
        ring_specs: List[Tuple[float, float, float, float]] = []
        for i in range(1, hemi_lat):
            phi = -math.pi / 2.0 + (math.pi / 2.0) * (i / hemi_lat)
            ring_specs.append((-h_offset + R * math.sin(phi), R * math.cos(phi), math.sin(phi), math.cos(phi)))

        ring_specs.append((-h_offset, R, 0.0, 1.0))
        bot_eq_ring_idx = len(ring_specs) - 1

        for k in range(1, cy_div):
            ring_specs.append((-h_offset + (k / cy_div) * (2.0 * h_offset), R, 0.0, 1.0))

        ring_specs.append((h_offset, R, 0.0, 1.0))
        top_eq_ring_idx = len(ring_specs) - 1

        for i in range(1, hemi_lat):
            phi = (math.pi / 2.0) * (i / hemi_lat)
            ring_specs.append((h_offset + R * math.sin(phi), R * math.cos(phi), math.sin(phi), math.cos(phi)))

        return ring_specs, bot_eq_ring_idx, top_eq_ring_idx

    def _capsule_grid_edges(
        self,
        hemi_lat: int,
        cy_div: int,
        lon: int,
        total_rings: int,
        bot_eq_ring_idx: int,
        top_eq_ring_idx: int,
        north_pole_idx: int,
    ) -> List[Tuple[int, int]]:
        """Generate continuous parallel rings and pole-to-pole meridian wireframe edges."""
        edges: List[Tuple[int, int]] = []
        lat_s = max(1, self.lat_step or self.grid_step or 1)
        lon_s = max(1, self.lon_step or self.grid_step or 1)

        rings_to_draw = {bot_eq_ring_idx, top_eq_ring_idx}
        for step in range(lat_s, hemi_lat, lat_s):
            if 0 <= bot_eq_ring_idx - step < bot_eq_ring_idx:
                rings_to_draw.add(bot_eq_ring_idx - step)
            if top_eq_ring_idx < top_eq_ring_idx + step < total_rings:
                rings_to_draw.add(top_eq_ring_idx + step)
        for step in range(lat_s, cy_div, lat_s):
            if bot_eq_ring_idx < bot_eq_ring_idx + step < top_eq_ring_idx:
                rings_to_draw.add(bot_eq_ring_idx + step)

        for m in sorted(rings_to_draw):
            for j in range(lon):
                edges.append((self._ring_idx(m, j, lon), self._ring_idx(m, j + 1, lon)))

        for j in range(0, lon, lon_s):
            edges.append((0, self._ring_idx(0, j, lon)))
            for m in range(total_rings - 1):
                edges.append((self._ring_idx(m, j, lon), self._ring_idx(m + 1, j, lon)))
            edges.append((self._ring_idx(total_rings - 1, j, lon), north_pole_idx))
        return edges

    def _build_geometry(self):
        """Internal helper to build geometry."""
        verts, faces, normals = [], [], []
        R = float(self.radius)
        cy_h = float(self.cylinder_h)
        hemi_lat = max(2, int(self.lat_div))
        lon = max(3, int(self.div))
        cy_div = max(1, int(self.cylinder_div))
        h_offset = cy_h / 2.0

        verts.append((0.0, -h_offset - R, 0.0))
        normals.append((0.0, -1.0, 0.0))

        ring_specs, bot_eq_ring_idx, top_eq_ring_idx = self._capsule_ring_specs(R, h_offset, hemi_lat, cy_div)
        total_rings = len(ring_specs)

        for y, r_ring, ny, nr in ring_specs:
            for j in range(lon):
                theta = 2.0 * math.pi * j / lon
                cos_t, sin_t = math.cos(theta), math.sin(theta)
                verts.append((r_ring * cos_t, y, r_ring * sin_t))
                normals.append((nr * cos_t, ny, nr * sin_t))

        north_pole_idx = len(verts)
        verts.append((0.0, h_offset + R, 0.0))
        normals.append((0.0, 1.0, 0.0))

        for j in range(lon):
            faces.append([0, self._ring_idx(0, j + 1, lon), self._ring_idx(0, j, lon)])
        for m in range(total_rings - 1):
            for j in range(lon):
                faces.append([
                    self._ring_idx(m, j, lon),
                    self._ring_idx(m, j + 1, lon),
                    self._ring_idx(m + 1, j + 1, lon),
                    self._ring_idx(m + 1, j, lon),
                ])
        for j in range(lon):
            faces.append([north_pole_idx, self._ring_idx(total_rings - 1, j, lon), self._ring_idx(total_rings - 1, j + 1, lon)])

        faces = _ensure_outward_faces(verts, faces)
        edges = (
            self._capsule_grid_edges(hemi_lat, cy_div, lon, total_rings, bot_eq_ring_idx, top_eq_ring_idx, north_pole_idx)
            if (self.show_grid and self.show_wireframe)
            else []
        )
        return verts, faces, edges, normals

    def _build_wireframe_tubes(self, radius: float) -> Tuple[List, List, List]:
        """Builds top/bottom equator tube rings, 4 lateral profile tubes, and hemisphere meridian arcs."""
        if not (self.show_grid and self.show_wireframe):
            return [], [], []

        all_verts, all_normals, all_indices = [], [], []
        R = self.radius
        h_off = self.cylinder_h / 2.0

        for y_eq in (h_off, -h_off):
            v, n, idx = _build_tube_ring((0.0, y_eq, 0.0), (0.0, 1.0, 0.0), R, radius, circle_div=64, tube_div=12, base_offset=len(all_verts))
            all_verts.extend(v); all_normals.extend(n); all_indices.extend(idx)

        for k in range(4):
            ang = 2.0 * math.pi * k / 4.0
            cx, cz = R * math.cos(ang), R * math.sin(ang)
            v, n, idx = _build_tube_cylinder((cx, -h_off, cz), (cx, h_off, cz), radius, divs=12, base_offset=len(all_verts))
            all_verts.extend(v); all_normals.extend(n); all_indices.extend(idx)

        arc_div = 16
        for sign, y_center in ((1.0, h_off), (-1.0, -h_off)):
            pole = (0.0, y_center + sign * R, 0.0)
            v, n, idx = _build_tube_sphere(pole, radius, divs=12, lat_divs=8, base_offset=len(all_verts))
            all_verts.extend(v); all_normals.extend(n); all_indices.extend(idx)

            for k in range(4):
                theta = 2.0 * math.pi * k / 4.0
                cos_t, sin_t = math.cos(theta), math.sin(theta)
                arc_pts = [
                    (R * math.cos(phi) * cos_t, y_center + sign * R * math.sin(phi), R * math.cos(phi) * sin_t)
                    for phi in ((math.pi / 2.0) * i / float(arc_div) for i in range(arc_div + 1))
                ]
                for i in range(arc_div):
                    v, n, idx = _build_tube_cylinder(arc_pts[i], arc_pts[i + 1], radius, divs=12, base_offset=len(all_verts))
                    all_verts.extend(v); all_normals.extend(n); all_indices.extend(idx)

        return all_verts, all_normals, all_indices

    @property
    def total_height(self) -> float:
        """Total height."""
        return self.cylinder_h + 2 * self.radius

    @property
    def volume(self) -> float:
        """Returns capsule total volume combining cylinder and spherical caps."""
        return math.pi * self.radius**2 * self.cylinder_h + (4 / 3) * math.pi * self.radius**3

    @property
    def surface_area(self) -> float:
        """Surface area."""
        return 2 * math.pi * self.radius * self.cylinder_h + 4 * math.pi * self.radius**2


__all__ = [
    "Sphere3D",
    "Hemisphere3D",
    "Capsule3D",
]
