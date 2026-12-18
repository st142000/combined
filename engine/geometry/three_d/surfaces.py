"""
Engine 3D Geometry: Toroidal Manifolds and Parametric Surfaces
Complex topological 2-manifolds embedded in 3D, including the genus-1 Torus
and arbitrary parametric surfaces S(u, v) with numerical differential normal fields.
"""

import math
import numpy as np
import skia
from typing import Tuple, List, Optional, Callable

from engine.core.rect import compute_viewport_fit
from engine.typesetting._spark_anim import draw_luminous_pulse_path
from ._helpers import _build_tube_ring, _build_tube_sphere, _project_verts
from .base import _Shape3DBase

__all__ = [
    "Torus3D",
    "ParametricSurface3D",
    "Surface3D",
]

class Torus3D(_Shape3DBase):
    """
    Animated 3D torus.

    Mathematical parameters
    ─────────────────────────
    R         : Major radius — distance from tube centre to torus centre.
    r         : Minor radius — tube radius.
    major_div : Segments around the major circle.
    minor_div : Segments around the minor circle (tube cross-section).

    Derived properties
    ───────────────────
    volume, surface_area.
    """

    def __init__(self, R: float = 140.0, r: float = 50.0, major_div: int = 48, minor_div: int = 24, **opts):
        """Initialize instance state."""
        self.R = float(R)
        self.r = float(r)
        self.major_div = max(6, int(major_div))
        self.minor_div = max(4, int(minor_div))
        self.show_equator = bool(opts.pop("show_equator", False))
        self.equator_color = opts.pop("equator_color", (255, 220, 60))

        opts.setdefault("sharp_corners", False)
        opts.setdefault("stroke_width", 1.2)
        opts["grid_color"] = opts.get("grid_color") or (0, 240, 255)
        super().__init__(**opts)

    def _build_geometry(self):
        """
        Builds a flawless, mathematically exact genus-1 toroidal manifold with:
          • Continuous doubly-periodic parameterization (theta in [0, 2pi], phi in [0, 2pi])
          • Exact analytical surface unit normals n = (cos(phi)*cos(theta), sin(phi), cos(phi)*sin(theta))
          • Guaranteed counter-clockwise outward quad winding
          • High-definition mathematical UV grid (longitudinal meridian cross-sections and latitudinal circular parallels)
        """
        verts, faces, edges = [], [], []
        normals = []
        R, r, M, m = float(self.R), float(self.r), int(self.major_div), int(self.minor_div)

        # ── 1. Vertices & Analytical Unit Normals ──
        for i in range(M):
            theta = 2.0 * math.pi * i / M
            cos_t, sin_t = math.cos(theta), math.sin(theta)
            for j in range(m):
                phi = 2.0 * math.pi * j / m
                cos_p, sin_p = math.cos(phi), math.sin(phi)
                # Position on torus
                x = (R + r * cos_p) * cos_t
                y = r * sin_p
                z = (R + r * cos_p) * sin_t
                verts.append((x, y, z))
                # Analytical unit normal pointing radially outward from tube center circle
                normals.append((cos_p * cos_t, sin_p, cos_p * sin_t))

        # ── 2. Quad Faces topology & UV Grid ──
        return verts, *self._build_torus_topology(M, m), normals

    def _build_torus_topology(self, M: int, m: int) -> Tuple[List, List]:
        """Internal helper to build torus topology."""
        idx = lambda major_i, minor_j: (major_i % M) * m + (minor_j % m)
        faces = [
            [idx(i, j), idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)]
            for i in range(M)
            for j in range(m)
        ]
        edges: List[Tuple[int, int]] = []
        if self.show_grid and self.show_wireframe:
            lat_s = max(1, int(self.lat_step or self.minor_step or self.v_step or self.grid_step or 1))
            lon_s = max(1, int(self.lon_step or self.major_step or self.u_step or self.grid_step or 1))
            for i in range(0, M, lon_s):
                edges.extend((idx(i, j), idx(i, j + 1)) for j in range(m))
            show_eq = self.show_equator
            for j in range(m):
                if (j % lat_s == 0) or (show_eq and j == 0):
                    edges.extend((idx(i, j), idx(i + 1, j)) for i in range(M))
        return faces, edges

    def _build_wireframe_tubes(self, radius: float) -> Tuple[List, List, List]:
        """
        Builds seamless continuous 3D toroidal tube loops (Option 2):
        - Outer equator tube ring (radius R + r)
        - Inner equator tube ring (radius R - r)
        - Top crest tube ring (radius R, y = +r)
        - Bottom crest tube ring (radius R, y = -r)
        - 4 cardinal circular cross-section tube rings (meridians at 0 deg, 90 deg, 180 deg, 270 deg)
        - 16 spherical ball joints at all orthogonal tube intersections
        Guarantees 100% watertight joins with zero edge notches or sawteeth butt-caps.
        """
        if not (self.show_grid and self.show_wireframe):
            return [], [], []
        all_verts, all_normals, all_indices = [], [], []
        R, r = self.R, self.r

        # 1. Outer equator ring (y = 0, major radius R + r)
        v, n, idx = _build_tube_ring((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), R + r, radius, circle_div=64, tube_div=12, base_offset=len(all_verts))
        all_verts.extend(v); all_normals.extend(n); all_indices.extend(idx)

        # 2. Inner equator ring (y = 0, major radius max(1.0, R - r))
        v, n, idx = _build_tube_ring((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), max(1.0, R - r), radius, circle_div=64, tube_div=12, base_offset=len(all_verts))
        all_verts.extend(v); all_normals.extend(n); all_indices.extend(idx)

        # 3. Top crest ring (y = +r, major radius R)
        v, n, idx = _build_tube_ring((0.0, r, 0.0), (0.0, 1.0, 0.0), R, radius, circle_div=64, tube_div=12, base_offset=len(all_verts))
        all_verts.extend(v); all_normals.extend(n); all_indices.extend(idx)

        # 4. Bottom crest ring (y = -r, major radius R)
        v, n, idx = _build_tube_ring((0.0, -r, 0.0), (0.0, 1.0, 0.0), R, radius, circle_div=64, tube_div=12, base_offset=len(all_verts))
        all_verts.extend(v); all_normals.extend(n); all_indices.extend(idx)

        # 5. 4 Cardinal circular cross-section rings (meridian ribs)
        cardinal_angles = [0.0, math.pi * 0.5, math.pi, math.pi * 1.5]
        intersection_points = []
        for theta in cardinal_angles:
            cos_t, sin_t = math.cos(theta), math.sin(theta)
            center = (R * cos_t, 0.0, R * sin_t)
            normal = (-sin_t, 0.0, cos_t)
            v, n, idx = _build_tube_ring(center, normal, r, radius, circle_div=48, tube_div=12, base_offset=len(all_verts))
            all_verts.extend(v); all_normals.extend(n); all_indices.extend(idx)

            # Intersection points with the 4 parallel rings
            intersection_points.append(((R + r) * cos_t, 0.0, (R + r) * sin_t))
            intersection_points.append(((max(1.0, R - r)) * cos_t, 0.0, (max(1.0, R - r)) * sin_t))
            intersection_points.append((R * cos_t, r, R * sin_t))
            intersection_points.append((R * cos_t, -r, R * sin_t))

        # 6. Spherical joints at intersections for a seamless watertight finish
        for pt in intersection_points:
            v_s, n_s, idx_s = _build_tube_sphere(pt, radius, divs=12, lat_divs=8, base_offset=len(all_verts))
            all_verts.extend(v_s); all_normals.extend(n_s); all_indices.extend(idx_s)

        return all_verts, all_normals, all_indices

    @property
    def major_radius(self) -> float:
        """Major radius."""
        return self.R

    @major_radius.setter
    def major_radius(self, val: float):
        """Major radius."""
        self.R = float(val)
        self._geometry_dirty = True

    @property
    def minor_radius(self) -> float:
        """Minor radius."""
        return self.r

    @minor_radius.setter
    def minor_radius(self, val: float):
        """Minor radius."""
        self.r = float(val)
        self._geometry_dirty = True

    @property
    def aspect_ratio(self) -> float:
        """Aspect ratio."""
        return self.R / max(1e-6, self.r)

    @property
    def volume(self) -> float:
        """Returns torus volume ``2 * pi**2 * R * r**2``."""
        return 2.0 * math.pi**2 * self.R * self.r**2

    @property
    def surface_area(self) -> float:
        """Surface area."""
        return 4.0 * math.pi**2 * self.R * self.r


# ─────────────────────────────────────────────────────────────────────────────
# ParametricSurface3D
# ─────────────────────────────────────────────────────────────────────────────


class ParametricSurface3D(_Shape3DBase):
    """
    Render any parametric surface  f(u, v) → (x, y, z)  with animated
    progress, Lambert shading, and the same interface as all other shapes.

    Parameters
    ─────────────────────────
    func        : Callable[[float, float], Tuple[float,float,float]]
                  Receives u, v in [0, 1]; returns (x, y, z).
    u_div, v_div: Grid resolution (default 28×28).

    Usage example::

        def saddle(u, v):
            x = (u*2-1)*200
            z = (v*2-1)*200
            y = (x**2 - z**2) / 300
            return x, y, z

        surf = ParametricSurface3D(func=saddle, cam=cam,
                                    fill_color=(100, 200, 100))
    """

    def __init__(
        self,
        func: Optional[Callable] = None,
        u_range: Optional[Tuple[float, ...]] = None,
        v_range: Optional[Tuple[float, ...]] = None,
        u_div: int = 40,
        v_div: int = 40,
        **opts,
    ):
        """Initialize instance state."""
        u_range = u_range if u_range is not None else (0.0, 1.0)
        v_range = v_range if v_range is not None else (0.0, 1.0)
        if len(u_range) >= 3:
            u_div = int(u_range[2])
        if len(v_range) >= 3:
            v_div = int(v_range[2])
        self.u_min, self.u_max = float(u_range[0]), float(u_range[1])
        self.v_min, self.v_max = float(v_range[0]), float(v_range[1])
        self._func = func or self._default_wave
        self.u_div, self.v_div = max(2, int(u_div)), max(2, int(v_div))
        grid_step = opts.pop("grid_step", 1)
        u_step, v_step = opts.pop("u_step", None), opts.pop("v_step", None)
        self.u_step = max(1, int(u_step if u_step is not None else grid_step))
        self.v_step = max(1, int(v_step if v_step is not None else grid_step))
        self.is_open_surface = True
        self.highlight_intensity: float = max(0.0, float(opts.pop("highlight_intensity", 0.0)))
        self.highlight_u: Optional[float] = opts.pop("highlight_u", None)
        self.highlight_v: Optional[float] = opts.pop("highlight_v", None)
        self.highlight_color: Tuple[int, int, int] = tuple(opts.pop("highlight_color", (255, 220, 80))[:3])
        self._base_emissive_state: Optional[Tuple[Tuple[float, float, float], float]] = None
        opts.setdefault("sharp_corners", False)
        opts.setdefault("wire_mode", "lines")
        opts["grid_color"] = opts.get("grid_color") or (0, 240, 255)
        super().__init__(grid_step=grid_step, lat_step=self.u_step, lon_step=self.v_step, **opts)

    def _sync_material_highlight(self, mat) -> None:
        """Applies or restores emissive boost on ``mat`` when highlighting the full surface."""
        if mat is None:
            return
        if self._base_emissive_state is None:
            self._base_emissive_state = (tuple(mat.emissive), float(mat.emissive_strength))
        base_em, base_str = self._base_emissive_state
        if self.highlight_intensity > 0.01 and self.highlight_u is None and self.highlight_v is None:
            mat.emissive = tuple(float(c) / 255.0 for c in self.highlight_color[:3])
            mat.emissive_strength = base_str + 0.55 * min(1.5, self.highlight_intensity)
        else:
            mat.emissive = base_em
            mat.emissive_strength = base_str

    def to_gl_mesh(self):
        """Builds GPU mesh and synchronizes full-surface emissive highlight state."""
        mesh = super().to_gl_mesh()
        if mesh is not None:
            self._sync_material_highlight(getattr(mesh, "material", None))
        return mesh

    def set_highlight(
        self,
        intensity: float,
        u: Optional[float] = None,
        v: Optional[float] = None,
        color=None,
    ) -> "ParametricSurface3D":
        """Synchronizes isoparametric UV curve and emissive surface highlights."""
        self.highlight_intensity = max(0.0, float(intensity))
        if u is not None:
            self.highlight_u = float(u)
        if v is not None:
            self.highlight_v = float(v)
        if color is not None:
            self.highlight_color = tuple(int(c) for c in color[:3])
        mesh = getattr(self, "_cached_gl_mesh", None)
        self._sync_material_highlight(getattr(mesh, "material", None) if mesh is not None else self.material)
        return self

    def _scale_3d_points(self, pts_3d: List[Tuple[float, float, float]]) -> List[Tuple[float, float, float]]:
        """Applies shape 3D/uniform scale and reveal easing to parametric points."""
        ep_s = self._eased()
        ep_s = ep_s if ep_s < 0.999 else 1.0
        s = self.scale_3d if self.scale_3d is not None else self.scale
        if isinstance(s, (int, float)):
            return [(p[0] * s * ep_s, p[1] * s * ep_s, p[2] * s * ep_s) for p in pts_3d]
        return [(p[0] * s[0] * ep_s, p[1] * s[1] * ep_s, p[2] * s[2] * ep_s) for p in pts_3d]

    def _project_iso_curve(
        self,
        pts_3d: List[Tuple[float, float, float]],
        active_cam,
        cam_2d,
        ox: float,
        oy: float,
    ) -> Optional[skia.Path]:
        """Scales, projects, and builds a Skia polyline path for a 3D parametric curve."""
        proj = _project_verts(self._scale_3d_points(pts_3d), active_cam, tuple(self.pos3d), self._rot_mat, cam_2d)
        if len(proj) < 2:
            return None
        path = skia.Path()
        started = False
        for idx in range(len(pts_3d)):
            if idx not in proj:
                started = False
                continue
            sx, sy, _ = proj[idx]
            if not started:
                path.moveTo(float(sx + ox), float(sy + oy))
                started = True
            else:
                path.lineTo(float(sx + ox), float(sy + oy))
        return None if path.isEmpty() else path

    def _draw_highlight_overlay(self, surface, active_cam, cam_2d=None) -> None:
        """Draws luminous isoparametric u/v curves and optional intersection marker on the surface."""
        hl_i = float(getattr(self, "highlight_intensity", 0.0))
        if hl_i <= 0.01 or (self.highlight_u is None and self.highlight_v is None):
            return
        ep = self._eased()
        if ep <= 0.0:
            return
        canvas = getattr(surface, "canvas", None)
        if canvas is None:
            return
        surf_w, surf_h = surface.get_size()
        if cam_2d is not None and getattr(cam_2d, "zoom", None):
            zoom = float(cam_2d.zoom)
        elif active_cam is not None and getattr(active_cam, "screen_w", 0) > 0:
            zoom = compute_viewport_fit(active_cam.screen_w, active_cam.screen_h)[0]
        else:
            zoom = compute_viewport_fit(surf_w, surf_h)[0]
        zoom = max(0.25, zoom)
        ox, oy = float(self.x * zoom), float(self.y * zoom)
        op_01 = max(0.0, min(1.0, self.opacity / 255.0)) * ep
        n_samp = 48

        if self.highlight_u is not None:
            u_val = max(self.u_min, min(self.u_max, float(self.highlight_u)))
            pts_u = [self._func(u_val, float(v)) for v in np.linspace(self.v_min, self.v_max, n_samp)]
            path_u = self._project_iso_curve(pts_u, active_cam, cam_2d, ox, oy)
            draw_luminous_pulse_path(canvas, path_u, self.highlight_color, hl_i, base_stroke=2.4 * zoom, sc=zoom, alpha_01=op_01)

        if self.highlight_v is not None:
            v_val = max(self.v_min, min(self.v_max, float(self.highlight_v)))
            pts_v = [self._func(float(u), v_val) for u in np.linspace(self.u_min, self.u_max, n_samp)]
            path_v = self._project_iso_curve(pts_v, active_cam, cam_2d, ox, oy)
            draw_luminous_pulse_path(canvas, path_v, self.highlight_color, hl_i, base_stroke=2.4 * zoom, sc=zoom, alpha_01=op_01)

        if self.highlight_u is not None and self.highlight_v is not None:
            pt = self._func(float(self.highlight_u), float(self.highlight_v))
            proj = _project_verts(self._scale_3d_points([pt]), active_cam, tuple(self.pos3d), self._rot_mat, cam_2d)
            if 0 in proj:
                px, py, _ = proj[0]
                surface.draw_circle((px + ox, py + oy), radius=max(5.0, 9.0 * zoom), color=self.highlight_color, alpha=0.35 * min(1.0, hl_i) * op_01)
                surface.draw_circle((px + ox, py + oy), radius=max(2.5, 4.2 * zoom), color=self.highlight_color, alpha=min(1.0, hl_i) * op_01)
                surface.draw_circle((px + ox, py + oy), radius=max(1.2, 2.0 * zoom), color=(255, 255, 255), alpha=min(1.0, hl_i) * op_01)

    @staticmethod
    def _default_wave(u: float, v: float) -> Tuple[float, float, float]:
        """Internal helper to default wave."""
        x, z = (u - 0.5) * 310.0, (v - 0.5) * 310.0
        r = math.hypot(x, z)
        return (x, math.cos(r * 0.046) * 56.0 / (1.0 + (r / 105.0) ** 2), z)

    def _build_geometry(self):
        """Internal helper to build geometry."""
        verts, faces, edges = [], [], []
        cols = self.v_div + 1
        rows = self.u_div + 1
        grid = [[None for _ in range(cols)] for _ in range(rows)]

        for i in range(rows):
            u = self.u_min + (self.u_max - self.u_min) * (i / float(self.u_div))
            for j in range(cols):
                v = self.v_min + (self.v_max - self.v_min) * (j / float(self.v_div))
                x, y, z = self._func(u, v)
                pt = (float(x), float(y), float(z))
                grid[i][j] = pt
                verts.append(pt)

        is_grid_active = self.show_grid and self.show_wireframe
        u_s = max(1, int(self.u_step))
        v_s = max(1, int(self.v_step))

        # Quad surface patches
        for i in range(self.u_div):
            for j in range(self.v_div):
                a = i * cols + j
                b = a + 1
                c = (i + 1) * cols + j + 1
                d = (i + 1) * cols + j
                faces.append([a, b, c, d])

        # Mathematical Isoparametric Grid Edges (dense, continuous u-curves and v-curves)
        if is_grid_active:
            # 1. Isoparametric curves u = const (sweeping across v direction)
            for i in range(rows):
                if (i % u_s == 0) or (i == self.u_div):
                    for j in range(self.v_div):
                        edges.append((i * cols + j, i * cols + (j + 1)))

            # 2. Isoparametric curves v = const (sweeping across u direction)
            for j in range(cols):
                if (j % v_s == 0) or (j == self.v_div):
                    for i in range(self.u_div):
                        edges.append((i * cols + j, (i + 1) * cols + j))

        # Finite-difference analytical normals (upward-oriented toward key light)
        return verts, faces, edges, self._compute_grid_normals(grid, rows, cols)

    @staticmethod
    def _compute_grid_normals(grid, rows: int, cols: int) -> List[List[float]]:
        """Computes smooth finite-difference unit normals across the UV grid."""
        normals = []
        for i in range(rows):
            for j in range(cols):
                tu = np.subtract(grid[1][j], grid[0][j]) if i == 0 else (
                    np.subtract(grid[rows - 1][j], grid[rows - 2][j]) if i == rows - 1
                    else np.subtract(grid[i + 1][j], grid[i - 1][j])
                )
                tv = np.subtract(grid[i][1], grid[i][0]) if j == 0 else (
                    np.subtract(grid[i][cols - 1], grid[i][cols - 2]) if j == cols - 1
                    else np.subtract(grid[i][j + 1], grid[i][j - 1])
                )
                n = np.cross(tv, tu)
                norm = np.linalg.norm(n)
                normals.append((n / norm).tolist() if norm > 1e-7 else [0.0, 1.0, 0.0])
        return normals

    def set_func(self, func: Callable):
        """Replace the parametric function and rebuild geometry."""
        self._func = func
        self._rebuild()
        return self




__all__ = [
    "Torus3D",
    "ParametricSurface3D",
]


# ── Surface3D ─────────────────────────────────────────────────────────────────

class Surface3D(ParametricSurface3D):
    """Parametric surface S(u, v) -> (x, y, z) on u, v in [0, 1] with optional auto-rotation."""

    def __init__(self, func=None, u_div=24, v_div=24, color=(80, 180, 255), **opts):
        """Initialize instance state."""
        u_range = opts.pop("u_range", (0.0, 1.0))
        v_range = opts.pop("v_range", (0.0, 1.0))
        self.rot_axis = opts.pop("rot_axis", None)
        self.rot_speed = float(opts.pop("rot_speed", 30.0))
        wire_width = opts.pop("wire_width", None)
        if wire_width is not None:
            opts.setdefault("stroke_width", wire_width)
        opts.setdefault("shading", "smooth")
        opts.setdefault("face_alpha", 140)
        opts.setdefault("edge_color", (180, 220, 255))
        opts.setdefault("specular_strength", 0.75)
        opts.setdefault("shininess", 48.0)
        opts.setdefault("rim_strength", 0.60)
        opts["fill_color"] = opts.get("fill_color") or color
        surf_func = func or (lambda u, v: (u * 200.0 - 100.0, v * 200.0 - 100.0, 0.0))
        super().__init__(func=surf_func, u_range=u_range, v_range=v_range, u_div=u_div, v_div=v_div, **opts)

    def rebuild(self):
        """Rebuilds surface geometry after mutating `func` or division counts."""
        self._rebuild()
        return self

    def update(self, dt: float):
        """Advances parametric surface animations by ``dt`` seconds."""
        super().update(dt)
        if self.rot_axis:
            self.rotate(self.rot_axis, self.rot_speed * dt)


__all__ = [
    "Torus3D",
    "ParametricSurface3D",
    "Surface3D",
]


