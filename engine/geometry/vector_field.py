"""2D batched vector field visualization (VectorField)."""

import math

import numpy as np

from engine.core.surface import Surface
from engine.nodes import Node
from engine.shaders.gl2d import get_shared_gl2d_renderer
from engine.utils.opts import expose_opts_signature
from engine.utils.math import lerp_color as _lerp_color
from .arrows import _build_arrow_geometry, _draw_arrow_geom_skia

_VECTOR_FIELD_OPT_DEFAULTS = {
    "normalize": False,
    "max_mag": None,
    "stroke": 2,
    "head_len": 12,
    "head_width": 7,
    "matrix_transform": None,
}


class VectorField(Node):
    """
    2D grid of arrows sampling func(x, y) -> (dx, dy) in world coordinates.
    Batched in a single ModernGL 16x MSAA pass when available, with pure Skia fallback.
    """

    def __init__(
        self,
        func=None,
        x_range=(-400, 400, 100),
        y_range=(-200, 200, 100),
        color=(0, 200, 255),
        color_tip=None,
        arrow_scale=1.0,
        **kwargs,
    ):
        """Initialize a 2D vector field grid over ``x_range`` and ``y_range``."""
        normalize = kwargs.pop("normalize", _VECTOR_FIELD_OPT_DEFAULTS["normalize"])
        max_mag = kwargs.pop("max_mag", _VECTOR_FIELD_OPT_DEFAULTS["max_mag"])
        stroke = kwargs.pop("stroke", _VECTOR_FIELD_OPT_DEFAULTS["stroke"])
        head_len = kwargs.pop("head_len", _VECTOR_FIELD_OPT_DEFAULTS["head_len"])
        head_width = kwargs.pop("head_width", _VECTOR_FIELD_OPT_DEFAULTS["head_width"])
        matrix_transform = kwargs.pop("matrix_transform", _VECTOR_FIELD_OPT_DEFAULTS["matrix_transform"])
        self.progress = float(kwargs.pop('progress', 1.0))
        super().__init__(color=color, **kwargs)
        self.func = func or (lambda x, y: (0, 0))
        self.x_range = x_range
        self.y_range = y_range
        self.color_base = color
        self.color_tip = color_tip
        self.arrow_scale = arrow_scale
        self.normalize = normalize
        self.max_mag = max_mag
        self.stroke = stroke
        self.head_len = head_len
        self.head_width = head_width
        self.matrix_transform = matrix_transform

        dx_step, dy_step = float(x_range[2]), float(y_range[2])
        if dx_step <= 0 or dy_step <= 0:
            raise ValueError(f"VectorField step sizes must be positive, got x_step={dx_step}, y_step={dy_step}")

        self._grid = []
        cx = x_range[0]
        while cx <= x_range[1] + 1e-6:
            cy = y_range[0]
            while cy <= y_range[1] + 1e-6:
                self._grid.append((round(cx, 6), round(cy, 6)))
                cy += dy_step
            cx += dx_step

        mags = [math.hypot(*self.func(gx, gy)) for gx, gy in self._grid]
        self._auto_max = max(mags) if mags else 1.0

    expose_opts_signature(__init__, _VECTOR_FIELD_OPT_DEFAULTS)

    def _collect_visible_arrows(self, surface: Surface, camera, zoom: float, p: float, surf_w: int, surf_h: int):
        """Internal helper to collect visible arrows."""
        max_m = self.max_mag if self.max_mag is not None else self._auto_max
        if max_m == 0:
            max_m = 1.0
        step_half = min(self.x_range[2], self.y_range[2]) * 0.45
        stroke = max(1.0, float(self.stroke * zoom))
        hl_px = max(2.0, float(self.head_len * zoom))
        hw_px = max(1.0, float(self.head_width * zoom))

        field_geoms, all_pts = [], []
        for gx, gy in self._grid:
            dx, dy = self.func(gx, gy)
            if self.matrix_transform:
                m00, m01, m10, m11 = self.matrix_transform
                gx, gy = gx * m00 + gy * m01, gx * m10 + gy * m11
                dx, dy = dx * m00 + dy * m01, dx * m10 + dy * m11

            mag = math.hypot(dx, dy)
            if mag < 1e-9:
                continue

            t = min(1.0, mag / max_m)
            col = _lerp_color(self.color_base, self.color_tip, t) if self.color_tip else self.color_base
            length = ((step_half * self.arrow_scale) if self.normalize else (step_half * t * self.arrow_scale)) * p
            tip_x = gx + (dx / mag) * length
            tip_y = gy + (dy / mag) * length

            tx_s, ty_s, _ = self.resolve_screen_transform(surface, camera, x=self.x + gx * self.scale, y=self.y + gy * self.scale, scale=1.0)
            px_s, py_s, _ = self.resolve_screen_transform(surface, camera, x=self.x + tip_x * self.scale, y=self.y + tip_y * self.scale, scale=1.0)
            tail_s, tip_s = (float(tx_s), float(ty_s)), (float(px_s), float(py_s))

            if (max(tail_s[0], tip_s[0]) < -80 or min(tail_s[0], tip_s[0]) > surf_w + 80 or
                    max(tail_s[1], tip_s[1]) < -80 or min(tail_s[1], tip_s[1]) > surf_h + 80):
                continue

            geom = _build_arrow_geometry(tail_s, tip_s, stroke, hl_px, hw_px, double=False)
            if geom is not None:
                field_geoms.append((geom, col))
                all_pts.extend(geom['all_pts'])
        return field_geoms, all_pts

    @staticmethod
    def _build_gl_triangles(field_geoms, origin_x: int, origin_y: int, hw: float, hh: float, alpha_01: float) -> list:
        """Internal helper to build gl triangles."""
        all_tris = []
        ox_hw, oy_hh = float(origin_x + hw), float(origin_y + hh)
        for geom, col in field_geoms:
            r, g, b = (c / 255.0 for c in col[:3])
            c_val = (r, g, b, alpha_01)

            if geom['has_shaft']:
                q0, q1, q2, q3 = [(float(pt[0]) - ox_hw, float(pt[1]) - oy_hh) for pt in geom['shaft_quad']]
                all_tris.extend([
                    [q0[0], q0[1], *c_val], [q1[0], q1[1], *c_val], [q2[0], q2[1], *c_val],
                    [q0[0], q0[1], *c_val], [q2[0], q2[1], *c_val], [q3[0], q3[1], *c_val],
                ])
            p1, p2, p_nr, p_nl, p3 = [(float(pt[0]) - ox_hw, float(pt[1]) - oy_hh) for pt in geom['tip_head']]
            all_tris.extend([
                [p1[0], p1[1], *c_val], [p2[0], p2[1], *c_val], [p_nr[0], p_nr[1], *c_val],
                [p1[0], p1[1], *c_val], [p_nr[0], p_nr[1], *c_val], [p_nl[0], p_nl[1], *c_val],
                [p1[0], p1[1], *c_val], [p_nl[0], p_nl[1], *c_val], [p3[0], p3[1], *c_val],
            ])
        return all_tris

    def draw(self, surface: Surface, camera=None):
        """Renders sampled field arrows and stream colors onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        p = max(0.0, min(1.0, float(self.progress)))
        alpha = max(0, min(255, int(self.opacity)))
        if p <= 0.001 or alpha <= 0:
            return

        _, _, zoom = self.resolve_screen_transform(surface, camera, x=0.0, y=0.0, scale=self.scale)
        surf_w, surf_h = surface.get_size()
        field_geoms, all_pts = self._collect_visible_arrows(surface, camera, zoom, p, surf_w, surf_h)
        if not field_geoms or not all_pts:
            return

        min_x = max(0, int(math.floor(min(pt[0] for pt in all_pts))) - 4)
        max_x = min(surf_w, int(math.ceil(max(pt[0] for pt in all_pts))) + 4)
        min_y = max(0, int(math.floor(min(pt[1] for pt in all_pts))) - 4)
        max_y = min(surf_h, int(math.ceil(max(pt[1] for pt in all_pts))) + 4)
        bw, bh = max(1, max_x - min_x), max(1, max_y - min_y)

        a = alpha / 255.0
        gl2d = get_shared_gl2d_renderer(require=False)
        if gl2d is not None:
            all_tris = self._build_gl_triangles(field_geoms, min_x, min_y, bw * 0.5, bh * 0.5, a)
            if all_tris:
                gl_surf = gl2d.render_mesh_triangles(bw, bh, np.array(all_tris, dtype=np.float32), solid_color=None)
                if gl_surf is not None:
                    surface.blit(gl_surf, (min_x, min_y))
                    return

        sk_canvas = surface.canvas if hasattr(surface, "canvas") else surface
        for geom, col in field_geoms:
            _draw_arrow_geom_skia(sk_canvas, geom, col, a)


__all__ = ["VectorField"]
