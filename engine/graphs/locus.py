"""Implicit algebraic locus curve visualization (Locus) via Marching Squares."""

import math
from collections import deque
from typing import Callable, List, Tuple

import numpy as np
import skia

from engine.core.surface import Surface
from engine.utils.opts import expose_opts_signature
from .axes import Axes

_LOCUS_OPT_DEFAULTS = {
    "resolution": 140,
    "color": (0, 255, 255),
    "line_width": 4.0,
    "glow": True,
}


class Locus(Axes):
    """
    Implicit algebraic curve renderer C(x, y) = 0 using high-resolution Marching Squares.
    Supports multi-branched algebraic curves, Cassini ovals, lemniscates, circles,
    and dynamic time-dependent morphing C(x, y, t) = 0.
    """

    def __init__(
        self,
        constraint_func: Callable[[float, float], float],
        x_min: float = -10.0,
        x_max: float = 10.0,
        y_min: float = -10.0,
        y_max: float = 10.0,
        width: int = 800,
        height: int = 500,
        **kwargs,
    ):
        """Initialize instance state."""
        self.constraint_func = constraint_func
        self.resolution = max(30, int(kwargs.pop("resolution", _LOCUS_OPT_DEFAULTS["resolution"])))
        color = kwargs.pop("color", _LOCUS_OPT_DEFAULTS["color"])
        line_width = float(kwargs.pop("line_width", _LOCUS_OPT_DEFAULTS["line_width"]))
        self.glow = bool(kwargs.pop("glow", _LOCUS_OPT_DEFAULTS["glow"]))

        super().__init__(
            width=width, height=height,
            x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max, **kwargs
        )
        self.color = color
        self.line_width = line_width
        self.contours: List[List[Tuple[float, float]]] = []
        self.ordered_points: List[Tuple[float, float]] = []
        self._extract_locus_contours()

    expose_opts_signature(__init__, _LOCUS_OPT_DEFAULTS)

    def update_constraint(self, new_func: Callable):
        """Dynamically updates the implicit constraint function and recomputes contour lines."""
        self.constraint_func = new_func
        self._extract_locus_contours()

    @staticmethod
    def _interpolate_edge(p1: Tuple[float, float], p2: Tuple[float, float], v1: float, v2: float) -> Tuple[float, float]:
        """Internal helper to interpolate edge."""
        if not (math.isfinite(v1) and math.isfinite(v2)):
            t = 0.5
        else:
            diff = v2 - v1
            t = 0.5 if abs(diff) < 1e-12 else max(0.0, min(1.0, -v1 / diff))
        return (p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1]))

    def _evaluate_grid(self, nx: int, ny: int) -> np.ndarray:
        """Internal helper to evaluate grid."""
        xs = np.linspace(self.x_min, self.x_max, nx + 1)
        ys = np.linspace(self.y_min, self.y_max, ny + 1)
        try:
            X, Y = np.meshgrid(xs, ys, indexing='ij')
            grid = np.asarray(self.constraint_func(X, Y), dtype=np.float64)
            if grid.shape == (nx + 1, ny + 1):
                return grid
        except (TypeError, ValueError, ZeroDivisionError, ArithmeticError, OverflowError):
            pass
        grid = np.zeros((nx + 1, ny + 1), dtype=np.float64)
        for i, xv in enumerate(xs):
            for j, yv in enumerate(ys):
                try:
                    grid[i, j] = self.constraint_func(xv, yv)
                except (TypeError, ValueError, ZeroDivisionError, ArithmeticError, OverflowError):
                    grid[i, j] = np.nan
        return grid

    _CONTOUR_MASK_EDGES = {
        1: ((3, 0),), 14: ((3, 0),),
        2: ((0, 1),), 13: ((0, 1),),
        3: ((3, 1),), 12: ((3, 1),),
        4: ((1, 2),), 11: ((1, 2),),
        5: ((3, 2), (0, 1)),
        6: ((0, 2),), 9: ((0, 2),),
        7: ((3, 2),), 8: ((3, 2),),
        10: ((3, 0), (1, 2)),
    }

    def _cell_contour_pts(self, i: int, j: int, x0: float, x1: float, y0: float, y1: float, vals: Tuple[float, float, float, float]) -> tuple:
        """Internal helper to cell contour pts."""
        v0, v1, v2, v3 = vals
        return (
            (self._interpolate_edge((x0, y0), (x1, y0), v0, v1), ("H", i, j)),
            (self._interpolate_edge((x1, y0), (x1, y1), v1, v2), ("V", i + 1, j)),
            (self._interpolate_edge((x0, y1), (x1, y1), v3, v2), ("H", i, j + 1)),
            (self._interpolate_edge((x0, y0), (x0, y1), v0, v3), ("V", i, j)),
        )

    def _extract_grid_segments(self, grid: np.ndarray, nx: int, ny: int) -> list:
        """Internal helper to extract grid segments."""
        dx = (self.x_max - self.x_min) / float(nx)
        dy = (self.y_max - self.y_min) / float(ny)
        segments = []
        for i in range(nx):
            x0, x1 = self.x_min + i * dx, self.x_min + (i + 1) * dx
            for j in range(ny):
                y0, y1 = self.y_min + j * dy, self.y_min + (j + 1) * dy
                v0, v1, v2, v3 = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
                if not (math.isfinite(v0) and math.isfinite(v1) and math.isfinite(v2) and math.isfinite(v3)):
                    continue
                mask = (1 if v0 > 0 else 0) | ((1 if v1 > 0 else 0) << 1) | ((1 if v2 > 0 else 0) << 2) | ((1 if v3 > 0 else 0) << 3)
                pairs = self._CONTOUR_MASK_EDGES.get(mask)
                if not pairs:
                    continue
                pts = self._cell_contour_pts(i, j, x0, x1, y0, y1, (v0, v1, v2, v3))
                for a_idx, b_idx in pairs:
                    segments.append((pts[a_idx], pts[b_idx]))
        return segments

    @staticmethod
    def _extend_contour_chain(
        segments: list, edge_to_segs: dict, visited: List[bool],
        chain_pts: deque, start_key, prepend: bool
    ):
        """Greedily walks connected contour segments from `start_key` in one direction."""
        key = start_key
        while True:
            advanced = False
            for next_s_idx, end_idx in edge_to_segs.get(key, ()):
                if not visited[next_s_idx]:
                    visited[next_s_idx] = True
                    (np0, nk0), (np1, nk1) = segments[next_s_idx]
                    other_pt, other_key = (np1, nk1) if end_idx == 0 else (np0, nk0)
                    if prepend:
                        chain_pts.appendleft(other_pt)
                    else:
                        chain_pts.append(other_pt)
                    key = other_key
                    advanced = True
                    break
            if not advanced:
                break
        return key

    @classmethod
    def _chain_contour_segments(cls, segments: list) -> List[List[Tuple[float, float]]]:
        """Internal helper to chain contour segments."""
        if not segments:
            return []
        edge_to_segs = {}
        for s_idx, ((_, ka), (_, kb)) in enumerate(segments):
            edge_to_segs.setdefault(ka, []).append((s_idx, 0))
            edge_to_segs.setdefault(kb, []).append((s_idx, 1))

        visited = [False] * len(segments)
        chains = []
        for s_idx in range(len(segments)):
            if visited[s_idx]:
                continue
            visited[s_idx] = True
            (p0, k0), (p1, k1) = segments[s_idx]
            chain_pts = deque([p0, p1])
            head_key = cls._extend_contour_chain(segments, edge_to_segs, visited, chain_pts, k1, prepend=False)
            tail_key = cls._extend_contour_chain(segments, edge_to_segs, visited, chain_pts, k0, prepend=True)
            chain_list = list(chain_pts)
            if len(chain_list) >= 2:
                if head_key == tail_key:
                    chain_list[-1] = chain_list[0]
                chains.append(chain_list)
        return chains

    def _extract_locus_contours(self):
        """Internal helper to extract locus contours."""
        nx = ny = self.resolution
        grid = self._evaluate_grid(nx, ny)
        segments = self._extract_grid_segments(grid, nx, ny)
        chains = self._chain_contour_segments(segments)
        self.contours = chains
        self.ordered_points = chains[0] if chains else []

    def _draw_contour_chain(
        self, camera, surface: Surface, chain: List[Tuple[float, float]],
        paint: skia.Paint, anim: Tuple[float, float, float, float, bool],
    ):
        """Internal helper to draw contour chain."""
        line_w, curve_alpha, graph_prog, sc, is_disapp = anim
        canvas = surface.canvas
        col_a = int(round(curve_alpha * 255.0))
        col_r, col_g, col_b = int(self.color[0]), int(self.color[1]), int(self.color[2])
        if len(chain) < 2:
            return
        pts = [self.coords_to_px_float(px, py, camera, surface=surface) for px, py in chain]
        if is_disapp:
            draw_pts = pts
        else:
            eased_gp = (graph_prog * graph_prog * (3.0 - 2.0 * graph_prog)) if graph_prog < 1.0 else 1.0
            float_idx = (len(pts) - 1) * eased_gp
            idx0 = int(float_idx)
            frac = float_idx - idx0
            draw_pts = pts[:idx0 + 1]
            if frac > 0 and idx0 < len(pts) - 1:
                ex = pts[idx0][0] + (pts[idx0 + 1][0] - pts[idx0][0]) * frac
                ey = pts[idx0][1] + (pts[idx0 + 1][1] - pts[idx0][1]) * frac
                draw_pts.append((ex, ey))
        if len(draw_pts) < 2:
            return

        path = skia.Path()
        path.moveTo(float(draw_pts[0][0]), float(draw_pts[0][1]))
        if len(draw_pts) == 2:
            path.lineTo(float(draw_pts[1][0]), float(draw_pts[1][1]))
        else:
            for i in range(len(draw_pts) - 1):
                p0, p1 = draw_pts[i], draw_pts[i + 1]
                path.quadTo(float(p0[0]), float(p0[1]), float((p0[0] + p1[0]) * 0.5), float((p0[1] + p1[1]) * 0.5))
            path.lineTo(float(draw_pts[-1][0]), float(draw_pts[-1][1]))

        is_closed = (chain[0][0] - chain[-1][0]) ** 2 + (chain[0][1] - chain[-1][1]) ** 2 < 1e-5
        if is_closed and graph_prog >= 1.0:
            path.close()

        if self.glow:
            bloom_paint = skia.Paint(paint)
            bloom_paint.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(line_w * 1.5)))
            bloom_paint.setAlpha(int(round(col_a * 0.45)))
            canvas.drawPath(path, bloom_paint)
        canvas.drawPath(path, paint)

        if not is_disapp and 0.0 < graph_prog < 1.0 and len(chain) >= 10:
            hx, hy = float(draw_pts[-1][0]), float(draw_pts[-1][1])
            r = max(3.5, float(4.5 * sc))
            canvas.drawCircle(hx, hy, r * 2.2, skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style, Color=skia.ColorSetARGB(int(round(curve_alpha * 70.0)), col_r, col_g, col_b)))
            canvas.drawCircle(hx, hy, r, skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style, Color=skia.ColorSetARGB(int(round(curve_alpha * 255.0)), col_r, col_g, col_b)))
            canvas.drawCircle(hx, hy, max(1.5, r * 0.45), skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style, Color=skia.ColorSetARGB(int(round(curve_alpha * 255.0)), 255, 255, 255)))

    def draw(self, surface: Surface, camera=None):
        """Renders the implicit equation / locus contour onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        self._sync_auto_progress(surface)
        self._current_surface = surface
        super().draw(surface, camera)

        graph_prog = self._get_graph_prog()
        if graph_prog <= 0.0 or not self.contours:
            return

        is_disapp = self._is_disappearing
        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        curve_alpha = (self.opacity / 255.0) * (graph_prog if is_disapp else 1.0)
        if curve_alpha <= 0.0:
            return

        line_w = max(2.0, float(self.line_width * sc))
        col_a = int(round(curve_alpha * 255.0))
        col_r, col_g, col_b = int(self.color[0]), int(self.color[1]), int(self.color[2])
        paint = skia.Paint(
            AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=line_w,
            Color=skia.ColorSetARGB(col_a, col_r, col_g, col_b),
            StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join,
        )

        tl_x, tl_y, w_px, h_px = self._compute_plot_rect(cx, cy, sc)
        clip_pad = max(4.0, float(3.0 * sc * 0.5 + 2.0))
        plot_clip = skia.Rect(float(tl_x - clip_pad), float(tl_y - clip_pad), float(tl_x + w_px + clip_pad), float(tl_y + h_px + clip_pad))

        surface.canvas.save()
        surface.canvas.clipRect(plot_clip)
        for chain in self.contours:
            self._draw_contour_chain(camera, surface, chain, paint, (line_w, curve_alpha, graph_prog, sc, is_disapp))
        surface.canvas.restore()


__all__ = ["Locus"]
