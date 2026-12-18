"""Skia paint factories and ModernGL/Skia polygon fill & stroke rendering mixin for 2D shapes."""

import math
from typing import List, Optional, Sequence, Tuple
import skia

from engine.core import Surface, _parse_color
from engine.shaders import get_shared_gl2d_renderer
from engine.utils.math import clamp as _clamp
from ._geom_helpers import _Draw2DFrame, draw_point_marker


class _Shape2DStyleMixin:
    """Provides Skia paint construction and ModernGL/Skia polygon stroke + fill rendering."""

    def _draw_closed_vertex_markers(
        self, surface: Surface, poly: Sequence[Tuple[float, float]],
        sw: float, sc: float, stroke_a: int, ep_shape: float,
    ) -> None:
        """Draws vertex dot markers sequentially as the closed polygon perimeter is traced."""
        n = len(poly)
        if n == 0:
            return
        pt_r = max(3.5 * sc, sw * 1.25)
        col_v = (*self.stroke_color, stroke_a) if self.stroke_color else (255, 255, 255, stroke_a)
        edge_lens = [math.hypot(poly[(i + 1) % n][0] - poly[i][0], poly[(i + 1) % n][1] - poly[i][1]) for i in range(n)]
        total_len = sum(edge_lens)
        cum = 0.0
        for i in range(n):
            f_i = (cum / total_len) if total_len > 0 else (i / float(n))
            if ep_shape >= f_i:
                dt = _clamp((ep_shape - f_i) / 0.04) if ep_shape < 0.999 else 1.0
                draw_point_marker(surface, (poly[i][0], poly[i][1]), pt_r * min(1.0, 0.6 + 0.4 * dt), col_v)
            cum += edge_lens[i]

    def _make_skia_fill_paint(
        self, fill_prog: float, x0: float, y0: float, x1: float, y1: float
    ) -> skia.Paint:
        """Builds a Skia fill Paint with optional linear gradient."""
        alpha_01 = (self._fill_alpha() / 255.0) * fill_prog
        paint = skia.Paint(Color=_parse_color(self.fill_color, alpha_01), Style=skia.Paint.kFill_Style, AntiAlias=True)
        if self.gradient and len(self.gradient) >= 2:
            paint.setShader(skia.GradientShader.MakeLinear(
                [skia.Point(float(x0), float(y0)), skia.Point(float(x1), float(y1))],
                [_parse_color(self.gradient[0], alpha_01), _parse_color(self.gradient[1], alpha_01)],
            ))
        return paint

    def _make_skia_bg_paint(self, sc: float, sharp_corners: bool = False) -> Optional[skia.Paint]:
        """Builds a Skia background/glow stroke Paint if enabled."""
        if not (self.background_stroke_width > 0 and self.background_stroke_opacity > 0):
            return None
        kwargs = dict(
            Color=_parse_color(self.background_stroke_color, self.background_stroke_opacity * (self.opacity / 255.0)),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=float(self.background_stroke_width * sc),
            AntiAlias=True,
        )
        if sharp_corners:
            kwargs.update(StrokeCap=skia.Paint.kButt_Cap, StrokeJoin=skia.Paint.kMiter_Join, StrokeMiter=14.0)
        paint = skia.Paint(**kwargs)
        if self.dash_stroke:
            paint.setPathEffect(skia.DashPathEffect.Make([float(self.dash_length * sc), float(self.dash_gap * sc)], 0.0))
        return paint

    def _make_skia_stroke_paint(
        self, sw: float, sc: float, stroke_prog: float, ep_shape: float, sharp_corners: bool = False
    ) -> skia.Paint:
        """Builds a Skia primary stroke Paint with optional dash pattern."""
        stroke_alpha_01 = (self._stroke_alpha() / 255.0) * (min(1.0, stroke_prog * 10.0) if ep_shape < 0.999 else 1.0)
        kwargs = dict(
            Color=_parse_color(self.stroke_color, stroke_alpha_01),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=float(sw),
            AntiAlias=True,
        )
        if sharp_corners:
            kwargs.update(StrokeCap=skia.Paint.kButt_Cap, StrokeJoin=skia.Paint.kMiter_Join, StrokeMiter=14.0)
        paint = skia.Paint(**kwargs)
        if self.dash_stroke:
            paint.setPathEffect(skia.DashPathEffect.Make([float(self.dash_length * sc), float(self.dash_gap * sc)], 0.0))
        return paint

    def _draw_polygon_body_gl(
        self,
        frame: _Draw2DFrame,
        box_size: Tuple[int, int],
        rot_pts: List[Tuple[float, float]],
        seg: List[Tuple[float, float]],
    ) -> bool:
        """ModernGL sheen path for polygon body; returns True when rendering succeeded."""
        gl2d = get_shared_gl2d_renderer(require=False)
        if gl2d is None:
            return False
        W, H = box_size
        surface, cx, cy, sc, sw = frame.surface, frame.cx, frame.cy, frame.sc, frame.sw
        if frame.stroke_prog >= 0.999:
            gl_surf = gl2d.render_polygon(
                width=max(1, W), height=max(1, H), vertices=rot_pts,
                fill_color=self.fill_color if (frame.has_fill and frame.fill_prog > 0.001) else None,
                fill_alpha=(self._fill_alpha() / 255.0) * frame.fill_prog,
                stroke_color=self.stroke_color,
                stroke_width=float(sw) if self.stroke_width > 0 else 0.0,
                stroke_alpha=(self._stroke_alpha() / 255.0),
                background_stroke_color=self.background_stroke_color,
                background_stroke_width=float(self.background_stroke_width * sc),
                background_stroke_alpha=self.background_stroke_opacity * (self.opacity / 255.0),
                closed=True,
            )
            if gl_surf is not None:
                surface.blit(gl_surf, (cx - W * 0.5, cy - H * 0.5))
                return True
            return False

        rendered = False
        if frame.has_fill and frame.fill_prog > 0.001:
            gl_fill = gl2d.render_polygon(
                width=max(1, W), height=max(1, H), vertices=rot_pts,
                fill_color=self.fill_color, fill_alpha=(self._fill_alpha() / 255.0) * frame.fill_prog,
                stroke_color=None, stroke_width=0.0, closed=True,
            )
            if gl_fill is not None:
                surface.blit(gl_fill, (cx - W * 0.5, cy - H * 0.5))
                rendered = True
        if self.stroke_color and frame.stroke_a > 2 and self.stroke_width > 0 and len(seg) >= 2:
            seg_ribbon = gl2d.render_curve_ribbon(
                width=max(1, W), height=max(1, H),
                points=[(p[0] - cx + W * 0.5, p[1] - cy + H * 0.5) for p in seg],
                thickness=float(sw), color=self.stroke_color,
                alpha=(self._stroke_alpha() / 255.0) * min(1.0, frame.stroke_prog * 10.0),
                join_style="miter",
            )
            if seg_ribbon is not None:
                surface.blit(seg_ribbon, (cx - W * 0.5, cy - H * 0.5))
                rendered = True
        return rendered

    def _draw_polygon_body_skia(
        self,
        frame: _Draw2DFrame,
        poly: List[Tuple[float, float]],
        seg: List[Tuple[float, float]],
    ) -> None:
        """Skia path fallback for polygon fill, background glow, and mitered stroke."""
        sk_canvas = frame.canvas
        sk_canvas.save()
        if frame.has_fill and frame.fill_a > 2:
            fill_paint = self._make_skia_fill_paint(
                frame.fill_prog,
                min(p[0] for p in poly), min(p[1] for p in poly),
                max(p[0] for p in poly), max(p[1] for p in poly),
            )
            path = skia.Path()
            path.moveTo(float(poly[0][0]), float(poly[0][1]))
            for p in poly[1:]:
                path.lineTo(float(p[0]), float(p[1]))
            path.close()
            sk_canvas.drawPath(path, fill_paint)

        if len(seg) >= 2:
            seg_path = skia.Path()
            seg_path.moveTo(float(seg[0][0]), float(seg[0][1]))
            for p in seg[1:]:
                seg_path.lineTo(float(p[0]), float(p[1]))
            if frame.stroke_prog >= 0.999:
                seg_path.close()
            if self.background_stroke_color:
                bg_paint = self._make_skia_bg_paint(frame.sc, sharp_corners=True)
                if bg_paint is not None:
                    sk_canvas.drawPath(seg_path, bg_paint)
            if self.stroke_color and frame.stroke_a > 2 and self.stroke_width > 0:
                stroke_paint = self._make_skia_stroke_paint(frame.sw, frame.sc, frame.stroke_prog, frame.stroke_prog, sharp_corners=True)
                sk_canvas.drawPath(seg_path, stroke_paint)
        sk_canvas.restore()

    def _draw_polygon_body(
        self,
        frame: _Draw2DFrame,
        box_size: Tuple[int, int],
        rot_pts: List[Tuple[float, float]],
        poly: List[Tuple[float, float]],
    ) -> None:
        """Unified GL / Skia polygon fill + sharp mitered outline + dashed/progressive stroke."""
        seg = self._interpolate_polyline(poly + [poly[0]], frame.stroke_prog)
        if self.sheen_factor > 0.0 and self.use_gl and not self.dash_stroke:
            if self._draw_polygon_body_gl(frame, box_size, rot_pts, seg):
                return
        self._draw_polygon_body_skia(frame, poly, seg)


__all__ = ["_Shape2DStyleMixin"]
