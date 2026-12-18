"""CPU Skia fallback helpers for GL2DRenderer when ModernGL is unavailable."""

import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import skia

from engine.core import Surface
from engine.utils.opts import expose_opts_signature, extract_opts

__all__ = [
    "_GL2DCpuFallbackMixin",
    "_POLYGON_OPT_DEFAULTS",
    "_SDF_OPT_DEFAULTS",
]

_SDF_OPT_DEFAULTS: Dict[str, Any] = {
    "fill_color": None,
    "fill_alpha": 1.0,
    "stroke_color": None,
    "stroke_width": 0.0,
    "stroke_alpha": 1.0,
    "background_stroke_color": None,
    "background_stroke_width": 0.0,
    "background_stroke_alpha": 0.0,
    "gradient": None,
    "gradient_angle": 90.0,
    "rotation": 0.0,
    "sweep_angles": None,
    "sheen_factor": 0.0,
    "sheen_direction": (0.0, -1.0),
}

_POLYGON_OPT_DEFAULTS: Dict[str, Any] = {
    "fill_color": None,
    "fill_alpha": 1.0,
    "stroke_color": None,
    "stroke_width": 0.0,
    "stroke_alpha": 1.0,
    "background_stroke_color": None,
    "background_stroke_width": 0.0,
    "background_stroke_alpha": 0.0,
    "closed": True,
    "pixel_coords": False,
    "join_style": "miter",
    "gradient": None,
    "gradient_angle": 90.0,
}


def _cpu_make_paint(
    style: Any,
    color: Optional[Tuple[int, int, int]],
    alpha: float,
    stroke_w: float = 0.0,
    gradient: Any = None,
    gradient_angle: float = 90.0,
    bounds: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
) -> skia.Paint:
    """Builds a Skia paint for CPU fallback SDF rendering."""
    cx, cy, width, height = bounds
    p = skia.Paint(AntiAlias=True)
    p.setStyle(style)
    a_int = int(max(0.0, min(1.0, alpha)) * 255)
    if gradient and style == skia.Paint.kFill_Style:
        c1 = skia.ColorSetARGB(a_int, int(gradient[0][0]), int(gradient[0][1]), int(gradient[0][2]))
        c2 = skia.ColorSetARGB(a_int, int(gradient[1][0]), int(gradient[1][1]), int(gradient[1][2]))
        ang_rad = math.radians(gradient_angle)
        dx, dy = math.cos(ang_rad) * width * 0.5, math.sin(ang_rad) * height * 0.5
        p.setShader(skia.GradientShader.MakeLinear(
            points=[skia.Point(cx - dx, cy - dy), skia.Point(cx + dx, cy + dy)],
            colors=[c1, c2],
        ))
    elif color is not None:
        p.setColor(skia.ColorSetARGB(a_int, int(color[0]), int(color[1]), int(color[2])))
    if stroke_w > 0:
        p.setStrokeWidth(float(stroke_w))
    return p


def _cpu_draw_round_rect(
    canvas: skia.Canvas,
    cx: float,
    cy: float,
    geom_params: Tuple[float, float, float, float],
    paint: skia.Paint,
) -> None:
    """Draws an aligned rectangle or rounded rectangle on a Skia canvas."""
    w, h, cr = float(geom_params[0]), float(geom_params[1]), float(geom_params[2])
    rect = skia.Rect(cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5)
    if paint.getStyle() == skia.Paint.kStroke_Style:
        half_sw = paint.getStrokeWidth() * 0.5
        rect = rect.makeInset(half_sw, half_sw)
        cr = max(0.0, cr - half_sw)
    if cr > 0.0:
        canvas.drawRoundRect(rect, cr, cr, paint)
    else:
        canvas.drawRect(rect, paint)


def _cpu_draw_arc(
    canvas: skia.Canvas,
    cx: float,
    cy: float,
    radius: float,
    paint: skia.Paint,
    stroke_width: float,
    sweep_angles: Optional[Tuple[float, float]],
) -> None:
    """Draws a stroked circular arc on a CPU Skia canvas."""
    s_deg = sweep_angles[0] if sweep_angles else 0.0
    sw_deg = sweep_angles[1] if sweep_angles else 360.0
    arc_p = skia.Paint(paint)
    arc_p.setStyle(skia.Paint.kStroke_Style)
    if stroke_width > 0:
        arc_p.setStrokeWidth(float(stroke_width))
    canvas.drawArc(skia.Rect(cx - radius, cy - radius, cx + radius, cy + radius), -s_deg, -sw_deg, False, arc_p)


def _cpu_draw_glow_dot(
    canvas: skia.Canvas,
    cx: float,
    cy: float,
    geom_params: Tuple[float, float, float, float],
    halo_color: Tuple[int, int, int],
    alpha: float,
) -> None:
    """Draws CPU Skia fallback for ``shape_type == 5`` (Glow Dot)."""
    a_val = max(0.0, min(1.0, float(alpha)))
    if a_val <= 1e-4:
        return
    r_core = max(0.5, float(geom_params[0]))
    r_halo = max(r_core + 1.0, float(geom_params[1]))
    hr, hg, hb = int(halo_color[0]), int(halo_color[1]), int(halo_color[2])
    mid_stop = min(0.95, max(0.05, r_core / r_halo))
    sh = skia.GradientShader.MakeRadial(
        skia.Point(cx, cy),
        r_halo,
        [
            skia.ColorSetARGB(int(round(255.0 * a_val)), 255, 255, 255),
            skia.ColorSetARGB(int(round(216.0 * a_val)), hr, hg, hb),
            skia.ColorSetARGB(0, hr, hg, hb),
        ],
        [0.0, mid_stop, 1.0],
        skia.TileMode.kClamp,
    )
    canvas.drawCircle(cx, cy, r_halo, skia.Paint(Shader=sh, AntiAlias=True))
    core_p = skia.Paint(Color=skia.ColorSetARGB(int(round(255.0 * a_val)), 255, 255, 255), AntiAlias=True)
    canvas.drawCircle(cx, cy, r_core, core_p)


def _cpu_draw_exterior_bloom(
    canvas: skia.Canvas,
    cx: float,
    cy: float,
    geom_params: Tuple[float, float, float, float],
    color: Tuple[int, int, int],
    alpha: float,
    glow_radius: float,
) -> None:
    """Draws CPU Skia fallback for ``shape_type == 6`` (strictly exterior fuzzy bloom)."""
    a_val = max(0.0, min(1.0, float(alpha)))
    gr = float(glow_radius) if float(glow_radius) > 0.0 else max(1.0, float(geom_params[3]))
    if a_val <= 1e-4 or gr <= 0.0:
        return
    cr, cg, cb = int(color[0]), int(color[1]), int(color[2])
    sigma = max(1.0, gr * 0.42)
    outer_expand = gr * 0.5
    bloom_p = skia.Paint(
        Color=skia.ColorSetARGB(int(round(220.0 * a_val)), cr, cg, cb),
        ImageFilter=skia.ImageFilters.Blur(sigma, sigma),
        AntiAlias=True,
    )
    clear_p = skia.Paint(BlendMode=skia.BlendMode.kClear, AntiAlias=True)

    canvas.saveLayer(None, None)
    if float(geom_params[1]) <= 0.0:
        rad = max(0.5, float(geom_params[0]))
        canvas.drawCircle(cx, cy, rad + outer_expand, bloom_p)
        canvas.drawCircle(cx, cy, rad, clear_p)
    else:
        w, h, corner_r = float(geom_params[0]), float(geom_params[1]), max(0.0, float(geom_params[2]))
        base_rect = skia.Rect(cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5)
        out_rect = base_rect.makeOutset(outer_expand, outer_expand)
        if corner_r > 0.0:
            canvas.drawRoundRect(out_rect, corner_r + outer_expand, corner_r + outer_expand, bloom_p)
            canvas.drawRoundRect(base_rect, corner_r, corner_r, clear_p)
        else:
            canvas.drawRect(out_rect, bloom_p)
            canvas.drawRect(base_rect, clear_p)
    canvas.restore()


def _cpu_draw_shape(
    canvas: skia.Canvas,
    cx: float,
    cy: float,
    shape_type: int,
    geom_params: Tuple[float, float, float, float],
    paint: skia.Paint,
    stroke_width: float,
    sweep_angles: Optional[Tuple[float, float]],
) -> None:
    """Dispatches a single SDF shape primitive to CPU Skia drawing primitives."""
    if shape_type == 0:
        canvas.drawCircle(cx, cy, float(geom_params[0]), paint)
        return
    if shape_type == 1:
        _cpu_draw_round_rect(canvas, cx, cy, geom_params, paint)
        return
    if shape_type == 2:
        r_in, r_out = float(geom_params[0]), float(geom_params[1])
        ring_p = skia.Paint(paint)
        ring_p.setStyle(skia.Paint.kStroke_Style)
        ring_p.setStrokeWidth(max(1.0, r_out - r_in))
        canvas.drawCircle(cx, cy, (r_in + r_out) * 0.5, ring_p)
        return
    if shape_type == 3:
        _cpu_draw_arc(canvas, cx, cy, float(geom_params[0]), paint, stroke_width, sweep_angles)
        return
    if shape_type == 4:
        a, b = float(geom_params[0]), float(geom_params[1])
        canvas.drawOval(skia.Rect(cx - a, cy - b, cx + a, cy + b), paint)
        return
    c_val = paint.getColor()
    rgb = (skia.ColorGetR(c_val), skia.ColorGetG(c_val), skia.ColorGetB(c_val))
    alpha = skia.ColorGetA(c_val) / 255.0
    if shape_type == 5:
        _cpu_draw_glow_dot(canvas, cx, cy, geom_params, rgb, alpha)
        return
    if shape_type == 6:
        _cpu_draw_exterior_bloom(canvas, cx, cy, geom_params, rgb, alpha, stroke_width)


class _GL2DCpuFallbackMixin:
    """Provides transparent Skia CPU raster fallbacks for GL2DRenderer."""

    def _render_sdf_cpu(
        self,
        width: int,
        height: int,
        shape_type: int,
        geom_params: Tuple[float, float, float, float],
        **opts: Any,
    ) -> Surface:
        """CPU Skia fallback for ``render_sdf``."""
        st = extract_opts(opts, _SDF_OPT_DEFAULTS, "_render_sdf_cpu")
        surf = Surface(width, height, transparent=True)
        canvas = surf.canvas
        cx, cy = width * 0.5, height * 0.5
        bounds = (cx, cy, float(width), float(height))

        canvas.save()
        if abs(st["rotation"]) > 1e-4:
            canvas.translate(cx, cy)
            canvas.rotate(math.degrees(st["rotation"]))
            canvas.translate(-cx, -cy)

        if shape_type == 5:
            halo_col = st["stroke_color"] or st["fill_color"] or (255, 255, 255)
            _cpu_draw_glow_dot(canvas, cx, cy, geom_params, halo_col[:3], st["fill_alpha"])
            canvas.restore()
            return surf

        if shape_type == 6:
            bloom_col = st["stroke_color"] or st["fill_color"] or (255, 255, 255)
            _cpu_draw_exterior_bloom(canvas, cx, cy, geom_params, bloom_col[:3], st["stroke_alpha"], st["stroke_width"])
            canvas.restore()
            return surf

        if st["background_stroke_color"] and st["background_stroke_width"] > 0 and st["background_stroke_alpha"] > 0:
            bg_p = _cpu_make_paint(skia.Paint.kStroke_Style, st["background_stroke_color"], st["background_stroke_alpha"], st["background_stroke_width"], bounds=bounds)
            _cpu_draw_shape(canvas, cx, cy, shape_type, geom_params, bg_p, st["stroke_width"], st["sweep_angles"])

        if (st["fill_color"] or st["gradient"]) and st["fill_alpha"] > 0 and shape_type != 3:
            fill_p = _cpu_make_paint(skia.Paint.kFill_Style, st["fill_color"], st["fill_alpha"], gradient=st["gradient"], gradient_angle=st["gradient_angle"], bounds=bounds)
            _cpu_draw_shape(canvas, cx, cy, shape_type, geom_params, fill_p, st["stroke_width"], st["sweep_angles"])

        if st["stroke_color"] and st["stroke_width"] > 0 and st["stroke_alpha"] > 0:
            str_p = _cpu_make_paint(skia.Paint.kStroke_Style, st["stroke_color"], st["stroke_alpha"], st["stroke_width"], bounds=bounds)
            _cpu_draw_shape(canvas, cx, cy, shape_type, geom_params, str_p, st["stroke_width"], st["sweep_angles"])

        canvas.restore()
        return surf

    expose_opts_signature(_render_sdf_cpu, _SDF_OPT_DEFAULTS)

    def _render_polygon_cpu(
        self,
        width: int,
        height: int,
        vertices: List[Tuple[float, float]],
        **opts: Any,
    ) -> Surface:
        """CPU Skia fallback for ``render_polygon``."""
        st = extract_opts(opts, _POLYGON_OPT_DEFAULTS, "_render_polygon_cpu")
        surf = Surface(width, height, transparent=True)
        if not vertices or len(vertices) < 2:
            return surf
        ox, oy = (0.0, 0.0) if st["pixel_coords"] else (width * 0.5, height * 0.5)
        pts = [(float(p[0]) + ox, float(p[1]) + oy) for p in vertices]
        path = skia.Path()
        path.moveTo(pts[0][0], pts[0][1])
        for px, py in pts[1:]:
            path.lineTo(px, py)
        if st["closed"]:
            path.close()

        join_map = {
            "miter": skia.Paint.kMiter_Join,
            "round": skia.Paint.kRound_Join,
            "bevel": skia.Paint.kBevel_Join,
        }
        sk_join = join_map.get(str(st["join_style"]).lower(), skia.Paint.kMiter_Join)
        stroke_width = float(st["stroke_width"])

        bg_c, bg_w, bg_a = st["background_stroke_color"], float(st["background_stroke_width"]), float(st["background_stroke_alpha"])
        if bg_c and bg_w > 0.0 and bg_a > 0.0:
            bga = int(max(0.0, min(1.0, bg_a)) * 255)
            bg_p = skia.Paint(
                AntiAlias=True,
                StrokeWidth=float(stroke_width + bg_w * 2.0),
                Color=skia.ColorSetARGB(bga, int(bg_c[0]), int(bg_c[1]), int(bg_c[2])),
                StrokeJoin=sk_join,
                StrokeCap=skia.Paint.kRound_Cap,
            )
            bg_p.setStyle(skia.Paint.kStroke_Style)
            surf.canvas.drawPath(path, bg_p)

        gradient = st["gradient"]
        fill_color, fill_alpha = st["fill_color"], st["fill_alpha"]
        if (fill_color or gradient) and fill_alpha > 0 and st["closed"] and len(pts) >= 3:
            fa = int(max(0.0, min(1.0, fill_alpha)) * 255)
            fill_p = skia.Paint(AntiAlias=True)
            fill_p.setStyle(skia.Paint.kFill_Style)
            if gradient:
                c1 = skia.ColorSetARGB(fa, int(gradient[0][0]), int(gradient[0][1]), int(gradient[0][2]))
                c2 = skia.ColorSetARGB(fa, int(gradient[1][0]), int(gradient[1][1]), int(gradient[1][2]))
                ang_rad = math.radians(float(st["gradient_angle"]))
                cx, cy = width * 0.5, height * 0.5
                dx, dy = math.cos(ang_rad) * width * 0.5, math.sin(ang_rad) * height * 0.5
                fill_p.setShader(skia.GradientShader.MakeLinear(points=[skia.Point(cx - dx, cy - dy), skia.Point(cx + dx, cy + dy)], colors=[c1, c2]))
            elif fill_color:
                fill_p.setColor(skia.ColorSetARGB(fa, int(fill_color[0]), int(fill_color[1]), int(fill_color[2])))
            surf.canvas.drawPath(path, fill_p)

        stroke_color, stroke_alpha = st["stroke_color"], st["stroke_alpha"]
        if stroke_color and stroke_width > 0 and stroke_alpha > 0:
            sa = int(max(0.0, min(1.0, stroke_alpha)) * 255)
            stroke_p = skia.Paint(
                AntiAlias=True, StrokeWidth=stroke_width,
                Color=skia.ColorSetARGB(sa, int(stroke_color[0]), int(stroke_color[1]), int(stroke_color[2])),
                StrokeJoin=sk_join, StrokeCap=skia.Paint.kRound_Cap,
            )
            stroke_p.setStyle(skia.Paint.kStroke_Style)
            surf.canvas.drawPath(path, stroke_p)
        return surf

    expose_opts_signature(_render_polygon_cpu, _POLYGON_OPT_DEFAULTS)

    def _render_mesh_triangles_cpu(
        self,
        width: int,
        height: int,
        triangles: np.ndarray,
        solid_color: Optional[Tuple[Any, ...]] = None,
    ) -> Surface:
        """CPU Skia fallback for ``render_mesh_triangles``."""
        surf = Surface(width, height, transparent=True)
        if len(triangles) == 0:
            return surf
        hw, hh = width * 0.5, height * 0.5
        for t_idx in range(len(triangles) // 3):
            v0, v1, v2 = triangles[t_idx * 3], triangles[t_idx * 3 + 1], triangles[t_idx * 3 + 2]
            if solid_color is not None:
                r, g, b = solid_color[:3]
                a = solid_color[3] if len(solid_color) > 3 else 1.0
            else:
                r, g, b, a = int(v0[2] * 255), int(v0[3] * 255), int(v0[4] * 255), float(v0[5])
            poly_path = skia.Path()
            poly_path.moveTo(float(v0[0] + hw), float(v0[1] + hh))
            poly_path.lineTo(float(v1[0] + hw), float(v1[1] + hh))
            poly_path.lineTo(float(v2[0] + hw), float(v2[1] + hh))
            poly_path.close()
            paint = skia.Paint(AntiAlias=True)
            paint.setStyle(skia.Paint.kFill_Style)
            paint.setColor(skia.ColorSetARGB(int(max(0.0, min(1.0, a)) * 255), int(r), int(g), int(b)))
            surf.canvas.drawPath(poly_path, paint)
        return surf

    def _draw_colored_ribbon_segments(
        self,
        canvas: skia.Canvas,
        points: List[Tuple[float, float]],
        point_colors: List[Tuple[int, ...]],
        thickness: float,
        a_int: int,
    ) -> None:
        """Draws per-segment colored curve ribbon strokes on CPU Skia canvas."""
        paint = skia.Paint(
            AntiAlias=True, StrokeWidth=float(thickness),
            StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join,
        )
        paint.setStyle(skia.Paint.kStroke_Style)
        for i in range(len(points) - 1):
            c = point_colors[i]
            pa = int(a_int * (c[3] / 255.0)) if len(c) > 3 else a_int
            paint.setColor(skia.ColorSetARGB(pa, int(c[0]), int(c[1]), int(c[2])))
            canvas.drawLine(float(points[i][0]), float(points[i][1]), float(points[i + 1][0]), float(points[i + 1][1]), paint)

    def _render_curve_ribbon_cpu(
        self,
        width: int,
        height: int,
        points: List[Tuple[float, float]],
        thickness: float = 2.0,
        color: Optional[Tuple[int, int, int]] = (255, 255, 255),
        alpha: float = 1.0,
        glow: bool = False,
        point_colors: Any = None,
    ) -> Surface:
        """CPU Skia fallback for ``render_curve_ribbon``."""
        surf = Surface(width, height, transparent=True)
        if not points or len(points) < 2:
            return surf
        a_int = int(max(0.0, min(1.0, alpha)) * 255)
        if point_colors is not None and len(point_colors) >= len(points):
            self._draw_colored_ribbon_segments(surf.canvas, points, point_colors, thickness * (1.8 if glow else 1.0), a_int)
            return surf

        path = skia.Path()
        path.moveTo(float(points[0][0]), float(points[0][1]))
        for p in points[1:]:
            path.lineTo(float(p[0]), float(p[1]))

        r, g, b = (int(v) for v in (color or (255, 255, 255))[:3])
        if glow:
            glow_paint = skia.Paint(
                AntiAlias=True, StrokeWidth=float(thickness * 3.0),
                Color=skia.ColorSetARGB(int(a_int * 0.35), r, g, b),
                StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join,
                ImageFilter=skia.ImageFilters.Blur(float(thickness * 1.5), float(thickness * 1.5)),
            )
            glow_paint.setStyle(skia.Paint.kStroke_Style)
            surf.canvas.drawPath(path, glow_paint)

        core_paint = skia.Paint(
            AntiAlias=True, StrokeWidth=float(thickness), Color=skia.ColorSetARGB(a_int, r, g, b),
            StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join,
        )
        core_paint.setStyle(skia.Paint.kStroke_Style)
        surf.canvas.drawPath(path, core_paint)
        return surf

    def _render_area_fill_cpu(
        self,
        width: int,
        height: int,
        curve_points: List[Tuple[float, float]],
        baseline_y: float = 0.0,
        fill_colors: Any = (0, 200, 255),
        fill_alpha: float = 0.3,
    ) -> Surface:
        """CPU Skia fallback for ``render_area_fill``."""
        surf = Surface(width, height, transparent=True)
        if not curve_points or len(curve_points) < 2:
            return surf
        path = skia.Path()
        path.moveTo(float(curve_points[0][0]), float(baseline_y))
        for p in curve_points:
            path.lineTo(float(p[0]), float(p[1]))
        path.lineTo(float(curve_points[-1][0]), float(baseline_y))
        path.close()
        fa = int(max(0.0, min(1.0, fill_alpha)) * 255)
        c = fill_colors[0] if isinstance(fill_colors, list) and fill_colors else fill_colors
        paint = skia.Paint(AntiAlias=True)
        paint.setStyle(skia.Paint.kFill_Style)
        paint.setColor(skia.ColorSetARGB(fa, int(c[0]), int(c[1]), int(c[2])))
        surf.canvas.drawPath(path, paint)
        return surf
