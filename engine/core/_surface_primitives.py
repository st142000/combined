"""2D vector geometry and text-drawing mixin for ``Surface``."""

import math
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import skia

from engine.utils.opts import resolve_addon
from engine.core._surface_glow import _norm_alpha, _parse_color
from engine.core.rect import Rect
from engine.utils.opts import expose_opts_signature, extract_opts

__all__ = ["_SurfacePrimitivesMixin"]

_DRAW_TEXT_OPT_DEFAULTS: Dict[str, Any] = {
    "shadow": False,
    "shadow_offset": (2, 2),
    "shadow_color": (0, 0, 0),
    "shadow_alpha": 0.5,
    "stroke_width": 0.0,
    "stroke_color": (0, 0, 0),
    "stroke_alpha": 1.0,
    "line_spacing": None,
    "bold": False,
    "italic": False,
}

_DRAW_TEXT_ON_PATH_OPT_DEFAULTS: Dict[str, Any] = {
    "v_offset": 0.0,
    "color": (255, 255, 255),
    "alpha": 1.0,
    "letter_spacing": 0.0,
    "reverse": False,
    "progress": 1.0,
    "shadow": False,
    "shadow_offset": (2.0, 2.0),
    "shadow_color": (0, 0, 0),
    "shadow_alpha": 0.5,
    "shadow_blur": 0.0,
    "stroke_width": 0.0,
    "stroke_color": (0, 0, 0),
    "stroke_alpha": 1.0,
    "bold": False,
    "italic": False,
}


def _parse_poly_points(args: Tuple[Any, ...], kwargs: Dict[str, Any], default_closed: bool) -> Tuple[Any, Any, float, bool, float]:
    """Parse polymorphic polygon or polyline arguments into ``(points, color, width, closed, alpha)``."""
    is_color_first = (
        len(args) >= 2 and isinstance(args[0], (tuple, list)) and len(args[0]) in (3, 4)
        and args[0] and not isinstance(args[0][0], (tuple, list, np.ndarray))
    )
    if is_color_first:
        color, points = args[0], args[1]
        width = float(args[2]) if len(args) >= 3 else float(kwargs.get("width", 0.0))
        closed = bool(args[3]) if len(args) >= 4 else bool(kwargs.get("closed", default_closed))
        alpha = float(args[4]) if len(args) >= 5 else float(kwargs.get("alpha", 1.0))
        return points, color, width, closed, alpha
    if len(args) >= 1:
        points = args[0]
        if len(args) >= 2 and isinstance(args[1], bool):
            closed = args[1]
            color = args[2] if len(args) >= 3 else kwargs.get("color", (255, 255, 255))
            width = float(args[3]) if len(args) >= 4 else float(kwargs.get("width", 0.0))
            alpha = float(args[4]) if len(args) >= 5 else float(kwargs.get("alpha", 1.0))
        else:
            color = args[1] if len(args) >= 2 else kwargs.get("color", (255, 255, 255))
            width = float(args[2]) if len(args) >= 3 else float(kwargs.get("width", 0.0))
            closed = bool(args[3]) if len(args) >= 4 else bool(kwargs.get("closed", default_closed))
            alpha = float(args[4]) if len(args) >= 5 else float(kwargs.get("alpha", 1.0))
        return points, color, width, closed, alpha
    return (
        kwargs.get("points", []),
        kwargs.get("color", (255, 255, 255)),
        float(kwargs.get("width", 0.0)),
        bool(kwargs.get("closed", default_closed)),
        float(kwargs.get("alpha", 1.0)),
    )


def _parse_ellipse_or_arc_args(args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Tuple[Any, Any]:
    """Resolve swapped or keyword-bound ``(rect, color)`` arguments for ellipse/arc calls."""
    rect, color = kwargs.get("rect", None), kwargs.get("color", kwargs.get("col", None))
    if len(args) == 1:
        return (args[0] if rect is None else rect), (color if color is not None else (255, 255, 255))
    if len(args) < 2:
        return (rect if rect is not None else (0, 0, 10, 10)), (color if color is not None else (255, 255, 255))
    a0, a1 = args[0], args[1]
    is_r0 = isinstance(a0, (Rect, skia.Rect)) or hasattr(a0, "to_skia")
    is_r1 = isinstance(a1, (Rect, skia.Rect)) or hasattr(a1, "to_skia")
    if is_r0:
        rect, color = a0, a1
    else:
        if is_r1:
            color, rect = a0, a1
        elif color is not None:
            rect = a0
        elif rect is not None:
            color = a0
        else:
            is_rc = isinstance(a0, (tuple, list)) and len(a0) == 4 and isinstance(a1, (tuple, list)) and len(a1) in (3, 4)
            rect, color = (a0, a1) if is_rc else (a1, a0)
    return (rect if rect is not None else (0, 0, 10, 10)), (color if color is not None else (255, 255, 255))


def _parse_circle_args(args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Tuple[float, float, float, Any, Any, Any]:
    """Resolve polymorphic circle center, radius, and optional positional styling."""
    if len(args) >= 3 and isinstance(args[0], (int, float)) and isinstance(args[1], (int, float)):
        return float(args[0]), float(args[1]), float(args[2]), (args[3] if len(args) >= 4 else None), (args[4] if len(args) >= 5 else None), (args[5] if len(args) >= 6 else None)
    if len(args) == 2 and isinstance(args[0], (int, float)) and isinstance(args[1], (int, float)):
        return float(args[0]), float(args[1]), float(kwargs.get("radius", kwargs.get("r", 10.0))), None, None, None
    if len(args) >= 3 and isinstance(args[1], (tuple, list)) and len(args[1]) == 2 and isinstance(args[2], (int, float)):
        return float(args[1][0]), float(args[1][1]), float(args[2]), args[0], (args[3] if len(args) >= 4 else None), (args[4] if len(args) >= 5 else None)
    if len(args) >= 2 and isinstance(args[0], (tuple, list)):
        return float(args[0][0]), float(args[0][1]), float(args[1]), (args[2] if len(args) >= 3 else None), (args[3] if len(args) >= 4 else None), (args[4] if len(args) >= 5 else None)
    if len(args) == 1 and isinstance(args[0], (tuple, list)):
        return float(args[0][0]), float(args[0][1]), float(kwargs.get("radius", kwargs.get("r", 10.0))), None, None, None
    ctr = kwargs.get("center", None)
    cx, cy = (float(ctr[0]), float(ctr[1])) if isinstance(ctr, (tuple, list)) else (float(kwargs.get("cx", kwargs.get("x", 0.0))), float(kwargs.get("cy", kwargs.get("y", 0.0))))
    return cx, cy, float(kwargs.get("radius", kwargs.get("r", 10.0))), None, None, None


def _resolve_rect_and_colors(
    rect: Union[Rect, Tuple[float, float, float, float]], color: Any, width: float, fill: Any, stroke: Any, stroke_width: Optional[float], kwargs: Dict[str, Any],
) -> Tuple[float, float, float, float, Any, Any, float]:
    """Normalize polymorphic rectangle geometry, fill color, stroke color, and stroke width."""
    if isinstance(color, (Rect, skia.Rect)) and not isinstance(rect, (Rect, skia.Rect)):
        rect, color = color, rect
    elif isinstance(color, (tuple, list)) and len(color) == 4 and isinstance(rect, (tuple, list)):
        if len(rect) == 3 or (len(rect) == 4 and any(v < 0 or v > 255 for v in color) and not any(v < 0 or v > 255 for v in rect)):
            rect, color = color, rect
    if isinstance(rect, skia.Rect):
        rx, ry, rw, rh = float(rect.x()), float(rect.y()), float(rect.width()), float(rect.height())
    else:
        rx, ry, rw, rh = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
    fill_col = fill if fill is not None else kwargs.get("fill", kwargs.get("bg", kwargs.get("background", None)))
    stroke_col = stroke if stroke is not None else kwargs.get("stroke", kwargs.get("border_color", kwargs.get("border", None)))
    sw_raw = stroke_width if stroke_width is not None else kwargs.get("stroke_width", kwargs.get("border_width", width))
    sw = float(sw_raw) if sw_raw is not None else 0.0
    if color is not None:
        if fill_col is None and stroke_col is None:
            if width > 0:
                stroke_col, sw = color, width
            else:
                fill_col = color
        elif fill_col is None and (width <= 0 or (stroke_col is not None and sw > 0)):
            fill_col = color
    elif fill_col is None and stroke_col is None:
        fill_col = (255, 255, 255)
    return rx, ry, rw, rh, fill_col, stroke_col, sw


def _reject_unknown_kwargs(kwargs: Dict[str, Any], allowed: frozenset, fn_name: str) -> None:
    """Reject unknown keyword arguments for polymorphic drawing primitives."""
    unknown = set(kwargs) - allowed
    if unknown:
        raise TypeError(f"{fn_name}() got unexpected keyword argument(s): {', '.join(sorted(unknown))}")


_LINE_KW = frozenset({"p1", "p2", "color", "width", "alpha", "cap"})
_RECT_KW = frozenset({
    "bg", "background", "border_color", "border", "border_width",
    "border_top_left_radius", "border_top_right_radius", "border_bottom_right_radius", "border_bottom_left_radius",
    "inset", "inside",
})
_CIRCLE_KW = frozenset({"center", "cx", "x", "cy", "y", "radius", "r", "color", "alpha", "fill", "fill_color", "stroke", "stroke_color", "stroke_width", "border_width", "width"})
_POLY_KW = frozenset({"points", "color", "width", "closed", "alpha"})
_ELLIPSE_KW = frozenset({"rect", "color", "col", "width", "alpha"})
_ARC_KW = frozenset({"rect", "color", "col", "start_angle", "stop_angle", "width", "alpha"})


class _SurfacePrimitivesMixin:
    """Core 2D vector drawing primitives and text helpers for ``Surface``."""

    def draw_line(self, *args, **kwargs) -> None:
        """Draw a line segment accepting either ``(p1, p2, ...)`` or ``(color, p1, p2, ...)``."""
        _reject_unknown_kwargs(kwargs, _LINE_KW, "Surface.draw_line")
        if len(args) >= 3 and isinstance(args[1], (tuple, list)) and len(args[1]) == 2 and isinstance(args[2], (tuple, list)) and len(args[2]) == 2:
            color, p1, p2 = args[0], args[1], args[2]
            width = float(args[3]) if len(args) >= 4 else float(kwargs.get("width", 1.0))
            alpha = float(args[4]) if len(args) >= 5 else float(kwargs.get("alpha", 1.0))
            cap = str(args[5]) if len(args) >= 6 else str(kwargs.get("cap", "round"))
        elif len(args) >= 2:
            p1, p2 = args[0], args[1]
            color = args[2] if len(args) >= 3 else kwargs.get("color", (255, 255, 255))
            width = float(args[3]) if len(args) >= 4 else float(kwargs.get("width", 1.0))
            alpha = float(args[4]) if len(args) >= 5 else float(kwargs.get("alpha", 1.0))
            cap = str(args[5]) if len(args) >= 6 else str(kwargs.get("cap", "round"))
        else:
            p1, p2 = kwargs.get("p1", (0.0, 0.0)), kwargs.get("p2", (0.0, 0.0))
            color, width = kwargs.get("color", (255, 255, 255)), float(kwargs.get("width", 1.0))
            alpha, cap = float(kwargs.get("alpha", 1.0)), str(kwargs.get("cap", "round"))

        parsed_col = _parse_color(color, alpha)
        if skia.ColorGetA(parsed_col) == 0:
            return
        cap_enum = skia.Paint.kRound_Cap if cap == "round" else (skia.Paint.kButt_Cap if cap in ("butt", "flat") else skia.Paint.kSquare_Cap)
        paint = skia.Paint(Color=parsed_col, Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, float(width)), StrokeCap=cap_enum, AntiAlias=True)
        self.canvas.drawLine(float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1]), paint)

    def _draw_rect_stroke_pass(
        self, sk_rect: skia.Rect, rrect: Optional[skia.RRect], radii: Tuple[float, float, float, float],
        stroke_col: Any, sw: float, alpha: float, inset: bool,
    ) -> None:
        """Stroke rectangle outline using inset RRect when rounded corner radii are present."""
        parsed = _parse_color(stroke_col, alpha)
        if skia.ColorGetA(parsed) == 0:
            return
        tl, tr, br, bl = radii
        has_radii = tl > 0 or tr > 0 or br > 0 or bl > 0
        eff_sw = max(1.5, sw) if has_radii else max(1.0, sw)
        paint = skia.Paint(Color=parsed, Style=skia.Paint.kStroke_Style, StrokeWidth=eff_sw, AntiAlias=True)
        rw, rh = sk_rect.width(), sk_rect.height()
        if inset and rw > eff_sw * 2 and rh > eff_sw * 2:
            half_sw = eff_sw * 0.5
            inset_rect = sk_rect.makeInset(half_sw, half_sw)
            if has_radii:
                sr = skia.RRect()
                sr.setRectRadii(inset_rect, [(max(0.0, c - half_sw), max(0.0, c - half_sw)) for c in (tl, tr, br, bl)])
                self.canvas.drawRRect(sr, paint)
            else:
                self.canvas.drawRect(inset_rect, paint)
            return
        self.canvas.drawRRect(rrect, paint) if rrect is not None else self.canvas.drawRect(sk_rect, paint)

    def draw_rect(
        self,
        rect: Union[Rect, Tuple[float, float, float, float]],
        color: Any = None,
        width: float = 0.0,
        radius: float = 0.0,
        alpha: float = 1.0,
        border_radius: Optional[float] = None,
        fill: Any = None,
        stroke: Any = None,
        stroke_width: Optional[float] = None,
        **kwargs,
    ) -> Rect:
        """Draw filled and/or stroked rectangle with optional rounded corner radii."""
        _reject_unknown_kwargs(kwargs, _RECT_KW, "Surface.draw_rect")
        base_r = float(border_radius) if border_radius is not None else float(kwargs.get("border_radius", radius))
        radii = tuple(float(kwargs.get(k, base_r)) for k in ("border_top_left_radius", "border_top_right_radius", "border_bottom_right_radius", "border_bottom_left_radius"))
        rx, ry, rw, rh, fill_col, stroke_col, sw = _resolve_rect_and_colors(rect, color, width, fill, stroke, stroke_width, kwargs)
        sk_rect = skia.Rect(rx, ry, rx + rw, ry + rh)
        has_radii = any(c > 0 for c in radii)
        rrect = skia.RRect() if has_radii else None
        if rrect is not None:
            rrect.setRectRadii(sk_rect, [(c, c) for c in radii])

        if fill_col is not None and fill_col is not False:
            pf = _parse_color(fill_col, alpha)
            if skia.ColorGetA(pf) > 0:
                paint_f = skia.Paint(Color=pf, Style=skia.Paint.kFill_Style, AntiAlias=True)
                self.canvas.drawRRect(rrect, paint_f) if rrect is not None else self.canvas.drawRect(sk_rect, paint_f)
        if stroke_col is not None and stroke_col is not False and sw > 0:
            inset_flag = bool(kwargs.get("inset", kwargs.get("inside", has_radii)))
            self._draw_rect_stroke_pass(sk_rect, rrect, radii, stroke_col, sw, alpha, inset_flag)
        return Rect(rx, ry, rw, rh)

    def draw_circle(self, *args, **kwargs) -> None:
        """Draw filled and/or stroked circle supporting polymorphic signatures."""
        _reject_unknown_kwargs(kwargs, _CIRCLE_KW, "Surface.draw_circle")
        cx, cy, radius, pos_color, pos_width, pos_alpha = _parse_circle_args(args, kwargs)
        alpha = float(kwargs.get("alpha", pos_alpha if pos_alpha is not None else 1.0))
        fill_col = kwargs.get("fill", kwargs.get("fill_color", None))
        stroke_col = kwargs.get("stroke", kwargs.get("stroke_color", None))
        sw = float(kwargs.get("stroke_width", kwargs.get("border_width", kwargs.get("width", pos_width if pos_width is not None else 0.0))))

        if pos_color is not None:
            if sw > 0:
                stroke_col = stroke_col or pos_color
            else:
                fill_col = fill_col or pos_color
        elif "color" in kwargs:
            c = kwargs["color"]
            if sw > 0 and stroke_col is None:
                stroke_col = c
            elif fill_col is None:
                fill_col = c
        elif fill_col is None and stroke_col is None:
            fill_col = (255, 255, 255)

        if fill_col is not None and fill_col is not False and skia.ColorGetA(_parse_color(fill_col, alpha)) > 0:
            self.canvas.drawCircle(cx, cy, max(0.1, radius), skia.Paint(Color=_parse_color(fill_col, alpha), Style=skia.Paint.kFill_Style, AntiAlias=True))
        if stroke_col is not None and stroke_col is not False and sw > 0 and skia.ColorGetA(_parse_color(stroke_col, alpha)) > 0:
            self.canvas.drawCircle(cx, cy, max(0.1, radius), skia.Paint(Color=_parse_color(stroke_col, alpha), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, sw), AntiAlias=True))

    def _draw_poly_path(self, points: Any, color: Any, width: float, closed: bool, alpha: float) -> None:
        """Rasterize deduplicated polyline or polygon path."""
        if not points or len(points) < 2:
            return
        clean_pts: List[Tuple[float, float]] = []
        for pt in points:
            fx, fy = float(pt[0]), float(pt[1])
            if not clean_pts or abs(fx - clean_pts[-1][0]) > 1e-4 or abs(fy - clean_pts[-1][1]) > 1e-4:
                clean_pts.append((fx, fy))
        if len(clean_pts) < 2:
            return
        parsed_col = _parse_color(color, alpha)
        if skia.ColorGetA(parsed_col) == 0:
            return
        path = skia.Path()
        path.moveTo(clean_pts[0][0], clean_pts[0][1])
        for px, py in clean_pts[1:]:
            path.lineTo(px, py)
        if closed:
            path.close()
        style = skia.Paint.kFill_Style if width <= 0 else skia.Paint.kStroke_Style
        self.canvas.drawPath(path, skia.Paint(Color=parsed_col, Style=style, StrokeWidth=max(1.0, float(width)) if width > 0 else 0.0, AntiAlias=True))

    def draw_polygon(self, *args, **kwargs) -> None:
        """Draw filled or outlined closed polygon."""
        _reject_unknown_kwargs(kwargs, _POLY_KW, "Surface.draw_polygon")
        pts, col, w, closed, alpha = _parse_poly_points(args, kwargs, default_closed=True)
        self._draw_poly_path(pts, col, w, closed, alpha)

    def draw_lines(self, *args, **kwargs) -> None:
        """Draw multi-segment polyline path."""
        _reject_unknown_kwargs(kwargs, _POLY_KW, "Surface.draw_lines")
        pts, col, w, closed, alpha = _parse_poly_points(args, kwargs, default_closed=False)
        self._draw_poly_path(pts, col, max(1.0, w) if w <= 0 else w, closed, alpha)

    def draw_ellipse(self, *args, width: float = 0.0, alpha: float = 1.0, **kwargs) -> None:
        """Draw filled or outlined axis-aligned ellipse inside ``rect``."""
        _reject_unknown_kwargs(kwargs, _ELLIPSE_KW, "Surface.draw_ellipse")
        rect, color = _parse_ellipse_or_arc_args(args, kwargs)
        width = float(kwargs.get("width", args[2] if len(args) >= 3 and "width" not in kwargs else width))
        alpha = float(kwargs.get("alpha", args[3] if len(args) >= 4 and "alpha" not in kwargs else alpha))
        parsed_col = _parse_color(color, alpha)
        if skia.ColorGetA(parsed_col) == 0:
            return
        sk_rect = rect if isinstance(rect, skia.Rect) else (rect.to_skia() if hasattr(rect, "to_skia") else skia.Rect(rect[0], rect[1], rect[0] + rect[2], rect[1] + rect[3]))
        style = skia.Paint.kFill_Style if width <= 0 else skia.Paint.kStroke_Style
        self.canvas.drawOval(sk_rect, skia.Paint(Color=parsed_col, Style=style, StrokeWidth=max(1.0, width) if width > 0 else 0.0, AntiAlias=True))

    def draw_arc(self, *args, start_angle: float = 0.0, stop_angle: float = 0.0, width: float = 1.0, alpha: float = 1.0, **kwargs) -> None:
        """Draw circular/elliptical stroke arc parameterized by radian bounds."""
        _reject_unknown_kwargs(kwargs, _ARC_KW, "Surface.draw_arc")
        rect, color = _parse_ellipse_or_arc_args(args, kwargs)
        start_angle = float(kwargs.get("start_angle", args[2] if len(args) >= 3 and "start_angle" not in kwargs else start_angle))
        stop_angle = float(kwargs.get("stop_angle", args[3] if len(args) >= 4 and "stop_angle" not in kwargs else stop_angle))
        width = float(kwargs.get("width", args[4] if len(args) >= 5 and "width" not in kwargs else width))
        alpha = float(kwargs.get("alpha", args[5] if len(args) >= 6 and "alpha" not in kwargs else alpha))
        parsed_col = _parse_color(color, alpha)
        if skia.ColorGetA(parsed_col) == 0:
            return
        sk_rect = rect if isinstance(rect, skia.Rect) else (rect.to_skia() if hasattr(rect, "to_skia") else skia.Rect(rect[0], rect[1], rect[0] + rect[2], rect[1] + rect[3]))
        paint = skia.Paint(Color=parsed_col, Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, width), AntiAlias=True)
        self.canvas.drawArc(sk_rect, -math.degrees(stop_angle), math.degrees(stop_angle - start_angle), False, paint)

    def draw_text(
        self,
        text: str,
        pos: Tuple[float, float],
        font: Optional[Union[str, Any]] = None,
        size: int = 24,
        color: Any = (255, 255, 255),
        anchor: str = "topleft",
        align: str = "left",
        alpha: float = 1.0,
        **opts,
    ) -> Rect:
        """Draw anchored subpixel-antialiased text onto the surface."""
        cfg = extract_opts(opts, _DRAW_TEXT_OPT_DEFAULTS, "Surface.draw_text")
        sk_font_cls = resolve_addon("engine.core.font", "SkiaFont")
        get_font_fn = resolve_addon("engine.core.font", "get_font")
        sk_font = font if isinstance(font, sk_font_cls) else get_font_fn(font, size=size, bold=cfg.pop("bold"), italic=cfg.pop("italic"))
        cfg.pop("bold", None)
        cfg.pop("italic", None)
        eff_alpha = _norm_alpha(alpha)
        return sk_font.draw_to_canvas(self.canvas, text=str(text), pos=pos, color=color, anchor=anchor, align=align, alpha=eff_alpha, **cfg)

    expose_opts_signature(draw_text, _DRAW_TEXT_OPT_DEFAULTS)

    def draw_text_on_path(
        self,
        text: str,
        path: Union[skia.Path, List[Tuple[float, float]], Any],
        font: Optional[Union[str, Any]] = "Inter",
        size: Union[int, float] = 24,
        align: str = "left",
        offset: float = 0.0,
        **opts,
    ) -> float:
        """Render curved typography along a path, spline, or waypoint list."""
        cfg = extract_opts(opts, _DRAW_TEXT_ON_PATH_OPT_DEFAULTS, "Surface.draw_text_on_path")
        draw_fn = resolve_addon("engine.core.font", "draw_text_on_path")
        return draw_fn(canvas=self.canvas, text=text, path=path, font=font, size=size, align=align, offset=offset, **cfg)

    expose_opts_signature(draw_text_on_path, _DRAW_TEXT_ON_PATH_OPT_DEFAULTS)

    def draw_card(
        self,
        rect: Union[Rect, Tuple[float, float, float, float]],
        bg_color: Any = (14, 20, 32),
        border_color: Any = (0, 200, 255),
        border_radius: float = 16.0,
        border_width: float = 1.5,
        alpha: float = 1.0,
        shadow: bool = True,
        shadow_blur: float = 16.0,
        shadow_offset: Tuple[float, float] = (0.0, 8.0),
        shadow_color: Any = (0, 0, 0),
        shadow_alpha: float = 0.35,
    ) -> Rect:
        """Render a rounded card panel with optional drop shadow and inset border."""
        rx, ry, rw, rh = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
        if alpha <= 0.0:
            return Rect(rx, ry, rw, rh)
        sk_rect = skia.Rect(rx, ry, rx + rw, ry + rh)
        r = float(border_radius)
        rrect = skia.RRect.MakeRectXY(sk_rect, r, r)
        if shadow:
            ox, oy = float(shadow_offset[0]), float(shadow_offset[1])
            s_paint = skia.Paint(Color=_parse_color(shadow_color, float(shadow_alpha) * alpha), Style=skia.Paint.kFill_Style, AntiAlias=True)
            if shadow_blur > 0:
                s_paint.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, min(3.5, float(shadow_blur * 0.25))))
            self.canvas.drawRRect(skia.RRect.MakeRectXY(skia.Rect(rx + ox, ry + oy, rx + rw + ox, ry + rh + oy), r, r), s_paint)
        self.canvas.drawRRect(rrect, skia.Paint(Color=_parse_color(bg_color, alpha), Style=skia.Paint.kFill_Style, AntiAlias=True))
        if border_width > 0 and border_color is not None:
            self._draw_rect_stroke_pass(sk_rect, rrect, (r, r, r, r), border_color, border_width, alpha, inset=(r > 0))
        return Rect(rx, ry, rw, rh)
