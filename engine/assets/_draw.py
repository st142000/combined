"""
Engine Assets - Shared Skia Vector Drawing Primitives.
"""

from typing import List, Optional, Tuple
import skia


def make_skia_path(pts: List[Tuple[float, float]], closed: bool = True) -> skia.Path:
    """Builds a deduplicated `skia.Path` from polyline vertex tuples."""
    path = skia.Path()
    if not pts:
        return path
    clean_pts: List[Tuple[float, float]] = []
    for pt in pts:
        fx, fy = float(pt[0]), float(pt[1])
        if not clean_pts or abs(fx - clean_pts[-1][0]) > 1e-4 or abs(fy - clean_pts[-1][1]) > 1e-4:
            clean_pts.append((fx, fy))
    if len(clean_pts) < 2:
        return path
    path.moveTo(clean_pts[0][0], clean_pts[0][1])
    for pt in clean_pts[1:]:
        path.lineTo(pt[0], pt[1])
    if closed:
        path.close()
    return path


def draw_poly_to_canvas(
    canvas: skia.Canvas,
    pts: List[Tuple[float, float]],
    fill_color: Optional[Tuple[int, ...]] = None,
    fill_alpha: float = 1.0,
    stroke_color: Optional[Tuple[int, ...]] = None,
    stroke_width: float = 0.0,
    stroke_alpha: float = 1.0,
    closed: bool = True,
) -> None:
    """Fills and/or strokes a polygon path onto `canvas`."""
    path = make_skia_path(pts, closed=closed)
    if fill_color is not None and fill_alpha > 0.001:
        a = int(max(0.0, min(1.0, fill_alpha)) * 255)
        canvas.drawPath(path, skia.Paint(
            Color=skia.ColorSetARGB(a, fill_color[0], fill_color[1], fill_color[2]),
            Style=skia.Paint.kFill_Style, AntiAlias=True,
        ))
    if stroke_color is not None and stroke_width > 0.0 and stroke_alpha > 0.001:
        a = int(max(0.0, min(1.0, stroke_alpha)) * 255)
        canvas.drawPath(path, skia.Paint(
            Color=skia.ColorSetARGB(a, stroke_color[0], stroke_color[1], stroke_color[2]),
            Style=skia.Paint.kStroke_Style, StrokeWidth=float(stroke_width),
            StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join, AntiAlias=True,
        ))


def draw_ribbon_to_canvas(
    canvas: skia.Canvas,
    pts: List[Tuple[float, float]],
    thickness: float,
    color: Tuple[int, ...],
    alpha: float = 1.0,
) -> None:
    """Strokes an open rounded ribbon polyline onto `canvas`."""
    if len(pts) < 2 or alpha <= 0.001 or thickness <= 0.0:
        return
    path = make_skia_path(pts, closed=False)
    if path.isEmpty():
        return
    a = int(max(0.0, min(1.0, alpha)) * 255)
    canvas.drawPath(path, skia.Paint(
        Color=skia.ColorSetARGB(a, color[0], color[1], color[2]),
        Style=skia.Paint.kStroke_Style, StrokeWidth=float(thickness),
        StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join, AntiAlias=True,
    ))


def draw_sdf_rect_to_canvas(
    canvas: skia.Canvas,
    rect_geom: Tuple[float, float, float, float, float],
    fill_color: Optional[Tuple[int, ...]] = None,
    fill_alpha: float = 1.0,
    stroke_color: Optional[Tuple[int, ...]] = None,
    stroke_width: float = 0.0,
    stroke_alpha: float = 1.0,
) -> None:
    """Draws an anti-aliased rounded rectangle with crisp inset stroke."""
    x, y, w, h, r = rect_geom
    rect = skia.Rect.MakeXYWH(float(x), float(y), float(w), float(h))
    rrect = skia.RRect.MakeRectXY(rect, float(r), float(r))
    if fill_color is not None and fill_alpha > 0.001:
        a = int(max(0.0, min(1.0, fill_alpha)) * 255)
        canvas.drawRRect(rrect, skia.Paint(
            Color=skia.ColorSetARGB(a, fill_color[0], fill_color[1], fill_color[2]),
            Style=skia.Paint.kFill_Style, AntiAlias=True,
        ))
    if stroke_color is not None and stroke_width > 0.0 and stroke_alpha > 0.001:
        a = int(max(0.0, min(1.0, stroke_alpha)) * 255)
        sw = max(1.5, float(stroke_width))
        p = skia.Paint(Color=skia.ColorSetARGB(a, stroke_color[0], stroke_color[1], stroke_color[2]), Style=skia.Paint.kStroke_Style, StrokeWidth=sw, AntiAlias=True)
        if fill_color is not None and fill_alpha > 0.001 and r > 0.0 and (w > sw * 2) and (h > sw * 2):
            ir = max(0.0, float(r) - sw * 0.5)
            canvas.drawRRect(skia.RRect.MakeRectXY(rect.makeInset(sw * 0.5, sw * 0.5), ir, ir), p)
        else:
            canvas.drawRRect(rrect, p)


__all__ = [
    "draw_poly_to_canvas",
    "draw_ribbon_to_canvas",
    "draw_sdf_rect_to_canvas",
    "make_skia_path",
]
