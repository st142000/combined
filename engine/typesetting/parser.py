"""
Google Skia Typesetting Engine — SVG Path Extraction & Mathematical Bézier Geometry.
Parses raw SVG curves from Typst vector output and constructs native Google Skia
vector paths with subpixel cubic/quadratic interpolation and even-odd winding rules.
"""

from typing import Any
import skia
import svgelements

__all__ = ["build_skia_path"]


def _append_svg_segment(
    path: skia.Path,
    seg: Any,
    shift_y: float,
    offset_x: float,
    offset_y: float,
    scale: float,
) -> None:
    """Appends one parsed SVG curve or move/close segment into ``path``."""
    tx = lambda x: float(x * scale + offset_x)
    ty = lambda y: float((y + shift_y) * scale + offset_y)
    if isinstance(seg, svgelements.Move):
        path.moveTo(tx(seg.end.x), ty(seg.end.y))
        return
    if isinstance(seg, svgelements.Line):
        path.lineTo(tx(seg.end.x), ty(seg.end.y))
        return
    if isinstance(seg, svgelements.QuadraticBezier):
        path.quadTo(tx(seg.control.x), ty(seg.control.y), tx(seg.end.x), ty(seg.end.y))
        return
    if isinstance(seg, svgelements.CubicBezier):
        path.cubicTo(tx(seg.control1.x), ty(seg.control1.y), tx(seg.control2.x), ty(seg.control2.y), tx(seg.end.x), ty(seg.end.y))
        return
    if isinstance(seg, svgelements.Arc):
        samples = max(8, int(seg.length() * max(1.0, scale) / 2.0))
        for i in range(1, samples + 1):
            pt = seg.point(i / samples)
            path.lineTo(tx(pt.x), ty(pt.y))
        return
    if isinstance(seg, svgelements.Close):
        path.close()


def build_skia_path(
    segs: list,
    shift_y: float = 0.0,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    scale: float = 1.0,
) -> skia.Path:
    """
    Builds a native Skia vector path directly from SVG Bézier segments with zero polygon triangulation.
    Preserves exact cubic/quadratic curves and even-odd winding rules for inner glyph counter-holes.
    """
    path = skia.Path()
    path.setFillType(skia.PathFillType.kEvenOdd)
    for seg in segs:
        _append_svg_segment(path, seg, shift_y, offset_x, offset_y, scale)
    return path
