"""
Google Skia Lottie Engine — SVG to Lottie Vector Path Converter.
Parses SVG paths and files into native Bodymovin Bézier vector shapes.
"""

from dataclasses import dataclass, field
import math
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import svgelements

from engine.lottie.shapes import LottiePath

__all__ = ["parse_svg_file", "svg_path_to_lottie_paths"]


@dataclass
class _PathBuildState:
    """Mutable accumulator for incremental SVG-to-Lottie subpath tessellation."""

    scale: float
    offset_x: float
    offset_y: float
    name: str
    paths: List[LottiePath] = field(default_factory=list)
    vertices: List[Tuple[float, float]] = field(default_factory=list)
    in_tangents: List[Tuple[float, float]] = field(default_factory=list)
    out_tangents: List[Tuple[float, float]] = field(default_factory=list)
    closed: bool = False
    current_pt: Tuple[float, float] = (0.0, 0.0)
    subpath_start: Optional[Tuple[float, float]] = None

    def tx(self, x: float) -> float:
        """Transforms source SVG X coordinate into normalized Lottie coordinates."""
        return float(x) * self.scale + self.offset_x

    def ty(self, y: float) -> float:
        """Transforms source SVG Y coordinate into normalized Lottie coordinates."""
        return float(y) * self.scale + self.offset_y

    def flush(self) -> None:
        """Finalizes the active subpath as a ``LottiePath`` when valid (including curved single-vertex closed loops)."""
        while (
            self.closed
            and len(self.vertices) >= 2
            and math.hypot(self.vertices[-1][0] - self.vertices[0][0], self.vertices[-1][1] - self.vertices[0][1]) < 1e-4
        ):
            if math.hypot(self.in_tangents[-1][0], self.in_tangents[-1][1]) > 0.0:
                self.in_tangents[0] = self.in_tangents[-1]
            self.vertices.pop()
            self.in_tangents.pop()
            self.out_tangents.pop()
        has_curved_loop = (
            self.closed
            and len(self.vertices) == 1
            and (
                math.hypot(self.in_tangents[0][0], self.in_tangents[0][1]) > 1e-6
                or math.hypot(self.out_tangents[0][0], self.out_tangents[0][1]) > 1e-6
            )
        )
        if len(self.vertices) >= 2 or has_curved_loop:
            self.paths.append(
                LottiePath(
                    vertices=self.vertices,
                    in_tangents=self.in_tangents,
                    out_tangents=self.out_tangents,
                    closed=self.closed,
                    name=f"{self.name}_{len(self.paths) + 1}",
                )
            )
        self.vertices = []
        self.in_tangents = []
        self.out_tangents = []
        self.closed = False

    def append_line(self, end_x: float, end_y: float) -> None:
        """Appends a linear vertex segment to ``(end_x, end_y)``."""
        if not self.vertices:
            self.subpath_start = (end_x, end_y)
        self.vertices.append((end_x, end_y))
        self.in_tangents.append((0.0, 0.0))
        self.out_tangents.append((0.0, 0.0))
        self.current_pt = (end_x, end_y)

    def append_cubic(self, p1: Tuple[float, float], p2: Tuple[float, float], end: Tuple[float, float]) -> None:
        """Appends a cubic Bézier vertex using relative Lottie handles."""
        if not self.vertices and self.subpath_start is not None:
            self.append_line(self.subpath_start[0], self.subpath_start[1])
        if self.out_tangents:
            self.out_tangents[-1] = (p1[0] - self.current_pt[0], p1[1] - self.current_pt[1])
        self.vertices.append(end)
        self.in_tangents.append((p2[0] - end[0], p2[1] - end[1]))
        self.out_tangents.append((0.0, 0.0))
        self.current_pt = end


def _process_svg_segment(state: _PathBuildState, seg: Any) -> None:
    """Converts one ``svgelements`` segment into Lottie subpath state updates."""
    if isinstance(seg, svgelements.Move):
        if state.vertices:
            state.flush()
        pt = (state.tx(seg.end.x), state.ty(seg.end.y))
        state.subpath_start = pt
        state.append_line(pt[0], pt[1])
        return
    if isinstance(seg, svgelements.Line):
        if not state.vertices and state.subpath_start is not None:
            state.append_line(state.subpath_start[0], state.subpath_start[1])
        state.append_line(state.tx(seg.end.x), state.ty(seg.end.y))
        return
    if isinstance(seg, svgelements.CubicBezier):
        state.append_cubic(
            (state.tx(seg.control1.x), state.ty(seg.control1.y)),
            (state.tx(seg.control2.x), state.ty(seg.control2.y)),
            (state.tx(seg.end.x), state.ty(seg.end.y)),
        )
        return
    if isinstance(seg, svgelements.QuadraticBezier):
        if not state.vertices and state.subpath_start is not None:
            state.append_line(state.subpath_start[0], state.subpath_start[1])
        sx, sy = state.current_pt
        cx, cy = state.tx(seg.control.x), state.ty(seg.control.y)
        ex, ey = state.tx(seg.end.x), state.ty(seg.end.y)
        c1 = (sx + (2.0 / 3.0) * (cx - sx), sy + (2.0 / 3.0) * (cy - sy))
        c2 = (ex + (2.0 / 3.0) * (cx - ex), ey + (2.0 / 3.0) * (cy - ey))
        state.append_cubic(c1, c2, (ex, ey))
        return
    if isinstance(seg, svgelements.Arc):
        if not state.vertices and state.subpath_start is not None:
            state.append_line(state.subpath_start[0], state.subpath_start[1])
        _append_arc_segment(state, seg)
        return
    if isinstance(seg, svgelements.Close):
        state.closed = True
        state.flush()
        if state.subpath_start is not None:
            state.current_pt = state.subpath_start


def _append_arc_segment(state: _PathBuildState, seg: svgelements.Arc) -> None:
    """Decomposes an SVG arc into cubic Bézier curves with chord fallback on degenerate arcs."""
    try:
        cubics = list(seg.as_cubic_curves())
    except (ValueError, ZeroDivisionError, ArithmeticError, AttributeError, TypeError):
        state.append_line(state.tx(seg.end.x), state.ty(seg.end.y))
        return
    for curve in cubics:
        state.append_cubic(
            (state.tx(curve.control1.x), state.ty(curve.control1.y)),
            (state.tx(curve.control2.x), state.ty(curve.control2.y)),
            (state.tx(curve.end.x), state.ty(curve.end.y)),
        )


def _tessellate_svg_path(
    path: svgelements.Path,
    scale_factor: float = 1.0,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    name: str = "SVGPath",
) -> List[LottiePath]:
    """Tessellates a ``svgelements.Path`` using an explicit transform ``(scale_factor, offset_x, offset_y)``."""
    state = _PathBuildState(scale=scale_factor, offset_x=offset_x, offset_y=offset_y, name=name)
    for seg in path:
        _process_svg_segment(state, seg)
    state.flush()
    return state.paths


def svg_path_to_lottie_paths(
    d_str_or_path: Union[str, svgelements.Path],
    normalize_size: Optional[float] = None,
    center: bool = False,
    name: str = "SVGPath",
) -> List[LottiePath]:
    """
    Parses an SVG path (or 'd' attribute string) into one or more LottiePath objects.
    Decomposes lines, cubic beziers, quadratic beziers, and arcs into cubic Bézier vertices.
    """
    path = svgelements.Path(d_str_or_path) if isinstance(d_str_or_path, str) else d_str_or_path
    bbox = path.bbox()
    scale_factor = 1.0
    offset_x = 0.0
    offset_y = 0.0
    if bbox:
        bx, by, bw, bh = bbox[0], bbox[1], bbox[2] - bbox[0], bbox[3] - bbox[1]
        if normalize_size and max(bw, bh) > 0:
            scale_factor = float(normalize_size) / max(bw, bh)
        if center:
            offset_x = -(bx + bw / 2.0) * scale_factor
            offset_y = -(by + bh / 2.0) * scale_factor

    return _tessellate_svg_path(path, scale_factor=scale_factor, offset_x=offset_x, offset_y=offset_y, name=name)


def _extract_svg_colors(elem: svgelements.Shape) -> Tuple[Optional[Tuple[int, int, int]], Optional[Tuple[int, int, int]], float]:
    """Safely extracts fill RGB, stroke RGB, and stroke width from an SVG shape element."""
    fill_col = None
    if elem.fill and elem.fill.value is not None:
        try:
            fill_col = (int(elem.fill.red), int(elem.fill.green), int(elem.fill.blue))
        except (ValueError, TypeError, AttributeError):
            fill_col = None
    stroke_col = None
    stroke_w = 0.0
    if elem.stroke and elem.stroke.value is not None:
        try:
            stroke_col = (int(elem.stroke.red), int(elem.stroke.green), int(elem.stroke.blue))
            stroke_w = 2.0 if elem.stroke_width is None else float(elem.stroke_width)
        except (ValueError, TypeError, AttributeError):
            stroke_col = None
    return fill_col, stroke_col, stroke_w


def _extract_svg_fill_rule(elem: svgelements.Shape) -> int:
    """Extracts Bodymovin winding rule (2 for 'evenodd', 1 for 'nonzero') from an SVG element."""
    vals = getattr(elem, "values", None)
    if isinstance(vals, dict):
        rule = str(vals.get("fill-rule", "")).strip().lower()
        if rule == "evenodd":
            return 2
    return 1


def _resolve_svg_shared_transform(
    svg: svgelements.SVG,
    path_objs: List[svgelements.Path],
    normalize_size: Optional[float],
    center: bool,
) -> Tuple[float, float, float]:
    """Computes a shared scale and centering offset across all shapes/viewBox in an SVG."""
    if not normalize_size and not center:
        return (1.0, 0.0, 0.0)
    vb = getattr(svg, "viewbox", None)
    bx = by = bw = bh = 0.0
    if vb is not None and getattr(vb, "width", 0) and getattr(vb, "height", 0) and vb.width > 0 and vb.height > 0:
        bx, by, bw, bh = float(vb.x or 0.0), float(vb.y or 0.0), float(vb.width), float(vb.height)
    else:
        bboxes = [p.bbox() for p in path_objs]
        valid = [b for b in bboxes if b is not None]
        if valid:
            bx = min(b[0] for b in valid)
            by = min(b[1] for b in valid)
            bw = max(b[2] for b in valid) - bx
            bh = max(b[3] for b in valid) - by
    scale_factor = float(normalize_size) / max(bw, bh) if (normalize_size and max(bw, bh) > 0) else 1.0
    offset_x = -(bx + bw / 2.0) * scale_factor if (center and (bw > 0 or bh > 0)) else 0.0
    offset_y = -(by + bh / 2.0) * scale_factor if (center and (bw > 0 or bh > 0)) else 0.0
    return (scale_factor, offset_x, offset_y)


def parse_svg_file(
    file_path: Union[str, os.PathLike],
    normalize_size: Optional[float] = None,
    center: bool = False,
) -> List[Dict[str, Any]]:
    """Parses an entire SVG file, extracting paths and standard shape primitives with optional shared normalization."""
    svg_path = os.fspath(file_path)
    if not os.path.exists(svg_path):
        raise FileNotFoundError(f"SVG file not found: {svg_path}")
    svg = svgelements.SVG.parse(svg_path)
    shape_entries: List[Tuple[svgelements.Shape, svgelements.Path]] = []
    for elem in svg.elements():
        if not isinstance(elem, svgelements.Shape):
            continue
        path_obj = elem if isinstance(elem, svgelements.Path) else svgelements.Path(elem)
        shape_entries.append((elem, path_obj))

    scale_factor, offset_x, offset_y = _resolve_svg_shared_transform(
        svg, [p for _, p in shape_entries], normalize_size=normalize_size, center=center,
    )

    elements_data: List[Dict[str, Any]] = []
    for group_idx, (elem, path_obj) in enumerate(shape_entries):
        fill_col, stroke_col, stroke_w = _extract_svg_colors(elem)
        scaled_sw = round(stroke_w * scale_factor, 4) if stroke_w > 0.0 else 0.0
        fill_rule = _extract_svg_fill_rule(elem)
        for lp in _tessellate_svg_path(
            path_obj, scale_factor=scale_factor, offset_x=offset_x, offset_y=offset_y, name=f"SVGShape_{group_idx + 1}",
        ):
            elements_data.append({
                "group_id": group_idx,
                "lottie_path": lp,
                "fill_color": fill_col,
                "fill_rule": fill_rule,
                "stroke_color": stroke_col,
                "stroke_width": scaled_sw,
            })
    return elements_data
