"""SVG glyph extraction, fraction vertical balancing, and line-order sorting for Formula."""

from typing import Any, List, Optional, Tuple
import svgelements

__all__ = [
    "balance_fraction_bars",
    "extract_svg_symbols",
    "sort_symbols_reading_order",
]


def _append_curve_samples(
    current: List[Tuple[float, float]],
    seg: Any,
    scale_factor: float,
) -> None:
    """Samples one curve/line SVG segment into polyline points appended to ``current``."""
    samples = max(4, int((seg.length() * scale_factor) / 2.0))
    for i in range(samples + 1):
        if i == 0 and current:
            continue
        pt = seg.point(i / samples)
        current.append((pt.x, pt.y))


def _sample_svg_path_subpaths(path_obj: svgelements.Path, scale_factor: float) -> List[List[Tuple[float, float]]]:
    """Samples Bézier and line segments from ``path_obj`` into polyline subpaths."""
    subpaths: List[List[Tuple[float, float]]] = []
    current: List[Tuple[float, float]] = []
    curve_types = (svgelements.Line, svgelements.QuadraticBezier, svgelements.CubicBezier, svgelements.Arc)
    for seg in path_obj:
        if isinstance(seg, svgelements.Move) and current:
            subpaths.append(current)
            current = []
        elif isinstance(seg, svgelements.Close) and current:
            end_pt = getattr(seg, "end", None)
            if end_pt is not None:
                current.append((float(end_pt.x), float(end_pt.y)))
            subpaths.append(current)
            current = []
        elif isinstance(seg, curve_types):
            _append_curve_samples(current, seg, scale_factor)
    if current:
        subpaths.append(current)
    return subpaths


def _extract_element_style(element: Any) -> Tuple[Optional[str], float]:
    """Extracts SVG element non-black hex color and stroke width (if stroke-only)."""
    col = None
    for attr in ("fill", "stroke"):
        paint_obj = getattr(element, attr, None)
        if paint_obj is not None and str(paint_obj) != "None":
            try:
                h = paint_obj.hex
                if str(h).lower() not in ("#000000", "#000", "black"):
                    col = h
                    break
            except (AttributeError, ValueError, TypeError):
                pass
    has_fill = hasattr(element, "fill") and element.fill is not None and str(element.fill).lower() not in ("none", "")
    stroke_w = 0.0
    if not has_fill:
        try:
            s_val = getattr(element, "stroke_width", 0.8)
            stroke_w = float(s_val) if s_val is not None else 0.8
        except (TypeError, ValueError):
            stroke_w = 0.8
    return col, stroke_w


def extract_svg_symbols(svg: svgelements.SVG, scale_factor: float) -> List[Tuple[Any, ...]]:
    """Extracts sampled symbol tuples ``(subpaths, path_segments, color_hex, stroke_w)`` from parsed SVG."""
    all_symbols: List[Tuple[Any, ...]] = []
    for element in svg.elements():
        if not isinstance(element, svgelements.Shape):
            continue
        try:
            path_obj = svgelements.Path(element)
        except (ValueError, TypeError, AttributeError):
            continue
        if path_obj.d == "":
            continue
        subpaths = _sample_svg_path_subpaths(path_obj, scale_factor)
        if subpaths:
            col, stroke_w = _extract_element_style(element)
            all_symbols.append((subpaths, list(path_obj), col, stroke_w))
    return all_symbols


def _bbox_of_symbol(subpaths: List[List[Tuple[float, float]]]) -> Optional[Tuple[float, float, float, float]]:
    """Computes ``(min_x, max_x, min_y, max_y)`` for a sampled glyph symbol."""
    pts = [pt for sub in subpaths for pt in sub]
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), max(xs), min(ys), max(ys)


def _shift_symbol_y(subpaths: List[List[Tuple[float, float]]], dy: float) -> None:
    """Translates all sampled points in ``subpaths`` vertically by ``dy``."""
    for sub in subpaths:
        for k in range(len(sub)):
            sub[k] = (sub[k][0], sub[k][1] + dy)


def balance_fraction_bars(all_symbols: List[Tuple[Any, ...]]) -> List[float]:
    """Balances vertical numerator/denominator spacing around horizontal fraction bars."""
    shifts = [0.0] * len(all_symbols)
    frac_bars = []
    glyph_hs: List[float] = []
    for i, item in enumerate(all_symbols):
        bb = _bbox_of_symbol(item[0])
        if bb is not None:
            gh = bb[3] - bb[2]
            if gh > 0.5:
                glyph_hs.append(gh)
            if (bb[1] - bb[0]) > gh * 10 and (bb[1] - bb[0]) > 2.0:
                frac_bars.append((i, bb[1] - bb[0]))
    frac_bars.sort(key=lambda x: x[1])
    glyph_hs.sort()
    med_h = glyph_hs[len(glyph_hs) // 2] if glyph_hs else 8.0
    v_window = max(6.0, med_h * 2.5)
    adj_limit = max(4.0, med_h * 1.25)

    for f_idx, _ in frac_bars:
        fbb = _bbox_of_symbol(all_symbols[f_idx][0])
        if fbb is None:
            continue
        f_min_x, f_max_x, f_min_y, f_max_y = fbb
        above_idx, below_idx = [], []
        for j, o_item in enumerate(all_symbols):
            if j == f_idx:
                continue
            obb = _bbox_of_symbol(o_item[0])
            if obb is None or obb[1] < f_min_x - 1.0 or obb[0] > f_max_x + 1.0:
                continue
            if obb[3] <= f_min_y and (f_min_y - obb[3]) <= v_window:
                above_idx.append((j, obb[2], obb[3]))
            elif obb[2] >= f_max_y and (obb[2] - f_max_y) <= v_window:
                below_idx.append((j, obb[2], obb[3]))
        if above_idx and below_idx:
            gap_above = f_min_y - max(a[2] for a in above_idx)
            gap_below = min(b[1] for b in below_idx) - f_max_y
            if gap_above > adj_limit or gap_below > adj_limit:
                continue
            avg_gap = (gap_above + gap_below) * 0.5
            for idx_list, dy in ((above_idx, gap_above - avg_gap), (below_idx, -(gap_below - avg_gap))):
                for j, _, _ in idx_list:
                    shifts[j] += dy
                    _shift_symbol_y(all_symbols[j][0], dy)
    return shifts


def sort_symbols_reading_order(
    all_symbols: List[Tuple[Any, ...]],
    shifts: List[float],
) -> Tuple[List[Any], List[Any], List[float], List[Any], List[float]]:
    """Groups glyphs into baseline rows and sorts top-to-bottom, left-to-right."""
    centers = []
    for i, item in enumerate(all_symbols):
        sym, segs, col = item[0], item[1], item[2]
        stroke_w = item[3] if len(item) > 3 else 0.0
        pts_x = [p[0] for sub in sym for p in sub]
        pts_y = [p[1] for sub in sym for p in sub]
        centers.append({
            "cx": sum(pts_x) / len(pts_x), "cy": sum(pts_y) / len(pts_y),
            "h": max(pts_y) - min(pts_y),
            "sym": sym, "segs": segs, "shift": shifts[i], "col": col, "stroke_w": stroke_w,
        })
    centers.sort(key=lambda c: c["cy"])

    hs = sorted(c["h"] for c in centers if c["h"] > 0.5)
    med_h = hs[len(hs) // 2] if hs else 12.0
    row_thresh = max(7.5, med_h * 1.25)

    lines: List[List[dict]] = []
    if centers:
        cur_line = [centers[0]]
        anchor_y = centers[0]["cy"]
        for c in centers[1:]:
            if abs(c["cy"] - anchor_y) < row_thresh:
                cur_line.append(c)
            else:
                lines.append(cur_line)
                cur_line, anchor_y = [c], c["cy"]
        lines.append(cur_line)

    out_syms, out_segs, out_shifts, out_cols, out_strokes = [], [], [], [], []
    for line in lines:
        line.sort(key=lambda c: c["cx"])
        for c in line:
            out_syms.append(c["sym"])
            out_segs.append(c["segs"])
            out_shifts.append(c["shift"])
            out_cols.append(c["col"])
            out_strokes.append(c.get("stroke_w", 0.0))
    return out_syms, out_segs, out_shifts, out_cols, out_strokes
