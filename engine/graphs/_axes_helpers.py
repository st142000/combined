"""
Shared Skia drawing, arrow geometry, legend rendering, and tick-collision helpers for Axes.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Tuple
import skia

from engine.core.surface import Surface, _parse_color
from .palettes import _load_font


@dataclass(slots=True)
class _AxisRenderCtx:
    """Per-frame resolved geometry, typography, paints, and progress for Axes rendering."""

    surface: Surface
    layout: Dict[str, Any]
    tl_x: float
    tl_y: float
    w_px: float
    h_px: float
    sc: float
    g_scale: float
    tl: float
    tw: float
    ax_w: float
    arr: int
    arr_head_len: int
    tick_font: Any
    label_font: Any
    op: int
    axis_alpha: int
    tick_op: int
    line_prog: float
    title_prog: float
    is_disapp: bool
    single_h: float = 0.0
    font_top_margin: float = 0.0
    font_bottom_margin: float = 0.0
    tick_paint: Any = None
    tick_minor_paint: Any = None
    x_offset_px: int = 0
    y_offset_px: int = 0


def scale_axis_forward(v: float, v_min: float, v_max: float, scale: str) -> float:
    """Maps a scalar coordinate value onto normalized [0, 1] linear or log range."""
    if scale == "log":
        v = max(v, 1e-12)
        vmin = max(v_min, 1e-12)
        vmax = max(v_max, 1e-12)
        if vmax <= vmin:
            return 0.0
        return (math.log10(v) - math.log10(vmin)) / (math.log10(vmax) - math.log10(vmin))
    span = v_max - v_min
    return (v - v_min) / span if span else 0.0


def scale_axis_inverse(t: float, v_min: float, v_max: float, scale: str) -> float:
    """Maps normalized [0, 1] back to a linear or log axis coordinate value."""
    if scale == "log":
        vmin = max(v_min, 1e-12)
        vmax = max(v_max, 1e-12)
        return 10 ** (math.log10(vmin) + t * (math.log10(vmax) - math.log10(vmin)))
    return v_min + t * (v_max - v_min)


def format_axis_tick(axes: Any, v: float, axis: str) -> str:
    """Formats axis tick value supporting callables, sci notation, and step-based decimals."""
    if abs(v) < 1e-9:
        v = 0.0
    formatter = axes.x_tick_formatter if axis == "x" else axes.y_tick_formatter
    if callable(formatter):
        return formatter(v)
    use_sci = (
        (formatter == "sci")
        or (abs(v) >= axes.sci_threshold and v != 0)
        or (abs(v) < 1e-4 and v != 0 and (axes.x_scale == "log" or axes.y_scale == "log"))
    )
    if use_sci:
        return f"{v:.2e}"
    if axes.tick_label_decimals > 0:
        return f"{v:.{axes.tick_label_decimals}f}"
    step = axes.x_step if axis == "x" else axes.y_step
    if step is not None and step > 0:
        s_str = f"{step:.6f}".rstrip("0")
        req_dec = len(s_str.split(".")[1]) if "." in s_str else 0
    else:
        req_dec = 0
    if req_dec > 0:
        res = f"{v:.{req_dec}f}"
        return res[:-req_dec - 1] if res.endswith("." + "0" * req_dec) else res
    if abs(v - round(v)) < 1e-5:
        return str(int(round(v)))
    return f"{v:.2f}".rstrip("0").rstrip(".")


def draw_styled_line(
    surface: Surface,
    color: Tuple,
    alpha: int,
    p1: Tuple[int, int],
    p2: Tuple[int, int],
    width: int,
    style: str,
) -> None:
    """Draws a solid, dashed, or dotted line segment onto a Surface."""
    if alpha <= 0:
        return
    paint = skia.Paint(
        Color=_parse_color(color, alpha / 255.0),
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=max(1.0, float(width)),
        AntiAlias=True,
        StrokeCap=skia.Paint.kRound_Cap,
    )
    if style == "dashed":
        paint.setPathEffect(skia.DashPathEffect.Make([12.0, 6.0], 0.0))
    elif style == "dotted":
        paint.setPathEffect(skia.DashPathEffect.Make([4.0, 4.0], 0.0))
    surface.canvas.drawLine(float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1]), paint)


def calculate_arrowhead_points(tip_x: float, tip_y: float, angle: float, size: float) -> List[Tuple[float, float]]:
    """Computes the four polygon vertices of a barbed axis arrowhead."""
    hl = size * 1.6
    hw = size * 0.55
    inset = size * 0.45
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    return [
        (float(tip_x), float(tip_y)),
        (tip_x - hl * cos_a - hw * sin_a, tip_y - hl * sin_a + hw * cos_a),
        (tip_x - (hl - inset) * cos_a, tip_y - (hl - inset) * sin_a),
        (tip_x - hl * cos_a + hw * sin_a, tip_y - hl * sin_a - hw * cos_a),
    ]


def get_arrowhead_length(arrowhead_size: float) -> float:
    """Returns the axial length of an axis arrowhead for a given size."""
    return float(arrowhead_size) * 1.6


def is_in_arrowhead(
    pos: float,
    start_pos: float,
    end_pos: float,
    arrowhead_size: float,
    bidirectional: bool = False,
    pad: float = 2.0,
) -> bool:
    """Returns True if 1D coordinate `pos` lies inside an axis arrowhead region."""
    hl = float(arrowhead_size) * 1.6 + pad
    if end_pos >= start_pos:
        return pos >= end_pos - hl or (bidirectional and pos <= start_pos + hl)
    return pos <= end_pos + hl or (bidirectional and pos >= start_pos - hl)


def _draw_head_polygon(canvas, tip_x: float, tip_y: float, angle: float, size: float, paint: skia.Paint) -> None:
    """Internal helper to draw head polygon."""
    pts = calculate_arrowhead_points(tip_x, tip_y, angle, size)
    path = skia.Path()
    path.moveTo(pts[0][0], pts[0][1])
    for pt in pts[1:]:
        path.lineTo(pt[0], pt[1])
    path.close()
    canvas.drawPath(path, paint)


def draw_axis_arrow(
    surface: Surface,
    start_x: float,
    start_y: float,
    end_x: float,
    end_y: float,
    color=(0, 255, 255),
    alpha: int = 255,
    thickness: float = 5,
    arrowhead_size: float = 20,
    progress: float = 1.0,
    bidirectional: bool = False,
) -> None:
    """Draws an animated coordinate axis shaft and single/bidirectional arrowheads."""
    dx, dy = float(end_x - start_x), float(end_y - start_y)
    total_length = math.hypot(dx, dy)
    if total_length == 0 or progress <= 0 or alpha <= 0:
        return
    angle = math.atan2(dy, dx)
    current_length = total_length * progress
    current_end_x = start_x + current_length * math.cos(angle)
    current_end_y = start_y + current_length * math.sin(angle)

    show_arrowhead = progress >= 0.7
    hl, inset = arrowhead_size * 1.6, arrowhead_size * 0.45
    line_start_x, line_start_y = float(start_x), float(start_y)
    line_end_x, line_end_y = float(current_end_x), float(current_end_y)
    if show_arrowhead:
        line_end_x -= (hl - inset) * math.cos(angle)
        line_end_y -= (hl - inset) * math.sin(angle)
        if bidirectional:
            line_start_x += (hl - inset) * math.cos(angle)
            line_start_y += (hl - inset) * math.sin(angle)

    shaft_paint = skia.Paint(
        Color=_parse_color(color, alpha / 255.0),
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=max(2.0, float(thickness)),
        StrokeCap=skia.Paint.kButt_Cap,
        AntiAlias=True,
    )
    surface.canvas.drawLine(line_start_x, line_start_y, line_end_x, line_end_y, shaft_paint)

    if show_arrowhead:
        arr_op = min(1.0, (progress - 0.7) / 0.25)
        head_paint = skia.Paint(
            Color=_parse_color(color, (alpha / 255.0) * arr_op),
            Style=skia.Paint.kFill_Style,
            AntiAlias=True,
        )
        _draw_head_polygon(surface.canvas, current_end_x, current_end_y, angle, arrowhead_size, head_paint)
        if bidirectional:
            _draw_head_polygon(surface.canvas, start_x, start_y, angle + math.pi, arrowhead_size, head_paint)


def draw_axes_legend(
    axes_obj,
    surface: Surface,
    items: List[Tuple[str, Tuple]],
    camera=None,
    anchor: str = "top-right",
    font_size: int = 22,
    box_size: int = 16,
    spacing: int = 34,
    padding: int = 20,
    bg: bool = True,
) -> None:
    """Draws a multi-item swatch + label legend card anchored within the plot rectangle."""
    if not items:
        return
    cx, cy, sc = axes_obj.resolve_screen_transform(surface, camera)
    tl_x, tl_y, w_px, h_px = axes_obj._compute_plot_rect(cx, cy, sc)

    font = _load_font(max(11, int(font_size * sc)))
    bs, sp, pad = max(8, int(box_size * sc)), max(16, int(spacing * sc)), max(8, int(padding * sc))
    measured = [font.measure(lbl) for lbl, _ in items]
    max_text_w = max(w for w, _ in measured) if measured else 0
    max_w = int(math.ceil(max_text_w)) + bs + int(10 * sc)
    total_h = sp * len(items)

    lx = (int(tl_x + w_px) - max_w - pad) if "right" in anchor else (int(tl_x) + pad)
    ly = (int(tl_y + h_px) - total_h - pad) if "bottom" in anchor else (int(tl_y) + pad)

    op = axes_obj.opacity
    leg_alpha = max(0.0, min(1.0, float(op) / 255.0))
    if bg:
        surface.draw_card(
            (lx - int(8 * sc), ly - int(6 * sc), max_w + int(16 * sc), total_h + int(12 * sc)),
            bg_color=(15, 18, 28), border_color=(40, 50, 70),
            border_radius=float(8.0 * sc), border_width=max(1.0, float(1.0 * sc)),
            alpha=leg_alpha * 0.55, shadow=False,
        )

    for i, (label, color) in enumerate(items):
        ry = ly + i * sp
        surface.draw_rect((lx, ry, bs, bs), color=color, alpha=leg_alpha)
        font.draw_to_canvas(
            surface.canvas, label, (float(lx + bs + int(10 * sc)), float(ry + bs / 2.0)),
            color=(230, 230, 240), anchor="midleft", alpha=leg_alpha,
        )


def resolve_tick_label_collisions(
    planned_x_labels,
    planned_y_labels,
    ox: float,
    oy: float,
    sc: float,
    g_scale: float,
):
    """Prunes overlapping X and Y tick labels near the origin corner."""
    skip_x, skip_y = set(), set()
    if not (planned_x_labels and planned_y_labels):
        return skip_x, skip_y
    cross_pad = max(4.0 * sc, 5.0 * g_scale * sc)
    x_side_counts = {
        True: sum(1 for item in planned_x_labels if item[0] < ox),
        False: sum(1 for item in planned_x_labels if item[0] >= ox),
    }
    y_side_counts = {
        True: sum(1 for item in planned_y_labels if item[1] > oy),
        False: sum(1 for item in planned_y_labels if item[1] <= oy),
    }
    for xi, (px, _, _, _, bx) in enumerate(planned_x_labels):
        if xi in skip_x:
            continue
        for yi, (_, lbl_y, _, _, by) in enumerate(planned_y_labels):
            if yi in skip_y:
                continue
            dx = max(0.0, max(bx[0] - by[2], by[0] - bx[2]))
            dy = max(0.0, max(bx[1] - by[3], by[1] - bx[3]))
            if dx < cross_pad and dy < cross_pad:
                x_side, y_side = px < ox, lbl_y > oy
                if y_side_counts[y_side] > x_side_counts[x_side]:
                    skip_y.add(yi)
                    y_side_counts[y_side] -= 1
                else:
                    skip_x.add(xi)
                    x_side_counts[x_side] -= 1
                    break
    return skip_x, skip_y


def compute_auto_step(v_min: float, v_max: float, max_ticks: int = 8) -> float:
    """Computes clean 1/2/5 x 10^n axis tick step for the given value range."""
    span = v_max - v_min
    if span <= 0:
        return 1.0
    raw_step = span / max_ticks
    mag = 10 ** math.floor(math.log10(raw_step))
    rel = raw_step / mag
    if rel < 1.5:
        return 1.0 * mag
    if rel < 3.0:
        return 2.0 * mag
    if rel < 7.0:
        return 5.0 * mag
    return 10.0 * mag


def compute_linear_ticks(v_min: float, v_max: float, step: float, minor: int, explicit_ticks: list = None):
    """Generates (majors, minors) tick positions for linear axes."""
    if explicit_ticks is not None:
        majors = [v for v in explicit_ticks if v_min - 1e-9 <= v <= v_max + 1e-9]
        minors = []
        if minor > 0 and len(majors) >= 2:
            for i in range(len(majors) - 1):
                sub = (majors[i + 1] - majors[i]) / (minor + 1)
                for j in range(1, minor + 1):
                    minors.append(round(majors[i] + j * sub, 10))
        return majors, minors

    majors, minors = [], []
    if step is None or step <= 0:
        return majors, minors

    eps = step * 1e-6
    n_start = math.ceil((v_min - eps) / step)
    n_end = math.floor((v_max + eps) / step)
    majors = [0.0 if n == 0 else round(n * step, 10) for n in range(n_start, n_end + 1)]

    if minor > 0:
        sub = step / (minor + 1)
        sub_eps = sub * 1e-6
        m_start = math.ceil((v_min - sub_eps) / sub)
        m_end = math.floor((v_max + sub_eps) / sub)
        major_set = set(majors)
        for m in range(m_start, m_end + 1):
            rv = 0.0 if m == 0 else round(m * sub, 10)
            if rv not in major_set:
                minors.append(rv)
    return majors, minors


def compute_log_ticks(v_min: float, v_max: float, explicit_ticks: list = None):
    """Decade-based tick generation for log-scaled axes (1, 2, 5 x 10^n)."""
    if explicit_ticks is not None:
        return [v for v in explicit_ticks if v_min - 1e-12 <= v <= v_max * (1 + 1e-9)], []
    v_min = max(v_min, 1e-12)
    v_max = max(v_max, v_min * 10)
    lo = math.floor(math.log10(v_min))
    hi = math.ceil(math.log10(v_max))
    majors, minors = [], []
    for e in range(lo, hi + 1):
        base = 10 ** e
        if v_min - 1e-9 <= base <= v_max + 1e-9:
            majors.append(base)
        for m in (2, 3, 4, 5, 6, 7, 8, 9):
            val = m * base
            if v_min - 1e-9 <= val <= v_max + 1e-9:
                minors.append(val)
    return majors, minors


__all__ = [
    "_AxisRenderCtx",
    "scale_axis_forward",
    "scale_axis_inverse",
    "format_axis_tick",
    "draw_styled_line",
    "calculate_arrowhead_points",
    "get_arrowhead_length",
    "is_in_arrowhead",
    "_draw_head_polygon",
    "draw_axis_arrow",
    "draw_axes_legend",
    "resolve_tick_label_collisions",
    "compute_auto_step",
    "compute_linear_ticks",
    "compute_log_ticks",
]
