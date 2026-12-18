"""
Google Skia Graphics Engine — High-CTR Visual Marketing Elements.
Specialized visual indicators for thumbnails, infographics, posters, and social graphics:
- Curved Highlight Arrows (Bézier spline with arrowhead and glow)
- Emphasis Rings / Callout Circles (Curiosity circles with soft glow)
- Versus "VS" Badges (High-energy comparison medallions)
- High-CTR Stat KPI Cards (Glowing metrics with delta indicators)
"""

import math
from typing import Optional, Tuple
import skia

from engine.core.font import get_font
from engine.core.rect import Rect
from engine.core.surface import _parse_color

__all__ = [
    "draw_curved_arrow",
    "draw_emphasis_ring",
    "draw_stat_card",
    "draw_versus_badge",
]


def _draw_curved_arrowhead(
    canvas: skia.Canvas,
    tx: float,
    ty: float,
    ex: float,
    ey: float,
    head_size: float,
    color: Tuple[int, int, int],
) -> None:
    """Draws the triangular tip along tangent ``(tx, ty)`` anchored at ``(ex, ey)``."""
    angle = math.atan2(ty, tx)
    head_angle = math.radians(28)
    head_path = skia.Path()
    head_path.moveTo(ex, ey)
    head_path.lineTo(ex - head_size * math.cos(angle - head_angle), ey - head_size * math.sin(angle - head_angle))
    head_path.lineTo(ex - head_size * math.cos(angle + head_angle), ey - head_size * math.sin(angle + head_angle))
    head_path.close()
    canvas.drawPath(head_path, skia.Paint(Color=_parse_color(color, 1.0), Style=skia.Paint.kFill_Style, AntiAlias=True))


def draw_curved_arrow(
    canvas: skia.Canvas,
    start: Tuple[float, float],
    end: Tuple[float, float],
    control: Optional[Tuple[float, float]] = None,
    color: Tuple[int, int, int] = (255, 215, 64),
    width: float = 6.0,
    head_size: float = 24.0,
    glow: bool = True,
) -> None:
    """Draws a dynamic curved highlight arrow from ``start`` to ``end`` with an arrowhead."""
    sx, sy = float(start[0]), float(start[1])
    ex, ey = float(end[0]), float(end[1])
    if control is None:
        dx, dy = ex - sx, ey - sy
        cx, cy = (sx + ex) * 0.5 - dy * 0.25, (sy + ey) * 0.5 + dx * 0.25
    else:
        cx, cy = float(control[0]), float(control[1])

    tx, ty = ex - cx, ey - cy
    t_len = math.hypot(tx, ty)
    if t_len < 1e-4:
        tx, ty = ex - sx, ey - sy
        t_len = math.hypot(tx, ty)
    if t_len < 1e-4:
        return

    ux, uy = tx / t_len, ty / t_len
    eff_head = max(4.0, float(head_size))
    chord_len = math.hypot(ex - sx, ey - sy)
    # Trim the stem endpoint inside the arrowhead base so kRound_Cap never pokes past (ex, ey).
    trim = min(eff_head * 0.65, max(0.0, chord_len * 0.45))
    stem_ex, stem_ey = ex - ux * trim, ey - uy * trim

    path = skia.Path()
    path.moveTo(sx, sy)
    path.quadTo(cx, cy, stem_ex, stem_ey)
    if glow:
        p_glow = skia.Paint(
            Color=skia.ColorSetARGB(160, 0, 0, 0), Style=skia.Paint.kStroke_Style,
            StrokeWidth=width + 6.0, StrokeCap=skia.Paint.kRound_Cap,
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 8.0), AntiAlias=True,
        )
        canvas.drawPath(path, p_glow)

    p_stem = skia.Paint(Color=_parse_color(color, 1.0), Style=skia.Paint.kStroke_Style, StrokeWidth=width, StrokeCap=skia.Paint.kRound_Cap, AntiAlias=True)
    canvas.drawPath(path, p_stem)
    _draw_curved_arrowhead(canvas, tx, ty, ex, ey, eff_head, color)


def draw_emphasis_ring(
    canvas: skia.Canvas,
    center: Tuple[float, float],
    radius: float,
    color: Tuple[int, int, int] = (255, 60, 60),
    stroke_width: float = 6.0,
    glow: bool = True,
) -> None:
    """Draws a glowing curiosity / emphasis callout circle."""
    cx, cy, r = float(center[0]), float(center[1]), float(radius)
    if glow:
        p_glow = skia.Paint(
            Color=_parse_color(color, 0.4), Style=skia.Paint.kStroke_Style,
            StrokeWidth=stroke_width + 12.0, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 12.0), AntiAlias=True,
        )
        canvas.drawCircle(cx, cy, r, p_glow)
        p_shadow = skia.Paint(Color=skia.ColorSetARGB(140, 0, 0, 0), Style=skia.Paint.kStroke_Style, StrokeWidth=stroke_width + 4.0, AntiAlias=True)
        canvas.drawCircle(cx + 2, cy + 3, r, p_shadow)
    canvas.drawCircle(cx, cy, r, skia.Paint(Color=_parse_color(color, 1.0), Style=skia.Paint.kStroke_Style, StrokeWidth=stroke_width, AntiAlias=True))


def draw_versus_badge(
    canvas: skia.Canvas,
    center: Tuple[float, float],
    text: str = "VS",
    radius: float = 44.0,
    accent_color: Tuple[int, int, int] = (255, 215, 64),
    bg_color: Tuple[int, int, int] = (15, 20, 32),
    font: str = "Inter",
) -> Rect:
    """Draws a bold, high-energy 'VS' comparison medallion."""
    cx, cy, r = float(center[0]), float(center[1]), max(4.0, float(radius))
    inner_r = max(1.0, r - 3.5)
    font_size = max(8, int(r * 0.9))
    p_shadow = skia.Paint(Color=skia.ColorSetARGB(160, 0, 0, 0), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 16.0), AntiAlias=True)
    canvas.drawCircle(cx + 4, cy + 8, r, p_shadow)
    canvas.drawCircle(cx, cy, r, skia.Paint(Color=_parse_color(accent_color, 1.0), AntiAlias=True))
    canvas.drawCircle(cx, cy, inner_r, skia.Paint(Color=_parse_color(bg_color, 1.0), AntiAlias=True))
    get_font(font, size=font_size, bold=True).draw_to_canvas(canvas, text, pos=(cx, cy + 2.0), color=accent_color, anchor="center")
    return Rect(cx - r, cy - r, r * 2.0, r * 2.0)


def _draw_stat_delta_badge(
    canvas: skia.Canvas,
    dx: float,
    dy: float,
    dw: float,
    dh: float,
    delta: str,
    accent_color: Tuple[int, int, int],
    font_delta,
) -> None:
    """Renders the compact delta pill badge at ``(dx, dy)`` inside a KPI card."""
    d_bw = 1.0
    d_box = skia.Rect.MakeXYWH(dx, dy, dw + 16, dh + 10)
    canvas.drawRRect(skia.RRect.MakeRectXY(d_box, 10.0, 10.0), skia.Paint(Color=_parse_color(accent_color, 0.18), AntiAlias=True))
    inset_d = d_box.makeInset(d_bw * 0.5, d_bw * 0.5)
    canvas.drawRRect(
        skia.RRect.MakeRectXY(inset_d, 9.5, 9.5),
        skia.Paint(Color=_parse_color(accent_color, 0.40), Style=skia.Paint.kStroke_Style, StrokeWidth=d_bw, AntiAlias=True),
    )
    font_delta.draw_to_canvas(canvas, delta, pos=(dx + 8, dy + 5), color=accent_color, anchor="topleft")


def draw_stat_card(
    canvas: skia.Canvas,
    pos: Tuple[float, float],
    value: str,
    label: str,
    delta: Optional[str] = None,
    width: float = 280.0,
    height: float = 140.0,
    bg_color: Tuple[int, int, int] = (18, 24, 38),
    border_color: Tuple[int, int, int] = (45, 65, 100),
    accent_color: Tuple[int, int, int] = (0, 229, 255),
    radius: float = 12.0,
    font: str = "Inter",
) -> Rect:
    """Renders an executive/creator KPI card with bold metric value and delta badge."""
    x, y, w, h = float(pos[0]), float(pos[1]), max(40.0, float(width)), max(40.0, float(height))
    card_rect = skia.Rect.MakeXYWH(x, y, w, h)
    card_rrect = skia.RRect.MakeRectXY(card_rect, radius, radius)
    p_shadow = skia.Paint(Color=skia.ColorSetARGB(120, 0, 0, 0), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 16.0), AntiAlias=True)
    canvas.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x + 2, y + 8, w, h), radius, radius), p_shadow)
    canvas.drawRRect(card_rrect, skia.Paint(Color=_parse_color(bg_color, 0.92), AntiAlias=True))

    val_font = get_font(font, size=38, bold=True)
    lbl_font = get_font(font, size=15, bold=False)
    vw, vh = val_font.text_size(value)
    _, lh = lbl_font.text_size(label)

    # Pick label text contrast from background luminance
    bg_r, bg_g, bg_b = (int(bg_color[0]), int(bg_color[1]), int(bg_color[2])) if isinstance(bg_color, (tuple, list)) and len(bg_color) >= 3 else (18, 24, 38)
    is_dark_bg = (0.2126 * bg_r + 0.7152 * bg_g + 0.0722 * bg_b) < 128.0
    lbl_col = (180, 200, 225) if is_dark_bg else (55, 65, 81)

    canvas.save()
    canvas.clipRRect(card_rrect, doAntiAlias=True)
    value_x, value_y = x + 20.0, y + 20.0
    if delta:
        font_delta = get_font(font, size=12, bold=True)
        dw, dh = font_delta.text_size(delta)
        pill_w, pill_h = dw + 16.0, dh + 10.0
        top_dx = x + w - pill_w - 16.0
        if top_dx >= value_x + vw + 12.0:
            label_y = value_y + vh + 10.0
            val_font.draw_to_canvas(canvas, value, pos=(value_x, value_y), color=accent_color, anchor="topleft")
            lbl_font.draw_to_canvas(canvas, label, pos=(value_x, label_y), color=lbl_col, anchor="topleft")
            _draw_stat_delta_badge(canvas, top_dx, y + 24.0, dw, dh, delta, accent_color, font_delta)
        else:
            # Place delta pill cleanly below label so wide metric & delta copy never collide
            value_y = y + 16.0
            label_y = value_y + vh + 6.0
            delta_y = label_y + lh + 10.0
            val_font.draw_to_canvas(canvas, value, pos=(value_x, value_y), color=accent_color, anchor="topleft")
            lbl_font.draw_to_canvas(canvas, label, pos=(value_x, label_y), color=lbl_col, anchor="topleft")
            _draw_stat_delta_badge(canvas, value_x, delta_y, dw, dh, delta, accent_color, font_delta)
    else:
        val_font.draw_to_canvas(canvas, value, pos=(value_x, y + 24.0), color=accent_color, anchor="topleft")
        lbl_font.draw_to_canvas(canvas, label, pos=(value_x, y + 84.0), color=lbl_col, anchor="topleft")
    canvas.restore()

    bw = 1.5
    inset_rect = card_rect.makeInset(bw * 0.5, bw * 0.5)
    inset_r = max(0.0, radius - bw * 0.5)
    canvas.drawRRect(
        skia.RRect.MakeRectXY(inset_rect, inset_r, inset_r),
        skia.Paint(Color=_parse_color(border_color, 0.7), Style=skia.Paint.kStroke_Style, StrokeWidth=bw, AntiAlias=True),
    )
    return Rect(x, y, w, h)
