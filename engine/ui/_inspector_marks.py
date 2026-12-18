"""Highlighter strokes, redaction bars, rubber stamps, document sheets, and photo cutouts."""

import math
from typing import Tuple, List, Optional, Union, Any
import skia

from engine.core.surface import _extract_rgb_float
from engine.core.font import get_font
from engine.core.rect import canvas_ui_scale
from engine.ui.cards import resolve_skia_canvas
from ._inspector_palettes import HIGHLIGHTER_PALETTES, STAMP_PRESETS, resolve_rgb_float


def _draw_single_highlighter_stroke(
    canvas: skia.Canvas,
    rect: Tuple[float, float, float, float],
    progress: float,
    rgb01: Tuple[float, float, float],
    eff_a: float,
    chisel_angle_deg: float,
    wet_ink: bool,
) -> None:
    """Internal helper to draw single highlighter stroke."""
    x, y, w, h = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
    if w <= 0.0 or h <= 0.0:
        return
    r, g, b = rgb01
    ui_sc = canvas_ui_scale(canvas)
    sweep_w = w * progress
    slant_dx = math.tan(math.radians(chisel_angle_deg)) * (h * 0.5) if chisel_angle_deg != 0.0 else 0.0

    path = skia.Path()
    path.moveTo(x + slant_dx, y)
    path.lineTo(x + sweep_w + slant_dx, y)
    path.lineTo(x + sweep_w - slant_dx, y + h)
    path.lineTo(x - slant_dx, y + h)
    path.close()

    corner_effect = skia.CornerPathEffect.Make(1.8 * ui_sc) if wet_ink else None
    p_ink = skia.Paint(Color4f=skia.Color4f(r, g, b, eff_a), AntiAlias=True, BlendMode=skia.BlendMode.kMultiply)
    if corner_effect:
        p_ink.setPathEffect(corner_effect)
    canvas.drawPath(path, p_ink)

    if wet_ink and eff_a > 0.05:
        meniscus = skia.Paint(
            Color4f=skia.Color4f(r * 0.90, g * 0.90, b * 0.90, eff_a * 0.32),
            AntiAlias=True, BlendMode=skia.BlendMode.kMultiply,
            Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.5, 1.0 * ui_sc),
        )
        canvas.drawLine(x + slant_dx, y, x + sweep_w + slant_dx, y, meniscus)
        canvas.drawLine(x - slant_dx, y + h, x + sweep_w - slant_dx, y + h, meniscus)

        p_wet = skia.Paint(
            Color4f=skia.Color4f(r, g, b, eff_a * 0.16), AntiAlias=True, BlendMode=skia.BlendMode.kMultiply,
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 2.0 * ui_sc),
        )
        if corner_effect:
            p_wet.setPathEffect(corner_effect)
        canvas.drawPath(path, p_wet)


def draw_highlighter_stroke(
    canvas: skia.Canvas,
    rect: Union[Tuple[float, float, float, float], List[Tuple[float, float, float, float]], Any],
    progress: float = 1.0,
    color: Union[str, Tuple[int, int, int]] = "yellow",
    alpha: float = 0.78,
    chisel_angle_deg: float = 0.0,
    wet_ink: bool = True,
) -> None:
    """Renders an animated chisel-tip highlighter stroke across single or multi-line bounds."""
    p = max(0.0, min(1.0, float(progress)))
    if p <= 0.001:
        return
    canvas = resolve_skia_canvas(canvas)

    if isinstance(rect, (list, tuple)) and len(rect) > 0 and isinstance(rect[0], (list, tuple)):
        total_lines = len(rect)
        for i, line_rect in enumerate(rect):
            line_start, line_end = i / float(total_lines), (i + 1) / float(total_lines)
            if p > line_start:
                draw_highlighter_stroke(
                    canvas, line_rect,
                    progress=min(1.0, (p - line_start) / max(0.0001, line_end - line_start)),
                    color=color, alpha=alpha, chisel_angle_deg=chisel_angle_deg, wet_ink=wet_ink,
                )
        return

    rgb01 = resolve_rgb_float(color, HIGHLIGHTER_PALETTES, kind="highlighter color")
    _draw_single_highlighter_stroke(canvas, rect, p, rgb01, max(0.0, min(1.0, float(alpha))), chisel_angle_deg, wet_ink)


def _build_jitter_redaction_path(x: float, y: float, span_w: float, h: float, pad_v: float, ui_sc: float) -> skia.Path:
    """Internal helper to build jitter redaction path."""
    steps = max(4, min(20, int(span_w / max(8.0, 14.0 * ui_sc))))
    path = skia.Path()
    path.moveTo(x, y - pad_v)
    for i in range(1, steps + 1):
        dy = math.sin(i * 1.7 + x * 0.05) * (0.9 * ui_sc)
        path.lineTo(x + span_w * (i / float(steps)), y - pad_v + dy)
    for i in range(steps, -1, -1):
        dy = math.cos(i * 1.9 + y * 0.05) * (0.9 * ui_sc)
        path.lineTo(x + span_w * (i / float(steps)), y + h + pad_v + dy)
    path.close()
    return path


def draw_redaction_bar(
    canvas: skia.Canvas,
    rect: Tuple[float, float, float, float],
    progress: float = 1.0,
    color: Tuple[int, int, int] = (16, 18, 22),
    alpha: float = 1.0,
    jitter: bool = True,
    wet_edges: bool = True,
) -> None:
    """Renders an animated Sharpie censorship / redaction strike across `rect`."""
    p = max(0.0, min(1.0, float(progress)))
    if p <= 0.001:
        return
    canvas = resolve_skia_canvas(canvas)
    x, y, w, h = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
    if w <= 0.0 or h <= 0.0:
        return
    r, g, b = _extract_rgb_float(color)
    eff_a, ui_sc = max(0.0, min(1.0, float(alpha))), canvas_ui_scale(canvas)
    cr, pad_v, span_w = min(3.0 * ui_sc, h * 0.20), 1.0 * ui_sc, w * p

    p_fill = skia.Paint(Color4f=skia.Color4f(r, g, b, eff_a), AntiAlias=True, Style=skia.Paint.kFill_Style)
    p_bleed = skia.Paint(
        Color4f=skia.Color4f(r, g, b, 0.28 * eff_a), AntiAlias=True, Style=skia.Paint.kStroke_Style,
        StrokeWidth=2.0 * ui_sc, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 1.5 * ui_sc),
    )
    if jitter and span_w > 4.0 * ui_sc:
        path = _build_jitter_redaction_path(x, y, span_w, h, pad_v, ui_sc)
        if wet_edges:
            canvas.drawPath(path, p_bleed)
        canvas.drawPath(path, p_fill)
        return

    bar_rect = skia.Rect(x, y - pad_v, x + span_w, y + h + pad_v)
    if wet_edges:
        canvas.drawRoundRect(bar_rect, cr, cr, p_bleed)
    canvas.drawRoundRect(bar_rect, cr, cr, p_fill)


def _draw_stamp_speckles(canvas: skia.Canvas, box_w: float, box_h: float, clean_len: int, rgb01: Tuple[float, float, float], eff_a: float, ui_sc: float) -> None:
    """Internal helper to draw stamp speckles."""
    r, g, b = rgb01
    p_speck = skia.Paint(Color4f=skia.Color4f(r, g, b, 0.22 * eff_a), AntiAlias=True)
    for i in range(14):
        sx = math.sin(i * 2.3 + clean_len) * (box_w * 0.44)
        sy = math.cos(i * 3.1 + clean_len) * (box_h * 0.40)
        canvas.drawCircle(sx, sy, (0.8 + (i % 3) * 0.45) * ui_sc, p_speck)


def draw_archival_stamp(
    canvas: skia.Canvas,
    text: str = "DECLASSIFIED",
    pos: Tuple[float, float] = (960.0, 540.0),
    angle_deg: Optional[float] = None,
    color: Optional[Tuple[int, int, int]] = None,
    size: float = 24.0,
    alpha: float = 0.90,
    grunge: bool = True,
    border_width: Optional[float] = None,
    font_name: str = "Inter",
) -> None:
    """Renders a slanted vintage rubber stamp with double border box and typography."""
    eff_a = max(0.0, min(1.0, float(alpha)))
    if eff_a < 0.01:
        return
    canvas = resolve_skia_canvas(canvas)
    ui_sc = canvas_ui_scale(canvas)
    preset = STAMP_PRESETS.get(text.upper(), {})
    ang = float(angle_deg if angle_deg is not None else preset.get("angle", -10.0))
    col = color if color is not None else preset.get("color", (195, 35, 45))
    bw = float(border_width if border_width is not None else preset.get("border", 2.5)) * ui_sc
    r, g, b = _extract_rgb_float(col)

    eff_size = float(size) * ui_sc
    clean_text = str(text).upper()
    font_wrapper = get_font(font_name, max(6, int(round(eff_size))), bold=True)
    sk_font = getattr(font_wrapper, "skia_font", font_wrapper)
    text_w, text_h = sk_font.measureText(clean_text), eff_size * 0.9
    box_w, box_h = text_w + eff_size * 1.40, text_h + eff_size * 0.70

    canvas.save()
    canvas.translate(float(pos[0]), float(pos[1]))
    canvas.rotate(ang)
    outer_pe = skia.DiscretePathEffect.Make(6.0 * ui_sc, 0.7 * ui_sc) if grunge else None
    for inset_extra, stroke_w, a_mul, rad_base in ((0.0, bw, 0.88, 3.0), (3.5 * ui_sc, max(0.75 * ui_sc, bw * 0.4), 0.65, 1.5)):
        rct = skia.Rect(-box_w * 0.5 + inset_extra, -box_h * 0.5 + inset_extra, box_w * 0.5 - inset_extra, box_h * 0.5 - inset_extra)
        p_bdr = skia.Paint(Color4f=skia.Color4f(r, g, b, eff_a * a_mul), Style=skia.Paint.kStroke_Style, StrokeWidth=stroke_w, AntiAlias=True)
        if outer_pe:
            p_bdr.setPathEffect(outer_pe)
        ir = max(0.0, rad_base * ui_sc - stroke_w * 0.5)
        canvas.drawRoundRect(rct.makeInset(stroke_w * 0.5, stroke_w * 0.5), ir, ir, p_bdr)

    canvas.drawString(clean_text, -text_w * 0.5, text_h * 0.38, sk_font, skia.Paint(Color4f=skia.Color4f(r, g, b, eff_a * 0.92), AntiAlias=True))
    if grunge:
        _draw_stamp_speckles(canvas, box_w, box_h, len(clean_text), (r, g, b), eff_a, ui_sc)
    canvas.restore()


def _draw_document_paper_base(
    canvas: skia.Canvas,
    x: float,
    y: float,
    w: float,
    h: float,
    rgb_p: Tuple[float, float, float],
    eff_a: float,
    corner_fold: bool,
    shadow: bool,
    sc: float,
) -> None:
    """Internal helper to draw document paper base."""
    r_p, g_p, b_p = rgb_p
    if shadow and eff_a > 0.05:
        canvas.drawRect(skia.Rect(x + 2 * sc, y + 10 * sc, x + w + 2 * sc, y + h + 10 * sc), skia.Paint(
            Color4f=skia.Color4f(0.0, 0.0, 0.0, 0.16 * eff_a), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 24.0 * sc), AntiAlias=True,
        ))
        canvas.drawRect(skia.Rect(x, y + 4 * sc, x + w, y + h + 4 * sc), skia.Paint(
            Color4f=skia.Color4f(0.0, 0.0, 0.0, 0.22 * eff_a), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 8.0 * sc), AntiAlias=True,
        ))

    fold_sz = min(28.0 * sc, min(w, h) * 0.10) if corner_fold else 0.0
    doc_path = skia.Path()
    doc_path.moveTo(x, y)
    doc_path.lineTo(x + w - fold_sz, y)
    if corner_fold:
        doc_path.lineTo(x + w, y + fold_sz)
    doc_path.lineTo(x + w, y + h)
    doc_path.lineTo(x, y + h)
    doc_path.close()
    canvas.drawPath(doc_path, skia.Paint(Color4f=skia.Color4f(r_p, g_p, b_p, eff_a), AntiAlias=True, Style=skia.Paint.kFill_Style))

    if corner_fold:
        flap = skia.Path()
        flap.moveTo(x + w - fold_sz, y)
        flap.lineTo(x + w, y + fold_sz)
        flap.lineTo(x + w - fold_sz, y + fold_sz)
        flap.close()
        canvas.drawPath(flap, skia.Paint(Color4f=skia.Color4f(0.0, 0.0, 0.0, 0.15 * eff_a), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 3.0 * sc), AntiAlias=True))
        canvas.drawPath(flap, skia.Paint(Color4f=skia.Color4f(r_p * 0.92, g_p * 0.92, b_p * 0.92, eff_a), AntiAlias=True, Style=skia.Paint.kFill_Style))
    canvas.drawPath(doc_path, skia.Paint(Color4f=skia.Color4f(0.2, 0.2, 0.2, 0.18 * eff_a), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, 1.0 * sc), AntiAlias=True))


def draw_document_sheet(
    canvas: skia.Canvas,
    rect: Tuple[float, float, float, float],
    title: Optional[str] = "DECLASSIFIED REPORT",
    subtitle: Optional[str] = "NATIONAL SECURITY ARCHIVE",
    body_lines: Optional[List[str]] = None,
    paper_color: Tuple[int, int, int] = (248, 246, 240),
    alpha: float = 1.0,
    corner_fold: bool = True,
    shadow: bool = True,
    scale: Optional[float] = None,
) -> None:
    """Renders an investigative document sheet with corner fold, drop shadow, and typography."""
    eff_a = max(0.0, min(1.0, float(alpha)))
    if eff_a < 0.01:
        return
    canvas = resolve_skia_canvas(canvas)
    sc = max(0.1, float(scale if scale is not None else canvas_ui_scale(canvas)))
    x, y, w, h = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])

    _draw_document_paper_base(canvas, x, y, w, h, _extract_rgb_float(paper_color), eff_a, corner_fold, shadow, sc)
    header_y, pad_x = y + 28.0 * sc, 32.0 * sc
    if subtitle:
        f_sub = getattr(get_font("Inter", max(6, int(round(11 * sc))), bold=True), "skia_font", None)
        canvas.drawString(subtitle.upper(), x + pad_x, header_y, f_sub, skia.Paint(Color4f=skia.Color4f(0.45, 0.45, 0.48, eff_a), AntiAlias=True))
        header_y += 20.0 * sc
    if title:
        f_tit = getattr(get_font("Inter", max(8, int(round(18 * sc))), bold=True), "skia_font", None)
        canvas.drawString(title.upper(), x + pad_x, header_y, f_tit, skia.Paint(Color4f=skia.Color4f(0.12, 0.14, 0.18, eff_a), AntiAlias=True))
        header_y += 16.0 * sc

    canvas.drawLine(x + pad_x, header_y, x + w - pad_x, header_y, skia.Paint(Color4f=skia.Color4f(0.2, 0.2, 0.2, 0.20 * eff_a), StrokeWidth=max(1.0, 1.0 * sc)))
    header_y += 24.0 * sc
    if body_lines:
        f_body = getattr(get_font("Inter", max(6, int(round(13 * sc))), bold=False), "skia_font", None)
        p_body = skia.Paint(Color4f=skia.Color4f(0.22, 0.24, 0.28, eff_a * 0.95), AntiAlias=True)
        line_h, cur_y = 22.0 * sc, header_y
        for line in body_lines:
            if cur_y + line_h > y + h - 20.0 * sc:
                break
            canvas.drawString(str(line), x + pad_x, cur_y, f_body, p_body)
            cur_y += line_h


def get_document_line_rect(
    doc_rect: Tuple[float, float, float, float],
    line_idx: int,
    body_lines: Optional[List[str]] = None,
    scale: Optional[float] = None,
    has_title: bool = True,
    has_subtitle: bool = True,
    pad_horiz: float = 6.0,
    height: float = 20.0,
    canvas: Optional[skia.Canvas] = None,
) -> Tuple[float, float, float, float]:
    """Calculates the centered highlight/redaction bounding box `(x, y, w, h)` for a document body line."""
    eff_scale = scale if scale is not None else (canvas_ui_scale(canvas) if canvas is not None else 1.0)
    sc = max(0.1, float(eff_scale))
    x, y, w, _ = float(doc_rect[0]), float(doc_rect[1]), float(doc_rect[2]), float(doc_rect[3])
    pad_x = 32.0 * sc
    header_y = y + 28.0 * sc + (20.0 * sc if has_subtitle else 0.0) + (16.0 * sc if has_title else 0.0) + 24.0 * sc
    baseline_y = header_y + line_idx * (22.0 * sc)

    f_body = get_font("Inter", max(6, int(round(13 * sc))), bold=False).skia_font
    metrics = f_body.getMetrics()
    line_center_y = baseline_y - ((-metrics.fAscent) - metrics.fDescent) * 0.5
    eff_h = height * sc
    hl_y, hl_x = line_center_y - eff_h * 0.5, (x + pad_x) - (pad_horiz * sc)
    text_w = f_body.measureText(str(body_lines[line_idx])) if (body_lines and 0 <= line_idx < len(body_lines)) else (w - pad_x * 2.0)
    return (hl_x, hl_y, text_w + pad_horiz * 2.0 * sc, eff_h)


def _resolve_snapshot_image(image_snapshot: Any) -> Optional[skia.Image]:
    """Internal helper to resolve snapshot image."""
    if hasattr(image_snapshot, "surface"):
        return image_snapshot.surface.makeImageSnapshot()
    if isinstance(image_snapshot, skia.Image):
        return image_snapshot
    if isinstance(image_snapshot, str):
        return skia.Image.open(image_snapshot)
    if hasattr(image_snapshot, "makeImageSnapshot"):
        return image_snapshot.makeImageSnapshot()
    return None


def draw_photo_cutout(
    canvas: skia.Canvas,
    image_snapshot: Any,
    pos: Tuple[float, float],
    size: Optional[Tuple[float, float]] = None,
    sticker_border: float = 4.0,
    border_color: Tuple[int, int, int] = (255, 255, 255),
    rotation_deg: float = 0.0,
    alpha: float = 1.0,
    shadow: bool = True,
) -> None:
    """Renders an archival photo cutout with elevated paper shadow and sticker border."""
    eff_a = max(0.0, min(1.0, float(alpha)))
    if eff_a < 0.01 or image_snapshot is None:
        return
    canvas = resolve_skia_canvas(canvas)
    img = _resolve_snapshot_image(image_snapshot)
    if img is None:
        return

    ui_sc = canvas_ui_scale(canvas)
    img_w = float(size[0]) if size is not None else float(img.width())
    img_h = float(size[1]) if size is not None else float(img.height())

    canvas.save()
    canvas.translate(float(pos[0]), float(pos[1]))
    if abs(rotation_deg) > 0.01:
        canvas.rotate(float(rotation_deg))

    rect = skia.Rect(-img_w * 0.5, -img_h * 0.5, img_w * 0.5, img_h * 0.5)
    if shadow:
        dx_sh, dy_sh = 2.0 * ui_sc, 6.0 * ui_sc
        canvas.drawRect(
            skia.Rect(rect.left() + dx_sh, rect.top() + dy_sh, rect.right() + dx_sh, rect.bottom() + dy_sh),
            skia.Paint(Color4f=skia.Color4f(0.0, 0.0, 0.0, 0.28 * eff_a), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 16.0 * ui_sc), AntiAlias=True),
        )
    if sticker_border > 0.5:
        sb = float(sticker_border) * ui_sc
        r_b, g_b, b_b = _extract_rgb_float(border_color)
        canvas.drawRect(
            skia.Rect(rect.left() - sb, rect.top() - sb, rect.right() + sb, rect.bottom() + sb),
            skia.Paint(Color4f=skia.Color4f(r_b, g_b, b_b, eff_a), AntiAlias=True, Style=skia.Paint.kFill_Style),
        )
    canvas.drawImageRect(img, rect, skia.SamplingOptions(), skia.Paint(Color4f=skia.Color4f(1.0, 1.0, 1.0, eff_a), AntiAlias=True))
    canvas.restore()


__all__ = [
    "draw_archival_stamp",
    "draw_document_sheet",
    "draw_highlighter_stroke",
    "draw_photo_cutout",
    "draw_redaction_bar",
    "get_document_line_rect",
]
