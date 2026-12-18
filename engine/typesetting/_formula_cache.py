"""Raster symbol surface caching and progressive reveal helpers for Formula."""

import math
from typing import Any, List, Optional, Tuple
import skia

from engine.core import Surface, _parse_color
from engine.typesetting.parser import build_skia_path
from ._spark_anim import (
    draw_luminous_pulse_path,
    draw_revealing_stroke_path,
    measure_path_length,
    parse_hex_rgb,
)

__all__ = [
    "build_symbol_cache",
    "draw_revealing_symbol",
]


def _draw_glow_passes(
    canvas: skia.Canvas,
    glyph_path: skia.Path,
    style: Any,
    g_col: Tuple[int, int, int],
    sw_pix: float,
    cache_sc: float,
    glow_radius: float,
    glow_alpha: float,
) -> None:
    """Draws two-tier Gaussian vector glow halos under a cached glyph symbol."""
    for mult, alpha_scale in ((1.5, 0.45), (0.6, 0.75)):
        sigma = float(max(2.0, glow_radius * cache_sc * mult)) if mult < 1.0 else float(glow_radius * cache_sc * mult)
        a_byte = max(0, min(255, int(glow_alpha * alpha_scale * 255)))
        paint = skia.Paint(
            Color=skia.ColorSetARGB(a_byte, int(g_col[0]), int(g_col[1]), int(g_col[2])),
            Style=style,
            StrokeWidth=sw_pix if style == skia.Paint.kStroke_Style else 0.0,
            StrokeCap=skia.Paint.kRound_Cap,
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, sigma),
            AntiAlias=True,
        )
        canvas.drawPath(glyph_path, paint)


def _rasterize_cached_symbol(
    formula: Any,
    idx: int,
    sym: List[List[Tuple[float, float]]],
    cache_sc: float,
) -> Optional[Tuple[Any, ...]]:
    """Builds one cached ``Surface`` and vector path metadata for symbol ``idx``."""
    sym_col = formula.color[:3]
    if idx < len(formula._symbol_colors) and formula._symbol_colors[idx]:
        parsed = parse_hex_rgb(formula._symbol_colors[idx])
        if parsed is not None:
            sym_col = parsed
    g_col = (formula.glow_color if formula.glow_color is not None else sym_col)[:3]

    flat_x = [p[0] for sub in sym for p in sub]
    flat_y = [p[1] for sub in sym for p in sub]
    if not flat_x or not flat_y:
        return None

    min_x, max_x = min(flat_x), max(flat_x)
    min_y, max_y = min(flat_y), max(flat_y)
    pad_val = 18.0 + ((formula.glow_radius * 2.5) if formula.glow else 0.0)
    pad_scaled = pad_val * cache_sc
    target_w = max(4, int((max_x - min_x) * cache_sc + pad_scaled * 2.0))
    target_h = max(4, int((max_y - min_y) * cache_sc + pad_scaled * 2.0))
    off_x, off_y = pad_scaled - min_x * cache_sc, pad_scaled - min_y * cache_sc

    temp = Surface(target_w, target_h, transparent=True)
    segs = formula._symbol_segs[idx] if idx < len(formula._symbol_segs) else []
    shift_y = formula._symbol_shifts[idx] if idx < len(formula._symbol_shifts) else 0.0
    scale_tot = formula._formula_scale * cache_sc
    if segs:
        glyph_path = build_skia_path(
            segs, shift_y=shift_y, offset_x=off_x - formula._formula_min_x * scale_tot,
            offset_y=off_y - formula._formula_min_y * scale_tot, scale=scale_tot,
        )
    else:
        glyph_path = skia.Path()
        glyph_path.setFillType(skia.PathFillType.kEvenOdd)
        for sub in sym:
            if len(sub) > 2:
                glyph_path.moveTo(float(sub[0][0] * cache_sc + off_x), float(sub[0][1] * cache_sc + off_y))
                for pt in sub[1:]:
                    glyph_path.lineTo(float(pt[0] * cache_sc + off_x), float(pt[1] * cache_sc + off_y))
                glyph_path.close()

    stroke_w = formula._symbol_strokes[idx] if hasattr(formula, "_symbol_strokes") and idx < len(formula._symbol_strokes) else 0.0
    is_stroke = stroke_w > 0.0
    sw_pix = max(2.0, float(stroke_w * scale_tot * 1.6)) if is_stroke else 0.0
    style = skia.Paint.kStroke_Style if is_stroke else skia.Paint.kFill_Style
    if formula.glow and formula.glow_radius > 0:
        _draw_glow_passes(temp.canvas, glyph_path, style, g_col, sw_pix, cache_sc, formula.glow_radius, formula.glow_alpha)

    paint_glyph = skia.Paint(Color=_parse_color(sym_col, 1.0), Style=style, StrokeWidth=sw_pix, StrokeCap=skia.Paint.kRound_Cap, AntiAlias=True)
    temp.canvas.drawPath(glyph_path, paint_glyph)
    total_len = measure_path_length(glyph_path)
    return (temp, min_x, min_y, pad_val, glyph_path, is_stroke, sw_pix, sym_col, g_col, total_len)


def build_symbol_cache(formula: Any, sc: float) -> List[Optional[Tuple[Any, ...]]]:
    """Rebuilds rasterized per-symbol surfaces whenever formula parameters or scale change."""
    return [_rasterize_cached_symbol(formula, i, sym, sc) for i, sym in enumerate(formula._symbols)]


def _compute_reveal_kinematics(opacity: float, local_prog: float, anim: str, sc: float) -> Tuple[int, float, float, float]:
    """Computes ``(surf_alpha, render_sc, off_y, blur_radius)`` for revealing symbols."""
    op = max(0.0, min(255.0, float(opacity)))
    if anim == "draw":
        return int(op), 1.0, 0.0, 0.0
    if anim == "blur":
        return int(op * local_prog), 1.0 + (1.0 - local_prog) * 0.3, 0.0, 8.0 * (1.0 - local_prog) * sc
    if anim == "pop":
        t = local_prog
        elastic = (2 ** (-10 * t) * math.sin((t * 10 - 0.75) * (2 * math.pi) / 3) + 1) if t < 1 else 1.0
        return int(op * min(1.0, local_prog * 2.0)), max(0.01, elastic), 0.0, 0.0
    if anim in ("cinematic_draw", "spark_trace", "stroke", "write", "calligraphy"):
        return int(op), 1.0, 0.0, 0.0
    if anim == "cinematic":
        return int(op * local_prog), 1.0, 0.0, 0.0
    if anim == "drift":
        return int(op * local_prog), 1.0, (1.0 - local_prog) * 30.0 * sc, 0.0
    return int(op * local_prog), 1.0, 0.0, 0.0


def _draw_canvas_glyph_fade(
    canvas: skia.Canvas,
    base_surf: Any,
    screen_pos: Tuple[float, float],
    off_y: float,
    render_sc: float,
    surf_alpha: int,
    blur_radius: float,
) -> None:
    """Draws a scaled/faded/blurred bitmap glyph snapshot centered at ``screen_pos``."""
    img = base_surf.surface.makeImageSnapshot() if hasattr(base_surf, "surface") else None
    if img is None:
        return
    gw, gh = float(base_surf.get_width()), float(base_surf.get_height())
    canvas.save()
    canvas.translate(float(screen_pos[0]) + gw * 0.5, float(screen_pos[1]) + gh * 0.5 + float(off_y))
    if render_sc != 1.0:
        canvas.scale(float(render_sc), float(render_sc))
    canvas.translate(-gw * 0.5, -gh * 0.5)
    paint = skia.Paint(AntiAlias=True)
    if blur_radius > 0.15:
        paint.setImageFilter(skia.ImageFilters.Blur(float(blur_radius), float(blur_radius)))
    paint.setAlpha(surf_alpha)
    canvas.drawImage(img, 0.0, 0.0, paint=paint)
    canvas.restore()


def _draw_stroke_revealed_symbol(
    formula: Any,
    canvas: skia.Canvas,
    cache_entry: Tuple[Any, ...],
    screen_pos: Tuple[float, float],
    params: Tuple[float, int, float, float, float],
) -> None:
    """Draws a handwriting/spark-trace revealing glyph symbol onto ``canvas``."""
    base_surf, _, _, _ = cache_entry[:4]
    glyph_path = cache_entry[4] if len(cache_entry) > 4 else None
    sym_col = cache_entry[7] if len(cache_entry) > 7 else formula.color[:3]
    g_col = cache_entry[8] if len(cache_entry) > 8 else sym_col
    total_len = cache_entry[9] if len(cache_entry) > 9 else 0.0
    sc, surf_alpha, render_sc, off_y, local_prog = params
    anim = getattr(formula, "animation_style", "spark_trace")

    gw, gh = float(base_surf.get_width()), float(base_surf.get_height())
    canvas.save()
    canvas.translate(screen_pos[0] + gw * 0.5, screen_pos[1] + gh * 0.5 + float(off_y))
    if render_sc != 1.0:
        canvas.scale(float(render_sc), float(render_sc))
    canvas.translate(-gw * 0.5, -gh * 0.5)

    fill_alpha = int(surf_alpha * local_prog)
    if fill_alpha > 0 and hasattr(base_surf, "surface"):
        fill_paint = skia.Paint(AntiAlias=True)
        fill_paint.setAlpha(fill_alpha)
        canvas.drawImage(base_surf.surface.makeImageSnapshot(), 0.0, 0.0, paint=fill_paint)

    is_spark = anim in ("spark_trace", "stroke", "write", "calligraphy")
    if is_spark:
        trail_len = max(8.0 * sc, total_len * 0.25)
        target_d = (total_len + trail_len) * local_prog
        start_d = max(0.0, target_d - trail_len)
        stroke_col = (min(255, int(sym_col[0]) + 150), min(255, int(sym_col[1]) + 150), min(255, int(sym_col[2]) + 150))
        stroke_w = max(2.0, float(2.5 * sc))
        stroke_alpha = surf_alpha / 255.0
    else:
        target_d, start_d, stroke_col = total_len * local_prog, 0.0, sym_col
        stroke_alpha = (surf_alpha / 255.0) if anim == "cinematic_draw" else (formula.opacity / 255.0)
        stroke_w = max(1.5, float(1.8 * sc)) if anim == "cinematic_draw" else max(1.0, float(1.5 * sc))

    if glyph_path is not None and total_len > 0:
        draw_revealing_stroke_path(
            canvas, glyph_path, total_len, anim,
            (start_d, target_d, stroke_col, stroke_w),
            (bool(formula.glow and formula.glow_radius > 0), g_col, float(formula.glow_radius * sc * 0.75), float(formula.glow_alpha)),
            stroke_alpha,
        )
    canvas.restore()


def draw_revealing_symbol(
    formula: Any,
    surface: Surface,
    cache_entry: Tuple[Any, ...],
    cx: float,
    cy: float,
    sc: float,
    local_prog: float,
    pulse_intensity: float = 0.0,
) -> None:
    """Renders one formula symbol at reveal fraction ``local_prog`` with optional token pulse."""
    base_surf, min_x, min_y, pad = cache_entry[:4]
    screen_x = float(cx + min_x * sc - pad * sc)
    screen_y = float(cy + min_y * sc - pad * sc)
    canvas = getattr(surface, "canvas", None)

    if pulse_intensity > 0.01 and canvas is not None and len(cache_entry) > 8 and cache_entry[4] is not None:
        glyph_path = cache_entry[4]
        g_col = cache_entry[8]
        op_01 = max(0.0, min(1.0, formula.opacity / 255.0)) * min(1.0, local_prog)
        canvas.save()
        canvas.translate(screen_x, screen_y)
        draw_luminous_pulse_path(
            canvas, glyph_path, g_col, float(pulse_intensity),
            base_stroke=max(1.5, 2.0 * sc), sc=sc, alpha_01=op_01,
        )
        canvas.restore()

    if local_prog >= 1.0:
        surface.blit(base_surf, (screen_x, screen_y), alpha=max(0.0, min(1.0, formula.opacity / 255.0)))
        return

    anim = getattr(formula, "animation_style", "spark_trace")
    surf_alpha, render_sc, off_y, blur_radius = _compute_reveal_kinematics(formula.opacity, local_prog, anim, sc)
    if canvas is None:
        surface.blit(base_surf, (screen_x, float(screen_y + off_y)), alpha=surf_alpha / 255.0)
        return

    if anim not in ("draw", "cinematic_draw", "spark_trace", "stroke", "write", "calligraphy"):
        _draw_canvas_glyph_fade(canvas, base_surf, (screen_x, screen_y), off_y, render_sc, surf_alpha, blur_radius)
        return
    _draw_stroke_revealed_symbol(formula, canvas, cache_entry, (screen_x, screen_y), (sc, surf_alpha, render_sc, off_y, local_prog))
