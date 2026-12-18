"""Shared Skia vector path trimming and luminous stroke reveal helpers for typesetting."""

import math
from typing import Any, Optional, Tuple
import skia

__all__ = [
    "_trim_skia_path",
    "compute_pulse_envelope",
    "draw_luminous_pulse_path",
    "draw_revealing_stroke_path",
    "emit_spark_cue",
    "measure_path_length",
    "parse_hex_rgb",
]


def measure_path_length(sk_path: Optional[skia.Path]) -> float:
    """Computes total arc length across all contours of ``sk_path``."""
    if sk_path is None or sk_path.isEmpty():
        return 0.0
    pm = skia.PathMeasure(sk_path, False)
    total = 0.0
    while True:
        total += float(pm.getLength())
        if not pm.nextContour():
            break
    return total


def _trim_skia_path(
    path: Optional[skia.Path],
    total_len: float,
    start_or_prog: float,
    target_d: Optional[float] = None,
) -> Tuple[skia.Path, Optional[skia.Point]]:
    """
    Analytic arc-length path contour trimming with subpixel precision via ``skia.PathMeasure``.
    Extracts the sub-path segment between ``start_d`` and ``target_d`` across all contours.
    """
    if total_len <= 0.0 or path is None or path.isEmpty():
        return skia.Path(), None

    if target_d is None:
        start_d = 0.0
        target_d = total_len * max(0.0, min(1.0, float(start_or_prog)))
    else:
        start_d = max(0.0, float(start_or_prog))
        target_d = max(0.0, float(target_d))

    clamped_target = min(total_len, target_d)
    if clamped_target <= start_d:
        return skia.Path(), None

    res = skia.Path()
    tip_pt = None
    pm = skia.PathMeasure(path, False)
    accum = 0.0
    while True:
        c_len = pm.getLength()
        if c_len > 0:
            o_start, o_end = max(accum, start_d), min(accum + c_len, clamped_target)
            if o_start < o_end:
                seg = skia.Path()
                pm.getSegment(o_start - accum, o_end - accum, seg, True)
                res.addPath(seg)
            if accum <= clamped_target <= accum + c_len:
                pos_tan = pm.getPosTan(clamped_target - accum)
                if pos_tan:
                    tip_pt = pos_tan[0]
        accum += c_len
        if not pm.nextContour():
            break
    return res, tip_pt


def parse_hex_rgb(val: Any) -> Optional[Tuple[int, int, int]]:
    """Converts an SVG non-black hex color string into an ``(r, g, b)`` tuple."""
    if not val:
        return None
    hex_str = str(val).lstrip("#").strip()
    if len(hex_str) == 3:
        hex_str = "".join(ch * 2 for ch in hex_str)
    if len(hex_str) != 6 or hex_str.lower() == "000000":
        return None
    try:
        return (int(hex_str[0:2], 16), int(hex_str[2:4], 16), int(hex_str[4:6], 16))
    except ValueError:
        return None


def _draw_spark_head(
    canvas: skia.Canvas,
    tip_pt: Optional[skia.Point],
    stroke_w: float,
    spark_col: Tuple[int, int, int],
    stroke_alpha: float,
) -> None:
    """Draws luminous stylus spark head and corona glow at ``tip_pt``."""
    alpha_c = max(0.0, min(1.0, float(stroke_alpha)))
    if tip_pt is None or alpha_c <= 0.01:
        return
    tip_x, tip_y = float(tip_pt.x()), float(tip_pt.y())
    spark_r = float(max(2.0, stroke_w * 1.25))
    corona = skia.Paint(
        Color=skia.ColorSetARGB(max(0, min(255, int(alpha_c * 0.80 * 255))), int(spark_col[0]), int(spark_col[1]), int(spark_col[2])),
        Style=skia.Paint.kFill_Style,
        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(spark_r * 1.5)),
        AntiAlias=True,
    )
    canvas.drawCircle(tip_x, tip_y, spark_r * 2.0, corona)
    core = skia.Paint(
        Color=skia.ColorSetARGB(max(0, min(255, int(alpha_c * 255))), 255, 255, 255),
        Style=skia.Paint.kFill_Style,
        AntiAlias=True,
    )
    canvas.drawCircle(tip_x, tip_y, max(1.0, spark_r * 0.5), core)


def draw_revealing_stroke_path(
    canvas: skia.Canvas,
    sk_path: skia.Path,
    total_len: float,
    anim_style: str,
    stroke_spec: Tuple[float, float, Tuple[int, int, int], float],
    glow_spec: Tuple[bool, Optional[Tuple[int, int, int]], float, float],
    local_prog: float,
) -> None:
    """Draws an animated traveling handwriting stroke and spark head along ``sk_path``."""
    start_d, target_d, spark_col, sw = stroke_spec
    glow_on, glow_color, glow_sigma, glow_alpha = glow_spec
    is_spark = anim_style in ("spark_trace", "stroke", "write", "calligraphy")
    stroke_alpha = max(0.0, min(1.0, float(local_prog)))
    if total_len <= 0 or stroke_alpha <= 0.005:
        return

    trimmed_path, tip_pt = _trim_skia_path(sk_path, total_len, start_d, target_d)
    if not trimmed_path.isEmpty():
        if glow_on and glow_sigma > 0 and glow_alpha > 0:
            g_col = glow_color if glow_color is not None else spark_col
            g_a = max(0, min(255, int(glow_alpha * stroke_alpha * 255)))
            glow_paint = skia.Paint(
                Color=skia.ColorSetARGB(g_a, int(g_col[0]), int(g_col[1]), int(g_col[2])),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=float(sw + glow_sigma * 0.6),
                StrokeCap=skia.Paint.kRound_Cap,
                StrokeJoin=skia.Paint.kRound_Join,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(glow_sigma)),
                AntiAlias=True,
            )
            canvas.drawPath(trimmed_path, glow_paint)
        spaint = skia.Paint(
            Color=skia.ColorSetARGB(max(0, min(255, int(stroke_alpha * 255))), int(spark_col[0]), int(spark_col[1]), int(spark_col[2])),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=float(sw),
            StrokeCap=skia.Paint.kRound_Cap,
            StrokeJoin=skia.Paint.kRound_Join,
            AntiAlias=True,
        )
        canvas.drawPath(trimmed_path, spaint)
        if is_spark:
            paint_center = skia.Paint(
                Color=skia.ColorSetARGB(max(0, min(255, int(stroke_alpha * 0.85 * 255))), 255, 255, 255),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=float(max(1.0, sw * 0.4)),
                StrokeCap=skia.Paint.kRound_Cap,
                StrokeJoin=skia.Paint.kRound_Join,
                AntiAlias=True,
            )
            canvas.drawPath(trimmed_path, paint_center)

    if is_spark:
        _draw_spark_head(canvas, tip_pt, sw, spark_col, stroke_alpha)


def compute_pulse_envelope(t: float, period: float = 1.2, peak: float = 1.0) -> float:
    """Computes a smooth raised-cosine pulse envelope in ``[0.0, peak]`` over ``period``."""
    p = max(1e-4, float(period))
    phase = (float(t) / p) * (2.0 * math.pi)
    return max(0.0, 0.5 * (1.0 - math.cos(phase))) * max(0.0, float(peak))


def draw_luminous_pulse_path(
    canvas: Optional[skia.Canvas],
    sk_path: Optional[skia.Path],
    color: Tuple[int, ...],
    intensity: float,
    base_stroke: float = 2.0,
    sc: float = 1.0,
    alpha_01: float = 1.0,
) -> None:
    """Renders 4-tier luminous highlight (Bloom -> Aura -> Core -> Centerline) along ``sk_path``."""
    val = max(0.0, float(intensity))
    eff_a = max(0.0, min(1.0, float(alpha_01)))
    if canvas is None or sk_path is None or sk_path.isEmpty() or val <= 0.01 or eff_a <= 0.005:
        return
    strength = min(1.5, val)
    r, g, b = int(color[0]), int(color[1]), int(color[2])
    sw = max(1.0, float(base_stroke))
    sc_v = max(0.25, float(sc))

    tiers = (
        (sw + 10.0 * sc_v * strength, 6.0 * sc_v * strength, min(1.0, 0.28 * strength) * eff_a, (r, g, b)),
        (sw + 4.5 * sc_v * strength, 2.2 * sc_v * strength, min(1.0, 0.52 * strength) * eff_a, (r, g, b)),
        (sw * (1.0 + 0.35 * strength), 0.0, min(1.0, 0.92 * strength) * eff_a, (
            min(255, int(r + (255 - r) * 0.25 * min(1.0, strength))),
            min(255, int(g + (255 - g) * 0.25 * min(1.0, strength))),
            min(255, int(b + (255 - b) * 0.25 * min(1.0, strength))),
        )),
    )
    for stroke_w, sigma, t_alpha, col in tiers:
        if t_alpha <= 0.005:
            continue
        paint = skia.Paint(
            Color=skia.ColorSetARGB(int(round(t_alpha * 255)), col[0], col[1], col[2]),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=float(stroke_w),
            StrokeCap=skia.Paint.kRound_Cap,
            StrokeJoin=skia.Paint.kRound_Join,
            AntiAlias=True,
        )
        if sigma > 0.2:
            paint.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(sigma)))
        canvas.drawPath(sk_path, paint)

    if strength > 0.35:
        center_a = min(1.0, (strength - 0.35) * 0.85) * eff_a
        center_paint = skia.Paint(
            Color=skia.ColorSetARGB(int(round(center_a * 255)), 255, 255, 255),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=float(max(0.8, sw * 0.38)),
            StrokeCap=skia.Paint.kRound_Cap,
            StrokeJoin=skia.Paint.kRound_Join,
            AntiAlias=True,
        )
        canvas.drawPath(sk_path, center_paint)


def emit_spark_cue(
    cue_target: Any,
    start_frame: int,
    duration_frames: int,
    name: str = "formula",
    token_colors: Optional[Any] = None,
    total_symbols: int = 0,
    animation_speed: float = 1.0,
) -> None:
    """Deterministically logs a ``spark_reveal`` (and optional per-token) cue into a CueSheet."""
    if cue_target is None:
        return
    from engine.scene.cue_sheet import emit_runtime_cue

    emit_runtime_cue(
        cue_target,
        int(start_frame),
        "spark_reveal",
        source="Formula",
        label=str(name),
        duration_frames=max(1, int(duration_frames)),
    )
    if token_colors and total_symbols > 0:
        overlap = max(0.1, 15.0 / max(0.01, float(animation_speed)))
        seen_idx: dict = {}
        for idx, col in enumerate(token_colors):
            if col:
                key = str(col).strip().upper()
                if key not in seen_idx:
                    seen_idx[key] = idx
        for hex_col, sym_idx in seen_idx.items():
            frac = sym_idx / float(total_symbols + overlap)
            tok_frame = int(start_frame) + int(round(frac * max(1, int(duration_frames))))
            emit_runtime_cue(
                cue_target,
                tok_frame,
                "token_reveal",
                source=f"Formula:{hex_col}",
                label=f"{name}_{hex_col}",
            )
