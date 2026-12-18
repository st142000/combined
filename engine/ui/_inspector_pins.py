"""Detective board evidence yarn string, 3D pushpin, and serrated masking tape."""

import math
from typing import Tuple, Union
import skia

from engine.core.surface import _extract_rgb_float
from engine.core.rect import canvas_ui_scale
from engine.ui.cards import resolve_skia_canvas
from engine.utils.opts import resolve_named_preset
from ._inspector_palettes import PUSHPIN_PALETTES, STRING_PALETTES, TAPE_PALETTES, resolve_rgb_float


def _build_catenary_yarn_path(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    progress: float,
    eff_slack: float,
) -> skia.Path:
    """Internal helper to build catenary yarn path."""
    x1, y1, x2, y2 = float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1])
    dist = math.hypot(x2 - x1, y2 - y1)
    sag_x = (eff_slack * 0.45 * (1.0 - (abs(x2 - x1) / (0.20 * dist)))) if (abs(x2 - x1) < 0.20 * dist and abs(eff_slack) > 0.01) else 0.0
    full_path = skia.Path()
    full_path.moveTo(x1, y1)
    if abs(eff_slack) > 0.01 or abs(sag_x) > 0.01:
        full_path.cubicTo(
            x1 + (x2 - x1) / 3.0 + (4.0 / 3.0) * sag_x, y1 + (y2 - y1) / 3.0 + (4.0 / 3.0) * eff_slack,
            x1 + (x2 - x1) * (2.0 / 3.0) + (4.0 / 3.0) * sag_x, y1 + (y2 - y1) * (2.0 / 3.0) + (4.0 / 3.0) * eff_slack,
            x2, y2,
        )
    else:
        full_path.lineTo(x2, y2)

    meas = skia.PathMeasure(full_path, False)
    total_len = meas.getLength()
    if total_len <= 0.001:
        return skia.Path()
    if progress < 0.999:
        seg = skia.Path()
        meas.getSegment(0.0, total_len * progress, seg, True)
        return seg
    return full_path


def _draw_yarn_pin_knot(
    canvas: skia.Canvas,
    anchor: Tuple[float, float],
    tail_dir: float,
    knot_r: float,
    eff_width: float,
    ui_sc: float,
    rgb01: Tuple[float, float, float],
    eff_a: float,
    shadow: bool,
) -> None:
    """Internal helper to draw yarn pin knot."""
    ax, ay = anchor
    r, g, b = rgb01
    if shadow:
        canvas.drawCircle(ax + 2.0 * ui_sc, ay + 3.5 * ui_sc, knot_r, skia.Paint(
            Color4f=skia.Color4f(0.0, 0.0, 0.0, 0.22 * eff_a), AntiAlias=True,
            Style=skia.Paint.kStroke_Style, StrokeWidth=eff_width * 0.9,
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 2.0 * ui_sc),
        ))
    canvas.drawCircle(ax, ay, knot_r, skia.Paint(Color4f=skia.Color4f(r * 0.55, g * 0.55, b * 0.55, eff_a), AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=eff_width + 0.6 * ui_sc))
    p_core = skia.Paint(Color4f=skia.Color4f(r, g, b, eff_a), AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=eff_width)
    canvas.drawCircle(ax, ay, knot_r, p_core)

    tail = skia.Path()
    tail.moveTo(ax, ay + knot_r)
    tail.quadTo(ax + tail_dir * 3.0 * ui_sc, ay + knot_r + 6.0 * ui_sc, ax + tail_dir * 1.2 * ui_sc, ay + knot_r + 11.0 * ui_sc)
    canvas.drawPath(tail, p_core)


def draw_evidence_string(
    canvas: skia.Canvas,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    progress: float = 1.0,
    slack: float = 15.0,
    color: Union[str, Tuple[int, int, int]] = "red",
    width: float = 2.5,
    shadow: bool = True,
    knot: bool = True,
    alpha: float = 1.0,
) -> None:
    """Renders a detective board evidence yarn string with catenary droop and anchor knots."""
    p = max(0.0, min(1.0, float(progress)))
    eff_a = max(0.0, min(1.0, float(alpha)))
    if p <= 0.001 or eff_a <= 0.001 or math.hypot(p2[0] - p1[0], p2[1] - p1[1]) < 0.001:
        return
    canvas = resolve_skia_canvas(canvas)
    ui_sc = canvas_ui_scale(canvas)
    eff_width = float(width) * ui_sc
    draw_path = _build_catenary_yarn_path(p1, p2, p, float(slack) * ui_sc)
    if draw_path.isEmpty():
        return

    r, g, b = resolve_rgb_float(color, STRING_PALETTES, kind="evidence string color")
    if shadow:
        canvas.save()
        canvas.translate(3.0 * ui_sc, 5.0 * ui_sc)
        canvas.drawPath(draw_path, skia.Paint(
            Color4f=skia.Color4f(0.0, 0.0, 0.0, 0.24 * eff_a), AntiAlias=True,
            Style=skia.Paint.kStroke_Style, StrokeWidth=eff_width + 1.2 * ui_sc, StrokeCap=skia.Paint.kRound_Cap,
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 2.8 * ui_sc),
        ))
        canvas.restore()

    canvas.drawPath(draw_path, skia.Paint(Color4f=skia.Color4f(r * 0.55, g * 0.55, b * 0.55, eff_a), AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=eff_width + 0.8 * ui_sc, StrokeCap=skia.Paint.kRound_Cap))
    canvas.drawPath(draw_path, skia.Paint(Color4f=skia.Color4f(r, g, b, eff_a), AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=eff_width, StrokeCap=skia.Paint.kRound_Cap))
    canvas.drawPath(draw_path, skia.Paint(
        Color4f=skia.Color4f(min(1.0, r * 1.25 + 0.15), min(1.0, g * 1.25 + 0.15), min(1.0, b * 1.25 + 0.15), eff_a * 0.72),
        AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.5, eff_width * 0.38),
        StrokeCap=skia.Paint.kRound_Cap, PathEffect=skia.DashPathEffect.Make([4.0 * ui_sc, 3.5 * ui_sc], 0.0),
    ))

    if knot and eff_a > 0.05:
        knot_r = max(2.5 * ui_sc, eff_width * 1.6)
        _draw_yarn_pin_knot(canvas, (float(p1[0]), float(p1[1])), -1.0, knot_r, eff_width, ui_sc, (r, g, b), eff_a, shadow)
        if p >= 0.98:
            _draw_yarn_pin_knot(canvas, (float(p2[0]), float(p2[1])), 1.0, knot_r, eff_width, ui_sc, (r, g, b), eff_a, shadow)


def draw_pushpin(
    canvas: skia.Canvas,
    pos: Tuple[float, float],
    color: Union[str, Tuple[int, int, int]] = "ruby",
    radius: float = 7.0,
    shadow: bool = True,
    alpha: float = 1.0,
) -> None:
    """Renders a 3D archival pushpin with drop shadow, puncture mark, radial bulb, and glint."""
    eff_a = max(0.0, min(1.0, float(alpha)))
    if eff_a <= 0.001:
        return
    canvas = resolve_skia_canvas(canvas)
    cx, cy = float(pos[0]), float(pos[1])
    ui_sc = canvas_ui_scale(canvas)
    r = max(2.0 * ui_sc, float(radius) * ui_sc)

    if isinstance(color, str):
        pal = resolve_named_preset(color, PUSHPIN_PALETTES, "pushpin color")
        r_c, g_c, b_c = _extract_rgb_float(pal["core"])
        r_rim, g_rim, b_rim = _extract_rgb_float(pal["rim"])
        r_glint, g_glint, b_glint = _extract_rgb_float(pal["glint"])
    else:
        r_c, g_c, b_c = _extract_rgb_float(color)
        r_rim, g_rim, b_rim = r_c * 0.65, g_c * 0.65, b_c * 0.65
        r_glint, g_glint, b_glint = min(1.0, r_c * 1.25 + 0.25), min(1.0, g_c * 1.25 + 0.25), min(1.0, b_c * 1.25 + 0.25)

    if shadow:
        sh_dx, sh_dy, sh_w, sh_h = r * 0.45, r * 0.70, r * 1.15, r * 0.90
        canvas.drawOval(
            skia.Rect(cx - sh_w + sh_dx, cy - sh_h + sh_dy, cx + sh_w + sh_dx, cy + sh_h + sh_dy),
            skia.Paint(Color4f=skia.Color4f(0.0, 0.0, 0.0, 0.32 * eff_a), AntiAlias=True, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(1.5, r * 0.45))),
        )
    canvas.drawCircle(cx, cy, max(1.0, r * 0.22), skia.Paint(Color4f=skia.Color4f(0.06, 0.08, 0.12, 0.85 * eff_a), AntiAlias=True, Style=skia.Paint.kFill_Style))
    canvas.drawCircle(cx, cy, r * 1.18, skia.Paint(Color4f=skia.Color4f(r_rim, g_rim, b_rim, eff_a), AntiAlias=True, Style=skia.Paint.kFill_Style))

    dome_cy = cy - r * 0.12
    p_dome = skia.Paint(AntiAlias=True)
    p_dome.setShader(skia.GradientShader.MakeRadial(
        skia.Point(cx - r * 0.32, dome_cy - r * 0.36), r * 1.35,
        [skia.Color4f(r_glint, g_glint, b_glint, eff_a), skia.Color4f(r_c, g_c, b_c, eff_a), skia.Color4f(r_rim, g_rim, b_rim, eff_a)],
        [0.0, 0.50, 1.0],
    ))
    canvas.drawCircle(cx, dome_cy, r, p_dome)
    canvas.drawCircle(cx - r * 0.32, dome_cy - r * 0.36, max(0.8, r * 0.22), skia.Paint(Color4f=skia.Color4f(1.0, 1.0, 1.0, 0.90 * eff_a), AntiAlias=True, Style=skia.Paint.kFill_Style))


def _make_tape_path(w: float, h: float, torn_edges: bool = True, tooth_pitch: float = 3.5, tooth_depth: float = 2.5) -> skia.Path:
    """Internal helper to make tape path."""
    path = skia.Path()
    hw, hh = w * 0.5, h * 0.5
    if not torn_edges:
        path.addRect(skia.Rect(-hw, -hh, hw, hh))
        return path
    n_teeth = max(3, int(round(h / tooth_pitch)))
    dy = h / n_teeth
    path.moveTo(-hw, -hh)
    path.lineTo(hw, -hh)
    for i in range(n_teeth):
        dx = tooth_depth if (i % 2 == 0) else -tooth_depth * 0.6
        path.lineTo(hw + dx, -hh + (i + 0.5) * dy)
        path.lineTo(hw, -hh + (i + 1.0) * dy)
    path.lineTo(-hw, hh)
    for i in range(n_teeth):
        dx = -tooth_depth if (i % 2 == 0) else tooth_depth * 0.6
        path.lineTo(-hw + dx, hh - (i + 0.5) * dy)
        path.lineTo(-hw, hh - (i + 1.0) * dy)
    path.close()
    return path


def draw_masking_tape(
    canvas: skia.Canvas,
    rect: Tuple[float, float, float, float],
    angle_deg: float = 0.0,
    torn_edges: bool = True,
    color: Union[str, Tuple[int, int, int]] = "beige",
    alpha: float = 0.85,
    shadow: bool = True,
    creases: bool = True,
) -> None:
    """Renders drafting/masking tape with serrated ends, paper shadow, sheen, and creases."""
    rx, ry, rw, rh = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
    eff_a = max(0.0, min(1.0, float(alpha)))
    if rw <= 0.0 or rh <= 0.0 or eff_a <= 0.001:
        return

    canvas = resolve_skia_canvas(canvas)
    r, g, b = resolve_rgb_float(color, TAPE_PALETTES, kind="tape color")
    ui_sc = canvas_ui_scale(canvas)
    tape_path = _make_tape_path(rw, rh, torn_edges=torn_edges, tooth_pitch=3.5 * ui_sc, tooth_depth=2.5 * ui_sc)

    canvas.save()
    canvas.translate(rx + rw * 0.5, ry + rh * 0.5)
    if abs(angle_deg) > 0.01:
        canvas.rotate(float(angle_deg))

    if shadow:
        canvas.save()
        canvas.translate(1.5 * ui_sc, 2.5 * ui_sc)
        canvas.drawPath(tape_path, skia.Paint(Color4f=skia.Color4f(0.0, 0.0, 0.0, 0.16 * eff_a), AntiAlias=True, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 2.2 * ui_sc)))
        canvas.restore()

    canvas.drawPath(tape_path, skia.Paint(Color4f=skia.Color4f(r, g, b, eff_a), AntiAlias=True, Style=skia.Paint.kFill_Style))
    canvas.drawRect(skia.Rect(-rw * 0.44, -rh * 0.22, rw * 0.44, rh * 0.22), skia.Paint(Color4f=skia.Color4f(1.0, 1.0, 1.0, 0.12 * eff_a), AntiAlias=True, Style=skia.Paint.kFill_Style))

    if creases and rw > 20.0 * ui_sc:
        c_x1, c_x2, hh, sw, pad_c = -rw * 0.25, rw * 0.20, rh * 0.5, max(0.5, 0.8 * ui_sc), 2.0 * ui_sc
        p_dk = skia.Paint(Color4f=skia.Color4f(r * 0.85, g * 0.85, b * 0.85, 0.32 * eff_a), AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=sw)
        p_lt = skia.Paint(Color4f=skia.Color4f(1.0, 1.0, 1.0, 0.28 * eff_a), AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=sw)
        canvas.drawLine(c_x1 - 2.0 * ui_sc, -hh + pad_c, c_x1 + 3.0 * ui_sc, hh - pad_c, p_dk)
        canvas.drawLine(c_x1 - 1.2 * ui_sc, -hh + pad_c, c_x1 + 3.8 * ui_sc, hh - pad_c, p_lt)
        canvas.drawLine(c_x2 + 2.5 * ui_sc, -hh + pad_c, c_x2 - 2.5 * ui_sc, hh - pad_c, p_dk)
        canvas.drawLine(c_x2 + 3.3 * ui_sc, -hh + pad_c, c_x2 - 1.7 * ui_sc, hh - pad_c, p_lt)
    canvas.restore()


__all__ = ["draw_evidence_string", "draw_masking_tape", "draw_pushpin"]
