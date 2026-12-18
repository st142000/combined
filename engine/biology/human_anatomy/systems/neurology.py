"""
Neurological Electrophysiology Subsystem.
Canonical location: engine.biology.human_anatomy.systems.neurology

Provides action potential and neurophysiological simulation:
  - draw_action_potential_curve: Hodgkin-Huxley membrane action potential graph
"""

from typing import Tuple
import skia

from engine.core.font import get_font
from engine.core.rect import canvas_ui_scale
from engine.core.surface import _extract_rgb_float

__all__ = ["draw_action_potential_curve"]

_CURVE_PTS = (
    (0.0, -70.0), (0.6, -70.0), (0.8, -55.0), (1.2, 40.0),
    (1.6, -20.0), (2.0, -80.0), (2.8, -75.0), (3.5, -70.0), (4.0, -70.0),
)


def _mv_to_y(mv: float, ry: float, rh: float, ui_sc: float) -> float:
    """Maps membrane voltage (-90..+50 mV) to vertical pixel coordinate."""
    norm = (mv + 90.0) / 140.0
    return (ry + rh - 30.0 * ui_sc) - norm * max(10.0, rh - 60.0 * ui_sc)


def _draw_ap_frame_and_grid(canvas: skia.Canvas, rx: float, ry: float, rw: float, rh: float, ui_sc: float, eff_a: float) -> None:
    """Renders monitor card frame, voltage reference grid, and -55mV threshold line."""
    box_rect, box_rad = skia.Rect.MakeXYWH(rx, ry, rw, rh), 6.0 * ui_sc
    canvas.drawRoundRect(box_rect, box_rad, box_rad, skia.Paint(Color=skia.ColorSetARGB(int(225 * eff_a), 10, 16, 26), AntiAlias=True))
    b_bw = max(1.0, 1.8 * ui_sc)
    canvas.drawRoundRect(
        box_rect.makeInset(b_bw * 0.5, b_bw * 0.5),
        max(0.0, box_rad - b_bw * 0.5),
        max(0.0, box_rad - b_bw * 0.5),
        skia.Paint(Color=skia.ColorSetARGB(int(200 * eff_a), 35, 55, 80), Style=skia.Paint.kStroke_Style, StrokeWidth=b_bw, AntiAlias=True),
    )
    grid_p = skia.Paint(Color=skia.ColorSetARGB(int(150 * eff_a), 25, 45, 65), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.8, 1.0 * ui_sc), AntiAlias=True)
    dash_p = skia.Paint(
        Color=skia.ColorSetARGB(int(180 * eff_a), 220, 50, 60),
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=max(1.0, 1.2 * ui_sc),
        PathEffect=skia.DashPathEffect.Make([4.0 * ui_sc, 4.0 * ui_sc], 0.0),
        AntiAlias=True,
    )
    f_sm = getattr(get_font("Inter", max(6, int(round(10 * ui_sc))), bold=False), "skia_font", None) or get_font("Inter", max(6, int(round(10 * ui_sc))), bold=False)
    p_axis = skia.Paint(Color4f=skia.Color4f(0.5, 0.65, 0.8, eff_a), AntiAlias=True)
    for mv in (40.0, 0.0, -55.0, -70.0):
        y_lvl = _mv_to_y(mv, ry, rh, ui_sc)
        canvas.drawLine(rx + 45.0 * ui_sc, y_lvl, rx + rw - 15.0 * ui_sc, y_lvl, dash_p if mv == -55.0 else grid_p)
        canvas.drawString(f"{int(mv)}", rx + 10.0 * ui_sc, y_lvl + 4.0 * ui_sc, f_sm, p_axis)


def _build_ap_wave_path(rx: float, ry: float, rw: float, rh: float, ui_sc: float) -> skia.Path:
    """Constructs the smooth cubic-Bézier Hodgkin-Huxley action potential Skia path."""
    pad_l, span_w = 55.0 * ui_sc, max(10.0, rw - 85.0 * ui_sc)
    wave_path = skia.Path()
    for i, (t_ms, mv) in enumerate(_CURVE_PTS):
        xp, yp = rx + pad_l + (t_ms / 4.0) * span_w, _mv_to_y(mv, ry, rh, ui_sc)
        if i == 0:
            wave_path.moveTo(xp, yp)
        else:
            prev_t, prev_mv = _CURVE_PTS[i - 1]
            prev_x, prev_y = rx + pad_l + (prev_t / 4.0) * span_w, _mv_to_y(prev_mv, ry, rh, ui_sc)
            mid_x = prev_x + (xp - prev_x) * 0.5
            wave_path.cubicTo(mid_x, prev_y, mid_x, yp, xp, yp)
    return wave_path


def _eval_ap_bezier_mv(trace_t: float) -> float:
    """Evaluates membrane voltage (mV) along the exact cubic-Bézier spline drawn by ``_build_ap_wave_path``."""
    for i in range(len(_CURVE_PTS) - 1):
        t0, v0 = _CURVE_PTS[i]
        t1, v1 = _CURVE_PTS[i + 1]
        if t0 <= trace_t <= t1:
            if t1 <= t0:
                return v0
            # Cubic Hermite/Bézier with horizontal tangents at endpoints: x(u) = t0 + (t1-t0)*(1.5u - 1.5u^2 + u^3)
            target = (trace_t - t0) / (t1 - t0)
            lo, hi = 0.0, 1.0
            for _ in range(20):
                u = 0.5 * (lo + hi)
                xu = 1.5 * u - 1.5 * u * u + u * u * u
                if xu < target:
                    lo = u
                else:
                    hi = u
            u = 0.5 * (lo + hi)
            yu = (3.0 * u * u - 2.0 * u * u * u)
            return v0 + yu * (v1 - v0)
    return _CURVE_PTS[-1][1]


def draw_action_potential_curve(
    canvas: skia.Canvas,
    rect: Tuple[float, float, float, float] = (1200.0, 700.0, 550.0, 240.0),
    time_sec: float = 0.0,
    color: Tuple[int, int, int] = (250, 204, 21),
    alpha: float = 1.0,
) -> None:
    """Renders Hodgkin-Huxley action potential voltage curve with ionic phase labels."""
    eff_a = max(0.0, min(1.0, float(alpha)))
    if eff_a < 0.01:
        return
    rx, ry, rw, rh = rect
    ui_sc = canvas_ui_scale(canvas)
    r_c, g_c, b_c = _extract_rgb_float(color)

    _draw_ap_frame_and_grid(canvas, rx, ry, rw, rh, ui_sc, eff_a)
    wave_path = _build_ap_wave_path(rx, ry, rw, rh, ui_sc)
    canvas.drawPath(
        wave_path,
        skia.Paint(
            Color4f=skia.Color4f(r_c, g_c, b_c, 0.40 * eff_a),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(2.0, 4.5 * ui_sc),
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 4.0 * ui_sc),
            AntiAlias=True,
        ),
    )
    canvas.drawPath(wave_path, skia.Paint(Color4f=skia.Color4f(r_c, g_c, b_c, eff_a), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.2, 2.2 * ui_sc), AntiAlias=True))

    trace_t = (time_sec * 0.8) % 4.0
    tr_y = _eval_ap_bezier_mv(trace_t)
    tr_x = rx + 55.0 * ui_sc + (trace_t / 4.0) * max(10.0, rw - 85.0 * ui_sc)
    canvas.drawCircle(tr_x, _mv_to_y(tr_y, ry, rh, ui_sc), 4.5 * ui_sc, skia.Paint(Color4f=skia.Color4f(1.0, 1.0, 1.0, eff_a), AntiAlias=True))

    f_tit = getattr(get_font("Inter", max(7, int(round(12 * ui_sc))), bold=True), "skia_font", None) or get_font("Inter", max(7, int(round(12 * ui_sc))), bold=True)
    canvas.drawString("NEURON ACTION POTENTIAL // ELECTROPHYSIOLOGY", rx + 14.0 * ui_sc, ry + 22.0 * ui_sc, f_tit, skia.Paint(Color4f=skia.Color4f(0.9, 0.95, 1.0, eff_a), AntiAlias=True))
