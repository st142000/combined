"""
engine/ui/waveform.py
Forensic Audio & Signal Waveform Visualizer.

Provides high-end broadcast visualizers for investigative journalism and documentaries:
- draw_audio_waveform: CRT oscilloscope trace, voiceprint scrubber, or analog signal
- draw_spectrum_bars: Multi-band equalizer with peak-hold decay and gradient glow
- draw_wiretap_card: Complete Vox-style declassified wiretap evidence card with live timecode
"""

import math
from typing import Tuple, Optional, Union
import skia

from engine.audio.analyzer import AudioAnalyzer
from engine.core.font import get_font
from engine.core.rect import canvas_ui_scale
from engine.ui.cards import resolve_skia_canvas
from engine.utils.opts import resolve_named_preset


_DEFAULT_ANALYZER = AudioAnalyzer()

_WAVEFORM_COLOR_MAP = {
    "cyan": (56, 189, 248),
    "green": (34, 197, 94),
    "amber": (245, 158, 11),
    "red": (239, 68, 68),
    "purple": (168, 85, 247),
    "white": (240, 245, 255),
}


def _format_timecode(seconds: float) -> str:
    """Formats seconds into MM:SS.SS timecode."""
    secs = max(0.0, float(seconds))
    mins = int(secs // 60)
    return f"{mins:02d}:{(secs - mins * 60.0):05.2f}"


def _resolve_signal_rgb_01(color: Union[str, Tuple[int, int, int]]) -> Tuple[float, float, float]:
    """Internal helper to resolve signal rgb 01."""
    if isinstance(color, str):
        r, g, b = resolve_named_preset(color, _WAVEFORM_COLOR_MAP, "waveform color")
    else:
        r, g, b = int(color[0]), int(color[1]), int(color[2])
    return r / 255.0, g / 255.0, b / 255.0


def _draw_oscilloscope_trace(
    canvas: skia.Canvas,
    rect: Tuple[float, float, float, float],
    time_sec: float,
    ui_sc: float,
    az: AudioAnalyzer,
    rgb01: Tuple[float, float, float],
    eff_a: float,
    glow: bool,
    idle_floor: float = 0.05,
) -> None:
    """Internal helper to draw oscilloscope trace."""
    rx, ry, rw, rh = rect
    cy = ry + rh * 0.5
    rf, gf, bf = rgb01
    canvas.drawLine(rx, cy, rx + rw, cy, skia.Paint(
        Color4f=skia.Color4f(0.25, 0.35, 0.45, 0.35 * eff_a), Style=skia.Paint.kStroke_Style,
        StrokeWidth=max(0.8, 1.0 * ui_sc), AntiAlias=True,
    ))
    n_pts = 96
    samples = az.get_waveform_slice(time_sec, num_samples=n_pts, window_sec=0.045, idle_floor=idle_floor)
    step_x = rw / float(max(1, n_pts - 1))
    path = skia.Path()
    path.moveTo(rx, cy + float(samples[0]) * (rh * 0.42))
    for i in range(1, n_pts):
        path.lineTo(rx + i * step_x, cy + float(samples[i]) * (rh * 0.42))

    if glow:
        canvas.drawPath(path, skia.Paint(
            Color4f=skia.Color4f(rf, gf, bf, 0.20 * eff_a), Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(3.0, 7.0 * ui_sc), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 6.0 * ui_sc), AntiAlias=True,
        ))
        canvas.drawPath(path, skia.Paint(
            Color4f=skia.Color4f(rf, gf, bf, 0.45 * eff_a), Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(1.5, 3.0 * ui_sc), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 2.0 * ui_sc), AntiAlias=True,
        ))
    canvas.drawPath(path, skia.Paint(Color4f=skia.Color4f(rf, gf, bf, 0.95 * eff_a), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, 1.6 * ui_sc), AntiAlias=True))
    canvas.drawPath(path, skia.Paint(Color4f=skia.Color4f(1.0, 1.0, 1.0, 0.70 * eff_a), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.6, 0.8 * ui_sc), AntiAlias=True))


def _draw_voiceprint_bars(
    canvas: skia.Canvas,
    rect: Tuple[float, float, float, float],
    time_sec: float,
    ui_sc: float,
    az: AudioAnalyzer,
    rgb01: Tuple[float, float, float],
    playhead_p: Optional[float],
    eff_a: float,
    idle_floor: float = 0.05,
) -> None:
    """Internal helper to draw voiceprint bars."""
    rx, ry, rw, rh = rect
    cy = ry + rh * 0.5
    rf, gf, bf = rgb01
    num_bars = 48
    bar_gap = 3.0 * ui_sc
    bar_w = max(2.0 * ui_sc, (rw - (num_bars - 1) * bar_gap) / float(num_bars))
    curr_p = playhead_p if playhead_p is not None else ((time_sec * 0.15) % 1.0)
    curr_bar_idx = int(curr_p * num_bars)
    bar_rad = 2.0 * ui_sc

    for i in range(num_bars):
        bx = rx + i * (bar_w + bar_gap)
        bh = max(4.0 * ui_sc, az.get_rms(time_sec - (num_bars - i) * 0.04, idle_floor=idle_floor) * (rh * 0.90))
        bar_col = skia.Color4f(rf, gf, bf, 0.90 * eff_a) if i <= curr_bar_idx else skia.Color4f(0.28, 0.35, 0.45, 0.40 * eff_a)
        canvas.drawRoundRect(skia.Rect.MakeXYWH(bx, cy - bh * 0.5, bar_w, bh), bar_rad, bar_rad, skia.Paint(Color4f=bar_col, AntiAlias=True))

    playhead_x = rx + curr_p * rw
    canvas.drawLine(playhead_x, ry, playhead_x, ry + rh, skia.Paint(
        Color4f=skia.Color4f(1.0, 1.0, 1.0, 0.95 * eff_a), Style=skia.Paint.kStroke_Style,
        StrokeWidth=max(1.0, 1.5 * ui_sc), AntiAlias=True,
    ))


def draw_audio_waveform(
    canvas: skia.Canvas,
    rect: Tuple[float, float, float, float],
    time_sec: float,
    style: str = "oscilloscope",
    color: Union[str, Tuple[int, int, int]] = (56, 189, 248),
    glow: bool = True,
    analyzer: Optional[AudioAnalyzer] = None,
    playhead_p: Optional[float] = None,
    alpha: float = 1.0,
    idle_floor: float = 0.05,
) -> None:
    """Renders an oscilloscope trace, voiceprint bars, or scrubber waveform onto `canvas`."""
    eff_a = max(0.0, min(1.0, float(alpha)))
    if eff_a < 0.005:
        return
    canvas = resolve_skia_canvas(canvas)
    f_rect = (float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3]))
    ui_sc, az, rgb01 = canvas_ui_scale(canvas), analyzer or _DEFAULT_ANALYZER, _resolve_signal_rgb_01(color)
    if style == "oscilloscope":
        _draw_oscilloscope_trace(canvas, f_rect, time_sec, ui_sc, az, rgb01, eff_a, glow, idle_floor=idle_floor)
    else:
        _draw_voiceprint_bars(canvas, f_rect, time_sec, ui_sc, az, rgb01, playhead_p, eff_a, idle_floor=idle_floor)


def draw_spectrum_bars(
    canvas: skia.Canvas,
    rect: Tuple[float, float, float, float],
    time_sec: float,
    num_bars: int = 32,
    color: Union[str, Tuple[int, int, int]] = (56, 189, 248),
    peak_hold: bool = True,
    analyzer: Optional[AudioAnalyzer] = None,
    alpha: float = 1.0,
    idle_floor: float = 0.05,
) -> None:
    """Renders multi-band frequency equalizer bars with optional peak-hold caps."""
    eff_a = max(0.0, min(1.0, float(alpha)))
    if eff_a < 0.005:
        return
    canvas = resolve_skia_canvas(canvas)
    rx, ry, rw, rh = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
    num_bars = max(1, int(num_bars))
    ui_sc, az = canvas_ui_scale(canvas), analyzer or _DEFAULT_ANALYZER
    rf, gf, bf = _resolve_signal_rgb_01(color)
    bands = az.get_spectrum(time_sec, num_bands=num_bars, idle_floor=idle_floor)
    bar_gap = 3.0 * ui_sc
    bar_w = max(2.0 * ui_sc, (rw - (num_bars - 1) * bar_gap) / float(num_bars))
    bar_rad = 2.0 * ui_sc

    for i in range(num_bars):
        bx = rx + i * (bar_w + bar_gap)
        bh = max(3.0 * ui_sc, float(bands[i]) * rh)
        by = ry + rh - bh
        shader = skia.GradientShader.MakeLinear(
            points=[(bx, by), (bx, ry + rh)],
            colors=[skia.Color4f(rf, gf, bf, 0.95 * eff_a), skia.Color4f(rf * 0.4, gf * 0.4, bf * 0.4, 0.60 * eff_a)],
        )
        canvas.drawRoundRect(skia.Rect.MakeXYWH(bx, by, bar_w, bh), bar_rad, bar_rad, skia.Paint(Shader=shader, AntiAlias=True))
        if peak_hold:
            canvas.drawRect(
                skia.Rect.MakeXYWH(bx, max(ry, by - 4.0 * ui_sc), bar_w, max(1.0, 2.0 * ui_sc)),
                skia.Paint(Color4f=skia.Color4f(1.0, 1.0, 1.0, 0.85 * eff_a), AntiAlias=True),
            )


def _draw_truncated_clipped_text(
    canvas: skia.Canvas,
    font,
    text: str,
    x: float,
    y: float,
    clip_rect: skia.Rect,
    max_w: float,
    paint: skia.Paint,
) -> None:
    """Internal helper to draw truncated clipped text."""
    if not text or max_w <= 0.0:
        return
    eff_text = text
    if float(font.measureText(eff_text)) > max_w:
        while len(eff_text) > 1 and float(font.measureText(eff_text + "...")) > max_w:
            eff_text = eff_text[:-1]
        eff_text = (eff_text.rstrip() + "...") if eff_text else ""
    if eff_text:
        canvas.save()
        canvas.clipRect(clip_rect, doAntiAlias=True)
        canvas.drawString(eff_text, x, y, font, paint)
        canvas.restore()


def _draw_wiretap_header(
    canvas: skia.Canvas,
    rect: Tuple[float, float, float, float],
    time_sec: float,
    total_time_sec: float,
    title: str,
    status: str,
    ui_sc: float,
    eff_a: float,
) -> float:
    """Internal helper to draw wiretap header."""
    rx, ry, rw, _ = rect
    pad_x, header_y = 24.0 * ui_sc, ry + 28.0 * ui_sc
    pulse = 0.65 + 0.35 * math.sin(time_sec * 6.0)
    led_col = skia.Color4f(0.94, 0.27, 0.27, pulse * eff_a) if status.upper() == "RECORDING" else skia.Color4f(0.22, 0.77, 0.37, pulse * eff_a)
    canvas.drawCircle(rx + pad_x + 6.0 * ui_sc, header_y, 4.5 * ui_sc, skia.Paint(Color4f=led_col, AntiAlias=True))

    font_bold = get_font("Inter", max(7, int(round(12.0 * ui_sc))), bold=True).skia_font
    font_title = get_font("Inter", max(7, int(round(13.0 * ui_sc))), bold=True).skia_font
    font_mono = get_font("FiraCode-Medium.ttf", max(7, int(round(12.0 * ui_sc)))).skia_font

    status_str = status.upper()
    status_x = rx + pad_x + 18.0 * ui_sc
    canvas.drawString(status_str, status_x, header_y + 4.0 * ui_sc, font_bold, skia.Paint(Color4f=led_col, AntiAlias=True))
    time_str = f"{_format_timecode(time_sec)} / {_format_timecode(total_time_sec)}"
    mono_x = rx + rw - pad_x - float(font_mono.measureText(time_str))
    canvas.drawString(time_str, mono_x, header_y + 4.0 * ui_sc, font_mono, skia.Paint(Color4f=skia.Color4f(0.56, 0.70, 0.88, 0.85 * eff_a), AntiAlias=True))

    title_x = status_x + float(font_bold.measureText(status_str)) + 14.0 * ui_sc
    max_title_w = max(0.0, (mono_x - 12.0 * ui_sc) - title_x)
    if max_title_w > 12.0 * ui_sc:
        _draw_truncated_clipped_text(
            canvas, font_title, title, title_x, header_y + 4.0 * ui_sc,
            skia.Rect.MakeXYWH(title_x, ry, max_title_w, 46.0 * ui_sc), max_title_w,
            skia.Paint(Color4f=skia.Color4f(0.92, 0.95, 1.0, 0.92 * eff_a), AntiAlias=True),
        )
    div_y = ry + 46.0 * ui_sc
    canvas.drawLine(rx + pad_x, div_y, rx + rw - pad_x, div_y, skia.Paint(
        Color4f=skia.Color4f(0.18, 0.24, 0.34, 0.60 * eff_a), Style=skia.Paint.kStroke_Style,
        StrokeWidth=max(0.8, 1.0 * ui_sc), AntiAlias=True,
    ))
    return div_y


def draw_wiretap_card(
    canvas: skia.Canvas,
    rect: Tuple[float, float, float, float],
    time_sec: float,
    total_time_sec: float = 60.0,
    title: str = "AUDIO INTERCEPT // FREQ 142.85 MHz",
    subtitle: str = "SOURCE: STRATEGIC MARITIME RECONNAISSANCE RELAY",
    status: str = "RECORDING",
    style: str = "oscilloscope",
    color: Union[str, Tuple[int, int, int]] = (56, 189, 248),
    analyzer: Optional[AudioAnalyzer] = None,
    alpha: float = 1.0,
) -> None:
    """Renders an archival forensic wiretap card with live timecode and embedded waveform."""
    eff_a = max(0.0, min(1.0, float(alpha)))
    if eff_a < 0.005:
        return
    canvas = resolve_skia_canvas(canvas)
    rx, ry, rw, rh = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
    ui_sc, az = canvas_ui_scale(canvas), analyzer or _DEFAULT_ANALYZER

    canvas.drawRoundRect(
        skia.Rect.MakeXYWH(rx, ry + 6.0 * ui_sc, rw, rh), 14.0 * ui_sc, 14.0 * ui_sc,
        skia.Paint(Color4f=skia.Color4f(0.0, 0.0, 0.0, 0.45 * eff_a), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 16.0 * ui_sc), AntiAlias=True),
    )
    card_rad, bw = 12.0 * ui_sc, max(1.0, 1.8 * ui_sc)
    canvas.drawRoundRect(skia.Rect.MakeXYWH(rx, ry, rw, rh), card_rad, card_rad, skia.Paint(Color4f=skia.Color4f(0.06, 0.08, 0.12, 0.94 * eff_a), AntiAlias=True))
    canvas.drawRoundRect(
        skia.Rect.MakeXYWH(rx, ry, rw, rh).makeInset(bw * 0.5, bw * 0.5), max(0.0, card_rad - bw * 0.5), max(0.0, card_rad - bw * 0.5),
        skia.Paint(Color4f=skia.Color4f(0.20, 0.28, 0.40, 0.70 * eff_a), Style=skia.Paint.kStroke_Style, StrokeWidth=bw, AntiAlias=True),
    )

    div_y = _draw_wiretap_header(canvas, (rx, ry, rw, rh), time_sec, total_time_sec, title, status, ui_sc, eff_a)
    pad_x = 24.0 * ui_sc
    wf_rect = (rx + pad_x, div_y + 12.0 * ui_sc, max(10.0, rw - pad_x * 2.0), max(10.0, rh - 85.0 * ui_sc))
    if style == "spectrum":
        draw_spectrum_bars(canvas, wf_rect, time_sec=time_sec, color=color, analyzer=az, alpha=eff_a)
    else:
        draw_audio_waveform(canvas, wf_rect, time_sec=time_sec, style=style, color=color, analyzer=az, playhead_p=max(0.0, min(1.0, time_sec / max(0.1, total_time_sec))), alpha=eff_a)

    max_sub_w = max(0.0, rw - pad_x * 2.0)
    if subtitle and max_sub_w > 10.0 * ui_sc:
        _draw_truncated_clipped_text(
            canvas, get_font("Inter", max(6, int(round(11.0 * ui_sc)))).skia_font, subtitle,
            rx + pad_x, ry + rh - 16.0 * ui_sc, skia.Rect.MakeXYWH(rx + pad_x, ry + rh - 32.0 * ui_sc, max_sub_w, 32.0 * ui_sc),
            max_sub_w, skia.Paint(Color4f=skia.Color4f(0.48, 0.58, 0.72, 0.75 * eff_a), AntiAlias=True),
        )


def draw_activity_indicator(
    canvas: skia.Canvas,
    center: Tuple[float, float],
    time_sec: float,
    radius: float = 8.0,
    color: Union[str, Tuple[int, int, int]] = (56, 189, 248),
    label: Optional[str] = None,
    analyzer: Optional[AudioAnalyzer] = None,
    pause_envelope: float = 0.0,
    alpha: float = 1.0,
) -> None:
    """Draws a subtle breathing radar/status pulse so UI indicators stay alive during pauses."""
    eff_a = max(0.0, min(1.0, float(alpha)))
    if eff_a < 0.005:
        return
    canvas = resolve_skia_canvas(canvas)
    ui_sc, az = canvas_ui_scale(canvas), analyzer or _DEFAULT_ANALYZER
    rf, gf, bf = _resolve_signal_rgb_01(color)
    cx, cy = float(center[0]), float(center[1])
    rad = max(2.0, float(radius) * ui_sc)
    rms = az.get_rms(time_sec)
    pause_w = max(0.0, min(1.0, float(pause_envelope)))
    pulse = 0.5 + 0.5 * math.sin(float(time_sec) * (2.6 + 1.4 * pause_w))
    ring_scale = 1.15 + 0.85 * max(rms, 0.35 + 0.45 * pause_w) * pulse

    canvas.drawCircle(
        cx, cy, rad * ring_scale,
        skia.Paint(
            Color4f=skia.Color4f(rf, gf, bf, (0.28 + 0.25 * pulse) * eff_a),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(1.0, 1.6 * ui_sc),
            AntiAlias=True,
        ),
    )
    canvas.drawCircle(
        cx, cy, rad * (0.48 + 0.16 * max(rms, pulse * 0.5)),
        skia.Paint(Color4f=skia.Color4f(rf, gf, bf, (0.70 + 0.25 * pulse) * eff_a), AntiAlias=True),
    )
    if label:
        font = get_font("Inter", max(7, int(round(11.0 * ui_sc))), bold=True).skia_font
        canvas.drawString(
            str(label), cx + rad * 1.6, cy + 4.0 * ui_sc, font,
            skia.Paint(Color4f=skia.Color4f(rf, gf, bf, 0.85 * eff_a), AntiAlias=True),
        )


__all__ = ["draw_activity_indicator", "draw_audio_waveform", "draw_spectrum_bars", "draw_wiretap_card"]
