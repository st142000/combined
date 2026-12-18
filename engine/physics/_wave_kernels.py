"""Numba wave sampling kernels and shared Skia curve-drawing primitives."""

import math
from typing import Any, List, Optional, Sequence, Tuple
import numpy as np
import skia

from engine.core.surface import Surface
from engine.utils.jit import jit_fast

__all__ = [
    "_clamp",
    "_draw_area_fill",
    "_draw_marker_dots",
    "_draw_polyline_stroke",
    "_sample_sine_wave_kernel",
    "_sample_standing_wave_kernel",
    "_sample_superposition_kernel",
    "_sample_wave_packet_kernel",
]


def _clamp(v: float, lo: float, hi: float) -> float:
    """Clamps ``v`` to inclusive bounds ``[lo, hi]``."""
    return max(lo, min(hi, v))


@jit_fast
def _sample_sine_wave_kernel(x_start, width, resolution, t, amplitude, wavelength, speed, phase, y_base):
    """Samples ``resolution + 1`` points along a traveling or static sine wave."""
    xs = np.empty(resolution + 1, dtype=np.float64)
    ys = np.empty(resolution + 1, dtype=np.float64)
    k = 2.0 * math.pi / wavelength
    omega = 2.0 * math.pi * speed / wavelength
    for i in range(resolution + 1):
        lx = x_start + (i / resolution) * width
        xs[i] = lx
        ys[i] = y_base + amplitude * math.sin(k * lx - omega * t + phase)
    return xs, ys


@jit_fast
def _sample_superposition_kernel(x_start, width, resolution, t, amplitudes, wavelengths, speeds, phases, y_base, n_waves):
    """Samples individual harmonic wave traces and their linear superposition sum."""
    xs = np.empty(resolution + 1, dtype=np.float64)
    comp_ys = np.empty((n_waves, resolution + 1), dtype=np.float64)
    result_ys = np.empty(resolution + 1, dtype=np.float64)
    for i in range(resolution + 1):
        lx = x_start + (i / resolution) * width
        xs[i] = lx
        tot_dy = 0.0
        for w in range(n_waves):
            kw = 2.0 * math.pi / wavelengths[w]
            om = 2.0 * math.pi * speeds[w] / wavelengths[w]
            dy = amplitudes[w] * math.sin(kw * lx - om * t + phases[w])
            comp_ys[w, i] = y_base + dy
            tot_dy += dy
        result_ys[i] = y_base + tot_dy
    return xs, comp_ys, result_ys


@jit_fast
def _sample_wave_packet_kernel(x_start, width, resolution, t, cx, sigma, amplitude, wavelength, speed, phase, y_base):
    """Samples Gaussian wave packet carrier, positive envelope, and negative envelope."""
    xs = np.empty(resolution + 1, dtype=np.float64)
    ys_wave = np.empty(resolution + 1, dtype=np.float64)
    ys_env_pos = np.empty(resolution + 1, dtype=np.float64)
    ys_env_neg = np.empty(resolution + 1, dtype=np.float64)
    k = 2.0 * math.pi / wavelength
    omega = k * speed
    for i in range(resolution + 1):
        lx = x_start + (i / resolution) * width
        env = amplitude * math.exp(-0.5 * ((lx - cx) / sigma) ** 2)
        xs[i] = lx
        ys_wave[i] = y_base + env * math.sin(k * lx - omega * t + phase)
        ys_env_pos[i] = y_base + env
        ys_env_neg[i] = y_base - env
    return xs, ys_wave, ys_env_pos, ys_env_neg


@jit_fast
def _sample_standing_wave_kernel(x_start, width, resolution, t, amplitude, omega, k, y_base):
    """Samples ``y(x, t) = 2A * cos(omega * t) * sin(k * (x - x_start))``."""
    xs = np.empty(resolution + 1, dtype=np.float64)
    ys = np.empty(resolution + 1, dtype=np.float64)
    cos_om = math.cos(omega * t)
    for i in range(resolution + 1):
        lx = x_start + (i / resolution) * width
        xs[i] = lx
        ys[i] = y_base + 2.0 * amplitude * cos_om * math.sin(k * (lx - x_start))
    return xs, ys


def _draw_area_fill(surface: Surface, pts: Sequence[Tuple[float, float]], axis_sy: float, color: Tuple[int, int, int], fill_a: int) -> None:
    """Fills the closed polygon between ``pts`` and horizontal axis ``axis_sy``."""
    if fill_a <= 0 or len(pts) < 2:
        return
    fill_path = skia.Path()
    fill_path.moveTo(float(pts[0][0]), float(axis_sy))
    for p in pts:
        fill_path.lineTo(float(p[0]), float(p[1]))
    fill_path.lineTo(float(pts[-1][0]), float(axis_sy))
    fill_path.close()
    surface.canvas.drawPath(
        fill_path,
        skia.Paint(Color=skia.ColorSetARGB(fill_a, int(color[0]), int(color[1]), int(color[2])), Style=skia.Paint.kFill_Style, AntiAlias=True),
    )


def _draw_polyline_stroke(
    surface: Surface,
    pts: Sequence[Tuple[float, float]],
    color: Tuple[int, int, int],
    alpha_int: int,
    stroke_w: float,
    dash_px: Optional[float] = None,
) -> None:
    """Draws a deduplicated anti-aliased polyline stroke onto ``surface.canvas``."""
    clean: List[Tuple[float, float]] = []
    for p in pts:
        if not clean or abs(p[0] - clean[-1][0]) > 1e-4 or abs(p[1] - clean[-1][1]) > 1e-4:
            clean.append(p)
    if len(clean) < 2:
        return
    path = skia.Path()
    path.moveTo(float(clean[0][0]), float(clean[0][1]))
    for p in clean[1:]:
        path.lineTo(float(p[0]), float(p[1]))
    paint = skia.Paint(
        Color=skia.ColorSetARGB(int(alpha_int), int(color[0]), int(color[1]), int(color[2])),
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=stroke_w,
        AntiAlias=True,
        StrokeCap=skia.Paint.kRound_Cap,
        StrokeJoin=skia.Paint.kRound_Join,
    )
    if dash_px is not None:
        paint.setPathEffect(skia.DashPathEffect.Make([dash_px, dash_px], 0.0))
    surface.canvas.drawPath(path, paint)


def _draw_marker_dots(
    surface: Surface,
    points: Sequence[Tuple[float, float]],
    color: Tuple[int, int, int],
    alpha: float,
    radius: float,
    label_font: Any,
    label_text: str,
    label_above: bool,
) -> None:
    """Draws glowing standing-wave node or antinode circular markers and optional labels."""
    paint_halo = skia.Paint(
        Color=skia.ColorSetARGB(int(alpha * 0.3), int(color[0]), int(color[1]), int(color[2])),
        Style=skia.Paint.kFill_Style, AntiAlias=True,
    )
    paint_core = skia.Paint(
        Color=skia.ColorSetARGB(int(alpha), int(color[0]), int(color[1]), int(color[2])),
        Style=skia.Paint.kFill_Style, AntiAlias=True,
    )
    for sx, sy in points:
        surface.canvas.drawCircle(float(sx), float(sy), float(radius + 6.0), paint_halo)
        surface.canvas.drawCircle(float(sx), float(sy), float(radius), paint_core)
        if label_font:
            lbl = label_font.render(label_text, fgcolor=color)[0]
            lbl.set_alpha(alpha)
            ly = (float(sy) - float(radius) - float(lbl.get_height()) - 4.0) if label_above else (float(sy) + float(radius) + 4.0)
            surface.blit(lbl, (float(sx) - lbl.get_width() * 0.5, ly))
