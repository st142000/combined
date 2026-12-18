"""
engine/ui/_scanner_heatmap.py
Continuous 2D Gaussian density heatmap renderer with scientific colormaps and sweep wavefronts.
"""

import math
from typing import List, Optional, Tuple, Union

import numpy as np
import skia

from engine.core.font import get_font
from engine.core.rect import canvas_ui_scale
from engine.ui.cards import resolve_skia_canvas
from engine.utils.opts import extract_opts, resolve_named_preset
from engine.ui._scanner_palettes import HEATMAP_COLORMAPS, get_colormap_lut


HeatmapPoint = Union[Tuple[float, float, float], Tuple[float, float, float, float]]


def _compute_heatmap_density(
    rx: float,
    ry: float,
    rw: float,
    rh: float,
    points: List[HeatmapPoint],
    max_intensity: float,
    default_r: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Evaluates normalized 2D Gaussian splat density across the raster grid."""
    grid_w = max(32, min(240, int(float(rw) / 6.0)))
    grid_h = max(24, min(160, int(float(rh) / 6.0)))

    xs = np.linspace(rx, rx + rw, grid_w, dtype=np.float32)
    ys = np.linspace(ry, ry + rh, grid_h, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)

    density = np.zeros((grid_h, grid_w), dtype=np.float32)
    for pt in points:
        px = float(pt[0])
        py = float(pt[1])
        w = float(pt[2])
        r_val = float(pt[3]) if len(pt) >= 4 else default_r
        sigma = max(5.0, r_val * 0.45)
        d2 = (gx - px) ** 2 + (gy - py) ** 2
        density += w * np.exp(-d2 / (2.0 * sigma ** 2))

    max_val = max(1e-5, float(max_intensity))
    return np.clip(density / max_val, 0.0, 1.0), gx, gy, grid_w, grid_h


def _apply_wavefront_modulation(
    density: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    rx: float,
    ry: float,
    rw: float,
    rh: float,
    scan_p: float,
    sweep_type: str,
) -> np.ndarray:
    """Attenuates unscanned regions ahead of the wavefront and adds wavefront bloom."""
    p_val = max(0.0, min(1.0, float(scan_p)))
    if sweep_type == "radial":
        cx, cy = rx + rw * 0.5, ry + rh * 0.5
        wave_r = math.hypot(rw * 0.5, rh * 0.5) * p_val
        dist_c = np.sqrt((gx - cx) ** 2 + (gy - cy) ** 2)
        density[dist_c > wave_r] *= 0.18
        density += np.exp(-np.abs(dist_c - wave_r) / 14.0) * 0.35
    else:
        sweep_x = rx + rw * p_val
        density[gx > sweep_x] *= 0.18
        density += np.exp(-np.abs(gx - sweep_x) / 14.0) * 0.35
    return np.clip(density, 0.0, 1.0)


def _blit_heatmap_raster(
    canvas: skia.Canvas,
    density: np.ndarray,
    lut: np.ndarray,
    rx: float,
    ry: float,
    rw: float,
    rh: float,
    grid_w: int,
    grid_h: int,
    eff_a: float,
) -> None:
    """Maps scalar density via colormap LUT, premultiplies alpha, and blits onto canvas."""
    indices = (density * 255.0).astype(np.uint8)
    rgba = lut[indices].copy()
    if eff_a < 0.999:
        rgba[:, :, 3] = np.clip(rgba[:, :, 3].astype(np.float32) * eff_a, 0.0, 255.0).astype(np.uint8)

    # Premultiply RGB by alpha so transparent pixels contribute (0, 0, 0, 0)
    alpha_f = rgba[:, :, 3:4].astype(np.float32) / 255.0
    rgba[:, :, :3] = np.clip(rgba[:, :, :3].astype(np.float32) * alpha_f, 0.0, 255.0).astype(np.uint8)

    info = skia.ImageInfo.Make(
        grid_w,
        grid_h,
        skia.ColorType.kRGBA_8888_ColorType,
        skia.AlphaType.kPremul_AlphaType,
    )
    img_raster = skia.Image.MakeRasterData(info, skia.Data.MakeWithCopy(rgba.tobytes()), grid_w * 4)
    canvas.drawImageRect(
        img_raster,
        skia.Rect(rx, ry, rx + rw, ry + rh),
        skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kNearest),
        skia.Paint(AntiAlias=True),
    )


def _draw_heatmap_contours_and_wavefront(
    canvas: skia.Canvas,
    rect: Tuple[float, float, float, float],
    points: List[HeatmapPoint],
    default_r: float,
    contour_lines: bool,
    contour_levels: int,
    scan_p: Optional[float],
    sweep_type: str,
    time_sec: float,
    eff_a: float,
) -> None:
    """Draws elevation contour isolines around density peaks and optional linear wavefront beam."""
    rx, ry, rw, rh = rect
    if contour_lines:
        p_contour = skia.Paint(
            Color=skia.ColorSetARGB(int(100 * eff_a), 255, 255, 255),
            StrokeWidth=1.0,
            Style=skia.Paint.kStroke_Style,
            AntiAlias=True,
        )
        for pt in points:
            px, py = float(pt[0]), float(pt[1])
            r_val = float(pt[3]) if len(pt) >= 4 else default_r
            for lvl in range(1, contour_levels + 1):
                c_frac = lvl / float(contour_levels + 1)
                c_rad = r_val * (1.0 - c_frac * 0.6)
                p_contour.setColor(skia.ColorSetARGB(int((60 + c_frac * 80) * eff_a), 255, 255, 255))
                canvas.drawCircle(px, py, c_rad, p_contour)

    if scan_p is not None and sweep_type == "linear":
        sx = rx + rw * max(0.0, min(1.0, float(scan_p)))
        shimmer = 0.85 + 0.15 * math.sin(float(time_sec) * 6.0)
        p_wline = skia.Paint(
            Color=skia.ColorSetARGB(int(220 * eff_a), 255, 255, 255),
            StrokeWidth=2.0,
            Style=skia.Paint.kStroke_Style,
            AntiAlias=True,
        )
        canvas.drawLine(sx, ry, sx, ry + rh, p_wline)

        p_wglow = skia.Paint(
            Color=skia.ColorSetARGB(int(90 * shimmer * eff_a), 255, 200, 100),
            StrokeWidth=8.0,
            Style=skia.Paint.kStroke_Style,
            AntiAlias=True,
        )
        p_wglow.setImageFilter(skia.ImageFilters.Blur(4.0, 4.0))
        canvas.drawLine(sx, ry, sx, ry + rh, p_wglow)


def _draw_heatmap_colorbar(
    canvas: skia.Canvas,
    rx: float,
    ry: float,
    rw: float,
    rh: float,
    colormap: str,
    ui_sc: float,
    eff_a: float,
) -> None:
    """Draws the vertical calibrated colormap legend strip to the right of the heatmap."""
    bar_w = 12.0 * ui_sc
    bar_h = min(140.0 * ui_sc, rh * 0.75)
    bar_x = rx + rw + 12.0 * ui_sc
    bar_y = ry + (rh - bar_h) * 0.5

    stops = resolve_named_preset(str(colormap), HEATMAP_COLORMAPS, "heatmap colormap")
    colors_skia = [skia.ColorSetARGB(int(240 * eff_a), r, g, b) for r, g, b in reversed(stops)]
    shader_bar = skia.GradientShader.MakeLinear(
        points=[skia.Point(bar_x, bar_y), skia.Point(bar_x, bar_y + bar_h)],
        colors=colors_skia,
    )
    bar_rect = skia.Rect(bar_x, bar_y, bar_x + bar_w, bar_y + bar_h)
    bar_rad = 2.0 * ui_sc
    canvas.drawRoundRect(bar_rect, bar_rad, bar_rad, skia.Paint(Shader=shader_bar, AntiAlias=True))

    bar_bw = max(1.0, ui_sc)
    p_bar_bdr = skia.Paint(
        Color=skia.ColorSetARGB(int(120 * eff_a), 148, 163, 184),
        StrokeWidth=bar_bw,
        Style=skia.Paint.kStroke_Style,
        AntiAlias=True,
    )
    inner_rad = max(0.0, bar_rad - bar_bw * 0.5)
    canvas.drawRoundRect(bar_rect.makeInset(bar_bw * 0.5, bar_bw * 0.5), inner_rad, inner_rad, p_bar_bdr)

    f_leg = get_font("Inter", max(6, int(round(8 * ui_sc))), bold=True)
    f_leg.draw_to_canvas(canvas, "MAX", pos=(bar_x + bar_w + 5.0 * ui_sc, bar_y - 2.0 * ui_sc), color=(226, 232, 240), alpha=eff_a)
    f_leg.draw_to_canvas(canvas, "MED", pos=(bar_x + bar_w + 5.0 * ui_sc, bar_y + bar_h * 0.5 - 4.0 * ui_sc), color=(148, 163, 184), alpha=eff_a)
    f_leg.draw_to_canvas(canvas, "MIN", pos=(bar_x + bar_w + 5.0 * ui_sc, bar_y + bar_h - 6.0 * ui_sc), color=(100, 116, 139), alpha=eff_a)


_HEATMAP_DEFAULTS = {
    "max_intensity": 1.0,
    "radius": 75.0,
    "contour_lines": True,
    "contour_levels": 4,
    "show_colorbar": True,
    "alpha": 1.0,
    "time_sec": 0.0,
}


def draw_heatmap_sweeper(
    canvas: skia.Canvas,
    rect: Tuple[float, float, float, float],
    points: List[HeatmapPoint],
    colormap: str = "turbo",
    scan_p: Optional[float] = None,
    sweep_type: str = "linear",
    **opts,
) -> None:
    """Renders a continuous 2D Gaussian density heatmap with thermal colormaps and sweep wavefront."""
    cfg = extract_opts(opts, _HEATMAP_DEFAULTS, "draw_heatmap_sweeper")
    eff_a = max(0.0, min(1.0, float(cfg["alpha"])))
    if eff_a < 0.005 or not points:
        return

    canvas = resolve_skia_canvas(canvas)
    rx, ry, rw, rh = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
    if rw <= 0.0 or rh <= 0.0:
        return
    ui_sc = canvas_ui_scale(canvas)
    lut = get_colormap_lut(colormap)
    default_r = max(10.0, float(cfg["radius"]))

    density, gx, gy, grid_w, grid_h = _compute_heatmap_density(
        rx, ry, rw, rh, points, cfg["max_intensity"], default_r
    )
    if scan_p is not None:
        density = _apply_wavefront_modulation(
            density, gx, gy, rx, ry, rw, rh, scan_p, sweep_type
        )

    canvas.save()
    canvas.clipRect(skia.Rect(rx, ry, rx + rw, ry + rh), skia.ClipOp.kIntersect, True)
    _blit_heatmap_raster(canvas, density, lut, rx, ry, rw, rh, grid_w, grid_h, eff_a)
    _draw_heatmap_contours_and_wavefront(
        canvas,
        (rx, ry, rw, rh),
        points,
        default_r,
        bool(cfg["contour_lines"]),
        int(cfg["contour_levels"]),
        scan_p,
        sweep_type,
        float(cfg["time_sec"]),
        eff_a,
    )
    canvas.restore()

    if cfg["show_colorbar"]:
        _draw_heatmap_colorbar(canvas, rx, ry, rw, rh, colormap, ui_sc, eff_a)


__all__ = ["draw_heatmap_sweeper"]
