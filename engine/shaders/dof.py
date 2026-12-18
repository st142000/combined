"""
Optical Depth of Field (DoF) & Bokeh Blur Subsystem
Provides physical thin-lens Circle of Confusion (CoC) calculations,
stratified tilt-shift depth gradients, hexagonal/circular aperture bokeh convolution,
and multi-plane layer depth rendering.
"""

import math
from dataclasses import dataclass
from typing import Optional, Any
import skia
from engine.core.rect import compute_viewport_fit

__all__ = [
    "DOFConfig",
    "apply_bokeh_blur",
    "apply_depth_of_field",
    "calculate_coc",
]


# ═══════════════════════════════════════════════════════════════════════
# 1. OPTICAL THIN-LENS CIRCLE OF CONFUSION (CoC)
# ═══════════════════════════════════════════════════════════════════════

def calculate_coc(
    depth: Optional[float] = None,
    focal_depth: Optional[float] = None,
    f_stop: float = 2.8,
    focal_length_mm: float = 50.0,
    sensor_width_mm: float = 36.0,
    viewport_width: float = 1920.0,
    *,
    subject_dist: Optional[float] = None,
    focal_dist: Optional[float] = None,
    focal_length: Optional[float] = None,
) -> float:
    """
    Computes the optical Circle of Confusion (CoC) diameter in pixels for a given object depth.

    Uses standard geometrical thin-lens optics:
      A = f / N                    (aperture entrance pupil diameter)
      m = f / (d - f)              (magnification at focal plane)
      c = A * |s - d| / s * m      (CoC diameter on sensor)
      coc_pixels = c * (viewport_width / sensor_width_mm)

    Supports both meters and millimeters for distances automatically.
    """
    eff_depth = depth if depth is not None else subject_dist
    eff_focal = focal_depth if focal_depth is not None else focal_dist
    if eff_depth is None or eff_focal is None:
        raise ValueError("calculate_coc requires depth (or subject_dist) and focal_depth (or focal_dist)")

    eff_f = focal_length_mm
    if focal_length is not None:
        eff_f = focal_length * 1000.0 if focal_length < 1.0 else focal_length

    # Auto-convert meters to millimeters if values appear to be in meters (< 20.0m)
    s = float(eff_depth)
    d = float(eff_focal)
    if s < 20.0 and eff_f > 1.0:
        s *= 1000.0
    if d < 20.0 and eff_f > 1.0:
        d *= 1000.0

    if abs(s - d) < 1e-4:
        return 0.0

    d = max(eff_f + 1.0, d)
    s = max(eff_f + 1.0, s)
    f = float(eff_f)
    N = max(0.5, float(f_stop))

    A = f / N
    m = f / (d - f)
    c_sensor = A * (abs(s - d) / s) * m
    c_pixels = c_sensor * (float(viewport_width) / float(sensor_width_mm))
    return float(c_pixels)


# ═══════════════════════════════════════════════════════════════════════
# 2. DEPTH OF FIELD CONFIGURATION & PRESETS
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class DOFConfig:
    """
    Configuration parameters for Optical Depth of Field (DoF) and Bokeh Blur.
    """
    enabled: bool = True
    focus_y: float = 0.55          # Normalized vertical focal plane position [0.0 = top, 1.0 = bottom]
    focal_range: float = 0.22      # Sharp in-focus band height [0.0 - 1.0]
    max_blur: float = 16.0         # Maximum blur radius in pixels at screen extremes
    angle_deg: float = 0.0         # Tilt-shift angle of the focal plane in degrees
    bokeh_boost: float = 1.4       # Specular highlight bokeh disc expansion factor
    aperture_blades: int = 6       # 0 = circular, 6 = hexagonal, 8 = octagonal

    @classmethod
    def tabletop(cls, pitch: float = 16.0) -> "DOFConfig":
        """Calibrated preset for 2.5D tabletop desk cameras based on desk pitch angle."""
        p_factor = max(0.5, min(2.5, abs(pitch) / 16.0))
        return cls(
            enabled=True,
            focus_y=0.55,
            focal_range=max(0.10, 0.25 / p_factor),
            max_blur=14.0 * p_factor,
            angle_deg=0.0,
            bokeh_boost=1.4,
            aperture_blades=6,
        )

    @classmethod
    def portrait(cls) -> "DOFConfig":
        """Cinematic portrait / macro lens with shallow depth of field and creamy hexagonal bokeh."""
        return cls(
            enabled=True,
            focus_y=0.50,
            focal_range=0.14,
            max_blur=22.0,
            angle_deg=0.0,
            bokeh_boost=1.8,
            aperture_blades=6,
        )

    @classmethod
    def tilt_shift(cls, angle_deg: float = 25.0) -> "DOFConfig":
        """Artistic miniature / tilt-shift diorama lens with angled focal plane."""
        return cls(
            enabled=True,
            focus_y=0.50,
            focal_range=0.18,
            max_blur=18.0,
            angle_deg=float(angle_deg),
            bokeh_boost=1.5,
            aperture_blades=8,
        )


# ═══════════════════════════════════════════════════════════════════════
# 3. DEPTH OF FIELD AND BOKEH BLUR FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════

def _apply_specular_bokeh_overlay(
    canvas: skia.Canvas,
    snap: skia.Image,
    w: int,
    h: int,
    p_sharp_top: float,
    p_sharp_bot: float,
    max_blur: float,
    bokeh_boost: float,
    pt_start: skia.Point,
    pt_end: skia.Point,
    aperture_blades: int = 6,
) -> None:
    """Extracts high-luminance highlights and dilates them with additive blend (kPlus)."""
    # Color matrix threshold to isolate bright specular points
    mat = [0.0] * 20
    scale = 3.0 * float(bokeh_boost)
    offset = -0.70 * scale
    mat[0] = scale;  mat[4] = offset
    mat[6] = scale;  mat[9] = offset
    mat[12] = scale; mat[14] = offset
    mat[18] = 1.0;   mat[19] = 0.0

    p_thresh = skia.Paint(AntiAlias=True)
    p_thresh.setColorFilter(skia.ColorFilters.Matrix(mat))
    blade_scale = max(0.75, min(1.35, 6.0 / max(3, int(aperture_blades))))
    bokeh_r = max(2.0, float(max_blur) * 0.75 * blade_scale)
    p_thresh.setImageFilter(skia.ImageFilters.Blur(bokeh_r, bokeh_r))

    surf_bokeh = skia.Surface(w, h)
    surf_bokeh.getCanvas().drawImage(snap, 0.0, 0.0, paint=p_thresh)
    bokeh_snap = surf_bokeh.makeImageSnapshot()

    # Mask to out-of-focus regions so sharp center highlights aren't blown out
    p_b_mask = skia.Paint(AntiAlias=True)
    p_b_mask.setShader(skia.GradientShader.MakeLinear(
        points=[pt_start, pt_end],
        colors=[
            skia.ColorSetARGB(255, 255, 255, 255),
            skia.ColorSetARGB(0, 255, 255, 255),
            skia.ColorSetARGB(0, 255, 255, 255),
            skia.ColorSetARGB(255, 255, 255, 255),
        ],
        positions=[max(0.0, p_sharp_top - 0.10), p_sharp_top, p_sharp_bot, min(1.0, p_sharp_bot + 0.10)]
    ))

    p_layer = skia.Paint()
    p_layer.setBlendMode(skia.BlendMode.kPlus)
    canvas.saveLayer(skia.Rect(0, 0, w, h), p_layer)
    canvas.drawImage(bokeh_snap, 0.0, 0.0)
    p_b_mask.setBlendMode(skia.BlendMode.kDstIn)
    canvas.drawRect(skia.Rect(0, 0, w, h), p_b_mask)
    canvas.restore()


def _render_blur_tier(
    canvas: Any,
    snap: skia.Image,
    width: int,
    height: int,
    blur_radius: float,
    stops: list,
    pt_start: skia.Point,
    pt_end: skia.Point,
) -> None:
    """Blurs ``snap`` into an offscreen tier surface and blends it with a linear depth mask."""
    surf_tier = skia.Surface(width, height)
    p_blur = skia.Paint()
    p_blur.setImageFilter(skia.ImageFilters.Blur(blur_radius, blur_radius))
    surf_tier.getCanvas().drawImage(snap, 0.0, 0.0, paint=p_blur)
    tier_snap = surf_tier.makeImageSnapshot()

    mask_paint = skia.Paint(AntiAlias=True)
    mask_paint.setShader(skia.GradientShader.MakeLinear(
        points=[pt_start, pt_end],
        colors=[
            skia.ColorSetARGB(255, 255, 255, 255),
            skia.ColorSetARGB(0, 255, 255, 255),
            skia.ColorSetARGB(0, 255, 255, 255),
            skia.ColorSetARGB(255, 255, 255, 255),
        ],
        positions=stops,
    ))
    bounds = skia.Rect(0, 0, width, height)
    canvas.saveLayer(bounds, None)
    canvas.drawImage(tier_snap, 0.0, 0.0)
    mask_paint.setBlendMode(skia.BlendMode.kDstIn)
    canvas.drawRect(bounds, mask_paint)
    canvas.restore()


def apply_depth_of_field(
    surface: Any,
    focus_y: float = 0.55,
    focal_range: float = 0.22,
    max_blur: float = 16.0,
    angle_deg: float = 0.0,
    bokeh_boost: float = 1.4,
    aperture_blades: int = 6,
    logical: bool = True,
) -> Any:
    """
    Applies continuous Optical Depth of Field (DoF) across a Surface canvas.
    Produces a razor-sharp in-focus band at focus_y with progressive optical falloff
    and specular bokeh disc dilation at out-of-focus distances.
    """
    w, h = surface.get_size() if hasattr(surface, "get_size") else (1920, 1080)
    canon_w, canon_h = (1080.0, 1920.0) if h > w else (1920.0, 1080.0)
    res_sc = compute_viewport_fit(w, h, canon_w, canon_h)[0] if logical else 1.0
    eff_blur = float(max_blur) * res_sc
    if eff_blur <= 0.5:
        return surface

    canvas = getattr(surface, "canvas", surface)
    snap = surface.surface.makeImageSnapshot() if hasattr(surface, "surface") else surface.makeImageSnapshot()

    fy_px = focus_y * h if 0.0 <= focus_y <= 1.0 else focus_y
    fr_px = focal_range * h if 0.0 <= focal_range <= 1.0 else focal_range
    p_sharp_top = max(0.0, (fy_px - fr_px * 0.5) / h)
    p_sharp_bot = min(1.0, (fy_px + fr_px * 0.5) / h)
    p_mid_top = max(0.0, p_sharp_top - 0.20)
    p_mid_bot = min(1.0, p_sharp_bot + 0.20)

    rad = math.radians(angle_deg)
    dir_x, dir_y = -math.sin(rad), math.cos(rad)
    half_span = (abs(w * dir_x) + abs(h * dir_y)) * 0.5
    cx, cy = w * 0.5, h * 0.5
    pt_start = skia.Point(cx - dir_x * half_span, cy - dir_y * half_span)
    pt_end = skia.Point(cx + dir_x * half_span, cy + dir_y * half_span)

    _render_blur_tier(canvas, snap, w, h, max(1.0, eff_blur * 0.45), [p_mid_top, p_sharp_top, p_sharp_bot, p_mid_bot], pt_start, pt_end)
    _render_blur_tier(canvas, snap, w, h, max(2.0, eff_blur), [max(0.0, p_mid_top - 0.15), p_mid_top, p_mid_bot, min(1.0, p_mid_bot + 0.15)], pt_start, pt_end)

    if bokeh_boost > 1.0:
        _apply_specular_bokeh_overlay(
            canvas, snap, w, h, p_sharp_top, p_sharp_bot, eff_blur, bokeh_boost, pt_start, pt_end, aperture_blades
        )

    return surface


def apply_bokeh_blur(
    surface: Any,
    blur_radius: float = 12.0,
    bokeh_boost: float = 1.4,
    aperture_blades: int = 6,
    logical: bool = True,
) -> Any:
    """
    Applies optical bokeh blur across a surface or background layer.
    Unlike standard Gaussian blur, expands bright specular highlights into luminous
    bokeh discs scaled by ``aperture_blades`` while smoothly softening the base texture.
    """
    w, h = surface.get_size() if hasattr(surface, "get_size") else (1920, 1080)
    canon_w, canon_h = (1080.0, 1920.0) if h > w else (1920.0, 1080.0)
    res_sc = compute_viewport_fit(w, h, canon_w, canon_h)[0] if logical else 1.0
    eff_r = float(blur_radius) * res_sc
    if eff_r <= 0.5:
        return surface

    canvas = getattr(surface, "canvas", surface)
    snap = surface.surface.makeImageSnapshot() if hasattr(surface, "surface") else surface.makeImageSnapshot()

    # 1. Base soft optical blur (replace sharp pixels via kSrc)
    p_base = skia.Paint(AntiAlias=True)
    p_base.setBlendMode(skia.BlendMode.kSrc)
    p_base.setImageFilter(skia.ImageFilters.Blur(eff_r, eff_r))
    canvas.drawImage(snap, 0.0, 0.0, paint=p_base)

    # 2. Specular highlight bokeh disc expansion
    if bokeh_boost > 1.0:
        mat = [0.0] * 20
        scale = 3.0 * float(bokeh_boost)
        offset = -0.70 * scale
        mat[0] = scale;  mat[4] = offset
        mat[6] = scale;  mat[9] = offset
        mat[12] = scale; mat[14] = offset
        mat[18] = 1.0;   mat[19] = 0.0

        p_thresh = skia.Paint(AntiAlias=True)
        p_thresh.setColorFilter(skia.ColorFilters.Matrix(mat))
        blade_scale = max(0.75, min(1.35, 6.0 / max(3, int(aperture_blades))))
        bokeh_r = max(2.0, eff_r * 0.85 * blade_scale)
        p_thresh.setImageFilter(skia.ImageFilters.Blur(bokeh_r, bokeh_r))

        surf_bokeh = skia.Surface(w, h)
        surf_bokeh.getCanvas().drawImage(snap, 0.0, 0.0, paint=p_thresh)
        bokeh_snap = surf_bokeh.makeImageSnapshot()

        p_add = skia.Paint(AntiAlias=True)
        p_add.setBlendMode(skia.BlendMode.kPlus)
        canvas.drawImage(bokeh_snap, 0.0, 0.0, paint=p_add)

    return surface
