"""Color parsing helpers, radial glow shaders, and multi-tier optical emission mixin."""

import math
from typing import Any, Optional, Tuple, Union
import skia

__all__ = [
    "_SurfaceGlowMixin",
    "_extract_rgb_float",
    "_parse_color",
    "make_smooth_radial_glow_shader",
]


def _extract_rgb_float(col: Any) -> Tuple[float, float, float]:
    """Extract normalized ``(r, g, b)`` floats in ``[0.0, 1.0]``."""
    if isinstance(col, (tuple, list)):
        return (
            max(0.0, min(1.0, float(col[0]) / 255.0)),
            max(0.0, min(1.0, float(col[1]) / 255.0)),
            max(0.0, min(1.0, float(col[2]) / 255.0)),
        )
    if isinstance(col, int):
        return (((col >> 16) & 0xFF) / 255.0, ((col >> 8) & 0xFF) / 255.0, (col & 0xFF) / 255.0)
    return (1.0, 1.0, 1.0)


def _parse_color(col: Any, alpha: float = 1.0) -> int:
    """Parse RGB/RGBA tuple or packed ARGB int and apply opacity multiplier ``alpha``."""
    a = int(max(0.0, min(1.0, alpha)) * 255)
    if isinstance(col, int):
        if alpha < 1.0:
            orig_a = (col >> 24) & 0xFF
            eff_a = int(orig_a * max(0.0, min(1.0, alpha)))
            return (col & 0x00FFFFFF) | (eff_a << 24)
        return col
    if isinstance(col, (tuple, list)):
        r = max(0, min(255, int(col[0])))
        g = max(0, min(255, int(col[1])))
        b = max(0, min(255, int(col[2])))
        if len(col) == 3:
            return skia.ColorSetARGB(a, r, g, b)
        if len(col) >= 4:
            eff_a = int(max(0.0, min(1.0, (float(col[3]) / 255.0) * alpha)) * 255)
            return skia.ColorSetARGB(eff_a, r, g, b)
    return skia.ColorSetARGB(a, 255, 255, 255)


def make_smooth_radial_glow_shader(
    center: Tuple[float, float],
    radius: float,
    color: Any,
    alpha: float = 0.4,
    falloff: str = "gaussian",
    n_stops: int = 64,
) -> Tuple[skia.Shader, skia.Paint]:
    """Create a dithered float32 radial glow gradient shader and additive Skia paint."""
    eff_a = alpha if (isinstance(alpha, float) and alpha <= 1.0) else (max(0.0, min(255.0, float(alpha))) / 255.0)
    positions, colors = [], []
    r, g, b = _extract_rgb_float(color)
    e_decay = math.exp(-3.5)
    for i in range(n_stops):
        u = float(i) / float(n_stops - 1)
        if falloff == "gaussian":
            w = max(0.0, (math.exp(-3.5 * u * u) - e_decay) / (1.0 - e_decay))
        elif falloff == "cosine":
            w = 0.5 * (1.0 + math.cos(u * math.pi))
        else:
            w = max(0.0, 1.0 - (6.0 * (u**5) - 15.0 * (u**4) + 10.0 * (u**3)))
        positions.append(u)
        colors.append(skia.Color4f(r, g, b, eff_a * w))

    shader = skia.GradientShader.MakeRadial(
        skia.Point(float(center[0]), float(center[1])),
        float(max(1.0, radius)),
        colors,
        positions,
        skia.TileMode.kClamp,
    )
    paint = skia.Paint(Shader=shader, BlendMode=skia.BlendMode.kPlus, AntiAlias=True)
    paint.setDither(True)
    return shader, paint


def _norm_alpha(alpha: float) -> float:
    """Normalize ``[0, 1]`` float or ``(1, 255]`` byte opacity to ``[0.0, 1.0]``."""
    if isinstance(alpha, float) and alpha <= 1.0:
        return max(0.0, min(1.0, alpha))
    return max(0.0, min(255.0, float(alpha))) / 255.0


class _SurfaceGlowMixin:
    """Gaussian bloom, radial lighting, and multi-tier luminous glow methods for ``Surface``."""

    def draw_glow_circle(
        self,
        center: Tuple[float, float],
        radius: float,
        color: Any = (255, 255, 255),
        glow_radius: Optional[float] = None,
        alpha: float = 1.0,
        glow_alpha: Optional[float] = None,
        core_alpha: float = 1.0,
        white_core: bool = True,
        white_core_radius: Optional[float] = None,
        pulse: float = 1.0,
    ) -> None:
        """Draw a glowing circular node using soft bloom, chroma core, and white focal pin."""
        eff_a = _norm_alpha(alpha)
        if eff_a < 0.005:
            return
        cx, cy = float(center[0]), float(center[1])
        r_core = max(0.0, float(radius))
        base_glow_r = max(1.0, float(glow_radius)) if glow_radius is not None else (max(12.0, r_core * 2.4) if r_core > 0 else 24.0)
        eff_glow_r = base_glow_r * max(0.05, float(pulse))

        b_alpha = glow_alpha if glow_alpha is not None else (eff_a * 0.42)
        if b_alpha > 0.005 and eff_glow_r > 1.0:
            p_bloom = skia.Paint(
                Color=_parse_color(color, b_alpha), AntiAlias=True,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(2.0, eff_glow_r * 0.48)),
            )
            self.canvas.drawCircle(cx, cy, max(0.5, eff_glow_r * 0.65), p_bloom)
        c_alpha = min(1.0, max(0.0, float(core_alpha) * eff_a))
        if r_core > 0.5 and c_alpha > 0.005:
            self.canvas.drawCircle(cx, cy, r_core, skia.Paint(Color=_parse_color(color, c_alpha), AntiAlias=True, Style=skia.Paint.kFill_Style))
        if white_core and r_core > 1.5 and eff_a > 0.01:
            w_r = float(white_core_radius) if white_core_radius is not None else max(1.5, r_core * 0.35)
            self.canvas.drawCircle(cx, cy, max(0.5, w_r), skia.Paint(Color=skia.ColorSetARGB(int(eff_a * 0.95 * 255), 255, 255, 255), AntiAlias=True, Style=skia.Paint.kFill_Style))

    def draw_studio_glow(
        self,
        center: Tuple[float, float],
        radius: Union[float, Tuple[float, float]],
        color: Any = (255, 215, 0),
        intensity: float = 1.0,
        shape: str = "ellipse",
        rect_size: Optional[Tuple[float, float]] = None,
        corner_radius: float = 16.0,
        core_burn: bool = True,
        spread: float = 1.0,
    ) -> None:
        """Render 5-octave cascading Gaussian optical bloom with optional specular core burn."""
        eff_i = max(0.0, float(intensity))
        if eff_i < 0.005:
            return
        cx, cy = float(center[0]), float(center[1])
        rx, ry = (float(radius[0]), float(radius[1])) if isinstance(radius, (tuple, list)) else (float(radius), float(radius))
        if rx <= 0.0 or ry <= 0.0:
            return
        max_dim = max(rx, ry) * max(0.2, float(spread))
        r_f, g_f, b_f = _extract_rgb_float(color)
        is_rect = shape == "rect" or rect_size is not None
        if is_rect:
            rw, rh = rect_size if rect_size is not None else (rx * 0.75, ry * 0.50)
            emitter = skia.Rect(cx - rw / 2.0, cy - rh / 2.0, cx + rw / 2.0, cy + rh / 2.0)
        else:
            erx, ery = rx * 0.30, ry * 0.30
            emitter = skia.Rect(cx - erx, cy - ery, cx + erx, cy + ery)

        for mult_s, alpha_mult in ((1.00, 0.14), (0.55, 0.20), (0.30, 0.28), (0.14, 0.35), (0.06, 0.45)):
            eff_a = min(1.0, alpha_mult * eff_i)
            if eff_a >= 0.003:
                paint = skia.Paint(
                    Color4f=skia.Color4f(r_f, g_f, b_f, eff_a),
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(1.0, float(mult_s * max_dim))),
                    AntiAlias=True, BlendMode=skia.BlendMode.kPlus,
                )
                self.canvas.drawRoundRect(emitter, float(corner_radius), float(corner_radius), paint) if is_rect else self.canvas.drawOval(emitter, paint)

        if core_burn and eff_i > 0.10:
            p_burn = skia.Paint(
                Color4f=skia.Color4f(1.0, 0.98, 0.92, min(1.0, 0.45 * eff_i)),
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(2.0, 0.035 * max_dim)),
                AntiAlias=True, BlendMode=skia.BlendMode.kPlus,
            )
            if is_rect:
                self.canvas.drawRoundRect(emitter, float(corner_radius), float(corner_radius), p_burn)
            else:
                self.canvas.drawOval(skia.Rect(cx - erx * 0.6, cy - ery * 0.6, cx + erx * 0.6, cy + ery * 0.6), p_burn)

    def draw_focal_glow(
        self,
        center: Tuple[float, float],
        radius: Union[float, Tuple[float, float]],
        color: Any = (255, 255, 255),
        alpha: float = 0.35,
        shape: str = "ellipse",
        rect_size: Optional[Tuple[float, float]] = None,
        corner_radius: float = 16.0,
        core_burn: bool = True,
    ) -> None:
        """Draw studio-grade physical optical glow scaled from ``alpha``."""
        eff_intensity = _norm_alpha(alpha) * 2.8
        self.draw_studio_glow(
            center=center, radius=radius, color=color, intensity=eff_intensity,
            shape=shape, rect_size=rect_size, corner_radius=corner_radius, core_burn=core_burn,
        )

    def draw_radial_glow(
        self,
        center: Tuple[float, float],
        radius: float,
        color: Any = (255, 255, 255),
        alpha: float = 0.4,
        falloff: str = "gaussian",
        n_stops: int = 64,
    ) -> None:
        """Draw a dithered atmospheric radial gradient glow at ``center``."""
        eff_a = _norm_alpha(alpha)
        if eff_a < 0.005 or radius <= 0:
            return
        _shader, paint = make_smooth_radial_glow_shader(center=center, radius=radius, color=color, alpha=eff_a, falloff=falloff, n_stops=n_stops)
        self.canvas.drawCircle(skia.Point(float(center[0]), float(center[1])), float(radius), paint)

    def draw_ambient_lighting(
        self,
        center: Optional[Tuple[float, float]] = None,
        radius: Optional[float] = None,
        color: Any = (255, 255, 255),
        alpha: float = 0.08,
        falloff: str = "smootherstep",
        n_stops: int = 96,
    ) -> None:
        """Render full-canvas unclipped atmospheric radial wash."""
        eff_a = _norm_alpha(alpha)
        if eff_a < 0.003:
            return
        cx = float(center[0]) if center is not None else (self.width * 0.5)
        cy = float(center[1]) if center is not None else (self.height * 0.5)
        rad = float(radius) if radius is not None else (math.hypot(self.width, self.height) * 0.75)
        _shader, paint = make_smooth_radial_glow_shader(center=(cx, cy), radius=rad, color=color, alpha=eff_a, falloff=falloff, n_stops=n_stops)
        self.canvas.drawRect(skia.Rect(0, 0, float(self.width), float(self.height)), paint)

    def draw_glow_line(
        self,
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        color: Any = (255, 255, 255),
        width: float = 2.0,
        glow_width: Optional[float] = None,
        alpha: float = 1.0,
        white_core: bool = True,
    ) -> None:
        """Render a 4-tier luminous laser line (Bloom -> Aura -> Core -> White Centerline)."""
        eff_a = _norm_alpha(alpha)
        if eff_a < 0.005:
            return
        x1, y1, x2, y2 = float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1])
        w = max(0.5, float(width))
        bloom_w = max(1.0, float(glow_width) if glow_width is not None else max(w * 5.0, w + 14.0))
        aura_w = max(w * 2.4, w + 4.0)
        tiers = [
            (bloom_w, eff_a * 0.22, color, bloom_w * 0.38),
            (aura_w, eff_a * 0.55, color, aura_w * 0.35),
            (w, eff_a, color, 0.0),
        ]
        if white_core and w >= 1.2:
            tiers.append((max(0.8, w * 0.35), eff_a * 0.90, (255, 255, 255), 0.0))
        for stroke_w, tier_a, tier_col, blur_sigma in tiers:
            paint = skia.Paint(
                Color=_parse_color(tier_col, tier_a), Style=skia.Paint.kStroke_Style,
                StrokeWidth=stroke_w, StrokeCap=skia.Paint.kRound_Cap, AntiAlias=True,
            )
            if blur_sigma > 0.0:
                paint.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, blur_sigma))
            self.canvas.drawLine(x1, y1, x2, y2, paint)
