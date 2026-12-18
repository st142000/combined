"""Shared timing, easing, stateless particle, and vector helpers for Gridnum All-of-Maths scenes."""

import math
import os
import random
from typing import Any, Optional, Sequence, Tuple
import skia

from clients.gridnum._brand.palette import (
    COLOR_BG_CARD,
    COLOR_BG_DARK,
    COLOR_BG_SURFACE,
    COLOR_BORDER,
    COLOR_TEXT_HERO,
    get_luminous_spec,
)
from engine.core import Rect
from engine.utils.easing import Easing
from engine.utils.math import clamp, lerp_color as _engine_lerp_color

__all__ = [
    "PROJECT_ROOT",
    "StatelessBinaryStream",
    "StatelessParticle",
    "clamp01",
    "draw_luminous_path",
    "draw_room_bg",
    "draw_scaled_surface",
    "ease_in",
    "ease_in_out",
    "ease_io",
    "ease_out",
    "ease_overshoot",
    "fade",
    "frame_window",
    "lerp",
    "lerp_color",
    "typewriter",
]

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
)


def clamp01(x: float) -> float:
    """Clamp scalar value into ``[0.0, 1.0]``."""
    return clamp(float(x), 0.0, 1.0)


def lerp(a: float, b: float, t: float) -> float:
    """Linearly interpolate between ``a`` and ``b`` with clamped progress ``t``."""
    return float(a) + (float(b) - float(a)) * clamp01(t)


def lerp_color(c1: Sequence[int], c2: Sequence[int], t: float) -> Tuple[int, int, int]:
    """Linearly interpolate between two RGB 3-tuples."""
    return _engine_lerp_color((int(c1[0]), int(c1[1]), int(c1[2])), (int(c2[0]), int(c2[1]), int(c2[2])), clamp01(t))


def ease_in(t: float) -> float:
    """Cubic ease-in curve."""
    return Easing.ease_in_cubic(clamp01(t))


def ease_out(t: float) -> float:
    """Cubic ease-out curve."""
    return Easing.ease_out_cubic(clamp01(t))


def ease_in_out(t: float) -> float:
    """Hermite smoothstep ease-in-out curve."""
    return Easing.smooth_step(clamp01(t))


ease_io = ease_in_out


def ease_overshoot(t: float) -> float:
    """Cubic ease-out with subtle sinusoidal overshoot peak."""
    u = clamp01(t)
    return 1.0 - (1.0 - u) ** 3 + 0.15 * math.sin(u * math.pi)


def frame_window(frame: int, start: float, dur: float) -> float:
    """Compute normalized ``[0.0, 1.0]`` progress inside a frame window."""
    return clamp01((frame - start) / max(1.0, float(dur)))


def fade(frame: int, fi_s: float, fi_d: float, fo_s: Optional[float] = None, fo_d: float = 0.0) -> float:
    """Smooth fade-in / optional fade-out envelope over frame range."""
    if frame < fi_s:
        return 0.0
    if frame < fi_s + fi_d:
        return ease_out((frame - fi_s) / max(1.0, float(fi_d)))
    if fo_s is None or frame < fo_s:
        return 1.0
    if frame < fo_s + fo_d:
        return 1.0 - ease_out((frame - fo_s) / max(1.0, float(fo_d)))
    return 0.0


def typewriter(frame: int, start: float, total_chars: int, fps: int = 30, cps: float = 28.0) -> int:
    """Return revealed character count at ``frame`` starting at ``start``."""
    if frame < start:
        return 0
    return min(total_chars, int(((frame - start) / float(fps)) * cps))


def draw_room_bg(scene: Any, surface: Any, width: int, height: int, warm_tint: float = 0.0) -> None:
    """Render standardized Gridnum studio floor, baseboard trim, and wall backdrop."""
    del warm_tint
    floor_y = int(height * 0.85)
    surface.fill(COLOR_BG_SURFACE)
    surface.draw_rect(Rect(0, floor_y, width, height - floor_y), color=COLOR_BG_DARK)
    line_w = max(1, int(3 * scene.scale))
    trim_h = int(10 * scene.scale)
    surface.draw_line(COLOR_BORDER, (0, floor_y), (width, floor_y), line_w)
    surface.draw_rect(Rect(0, floor_y - trim_h, width, trim_h), color=COLOR_BG_CARD)


def draw_luminous_path(
    canvas: skia.Canvas,
    path: skia.Path,
    color: Tuple[int, int, int],
    base_width: float,
    alpha: float = 1.0,
    scale: float = 1.0,
    path_effect: Optional[skia.PathEffect] = None,
) -> None:
    """Render 4-tier luminous vector synthesis (Bloom -> Aura -> Core -> Centerline) along ``path``."""
    alpha_f = clamp01(alpha)
    if alpha_f <= 0.002:
        return
    spec = get_luminous_spec(color=color, scale=scale, base_width=base_width)
    tier_alphas = {"bloom": 0.22, "aura": 0.48, "core": 0.96, "centerline": 0.90}
    for tier_name in ("bloom", "aura", "core", "centerline"):
        cfg = spec[tier_name]
        tier_rgb = COLOR_TEXT_HERO if tier_name == "centerline" else color
        paint = skia.Paint(
            Color=skia.ColorSetARGB(int(255 * tier_alphas[tier_name] * alpha_f), *tier_rgb[:3]),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=float(cfg["width"]),
            StrokeCap=skia.Paint.kRound_Cap,
            StrokeJoin=skia.Paint.kRound_Join,
            AntiAlias=True,
        )
        if cfg["blur"] > 0.0:
            paint.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(cfg["blur"])))
        if path_effect is not None:
            paint.setPathEffect(path_effect)
        canvas.drawPath(path, paint)


def draw_scaled_surface(
    canvas: skia.Canvas,
    surf: Any,
    center_x: float,
    center_y: float,
    zoom: float,
    alpha: float = 1.0,
) -> None:
    """Blit ``surf`` centered at ``(center_x, center_y)`` scaled by ``zoom`` with opacity ``alpha``."""
    sw, sh = surf.get_width(), surf.get_height()
    if int(sw * zoom) <= 0 or int(sh * zoom) <= 0 or alpha <= 0.002:
        return
    canvas.save()
    canvas.translate(float(center_x), float(center_y))
    canvas.scale(float(zoom), float(zoom))
    paint = skia.Paint(Alpha=int(clamp01(alpha) * 255)) if alpha < 1.0 else None
    canvas.drawImage(surf.image, -sw * 0.5, -sh * 0.5, paint=paint)
    canvas.restore()


class StatelessParticle:
    """Stateless exponential-drag burst particle evaluated as a closed-form function of ``frame``."""

    __slots__ = ("birth_frame", "x0", "y0", "vx0", "vy0", "dec", "col", "scale", "drag")

    def __init__(
        self,
        birth_frame: int,
        x0: float,
        y0: float,
        col: Tuple[int, int, int],
        scale: float = 1.0,
        rng: Optional[random.Random] = None,
        drag: float = 0.985,
    ):
        """Seed deterministic burst trajectory anchored at ``birth_frame``."""
        r = rng or random
        ang = r.uniform(0.0, math.tau)
        spd = r.uniform(4.0 * scale, 24.0 * scale)
        self.birth_frame = int(birth_frame)
        self.x0 = float(x0)
        self.y0 = float(y0)
        self.vx0 = math.cos(ang) * spd
        self.vy0 = math.sin(ang) * spd
        self.dec = r.uniform(0.012, 0.028)
        self.col = col
        self.scale = float(scale)
        self.drag = float(drag)

    def draw(self, surface: Any, frame: int) -> None:
        """Render particle state strictly as a pure function of ``frame``."""
        dt = frame - self.birth_frame
        if dt < 0:
            return
        life = 1.0 - self.dec * dt
        if life <= 0.0:
            return
        # Geometric sum x0 + v0 * (1 - drag^dt) / (1 - drag) matching iterative drag step
        disp_factor = (1.0 - (self.drag ** dt)) / (1.0 - self.drag) if dt > 0 else 0.0
        px = int(self.x0 + self.vx0 * disp_factor)
        py = int(self.y0 + self.vy0 * disp_factor)
        radius = max(1, int(3.5 * self.scale * life))
        surface.draw_circle((*self.col[:3], int(clamp01(life) * 255)), (px, py), radius)


class StatelessBinaryStream:
    """Stateless vertical binary digit rain stream evaluated deterministically for any ``frame``."""

    __slots__ = ("x0", "y0", "z", "scale", "length", "base_speed", "seed")

    def __init__(self, x0: float, y0: float, z: float, scale: float = 1.0, seed: int = 0, rng: Optional[random.Random] = None):
        """Initialize deterministic rain column trajectory parameters."""
        r = rng or random
        self.x0 = float(x0)
        self.y0 = float(y0)
        self.z = float(z)
        self.scale = float(scale)
        self.length = r.randint(14, 32)
        self.base_speed = r.uniform(14.0, 30.0) * scale / self.z
        self.seed = int(seed)

    def draw(
        self,
        surface: Any,
        fonts: dict,
        frame: int,
        alpha_norm: float,
        slow_start_frame: int,
        slow_end_frame: int,
        consolidate_t: float,
        cx: float,
        cy: float,
        wrap_h: float,
        emerald_rgb: Tuple[int, int, int],
        hero_rgb: Tuple[int, int, int],
    ) -> None:
        """Render column glyphs at pure closed-form coordinates for ``frame``."""
        if alpha_norm <= 0.0:
            return
        # Closed-form distance integral: full speed before slow_start, easing down smoothly during slowdown
        if frame <= slow_start_frame:
            travel = self.base_speed * max(0, frame)
        else:
            dt_slow = min(frame, slow_end_frame) - slow_start_frame
            u_slow = clamp01(dt_slow / max(1, slow_end_frame - slow_start_frame))
            avg_slow = 1.0 - 0.95 * (u_slow ** 3) * 0.25
            travel = self.base_speed * (slow_start_frame + dt_slow * avg_slow + max(0, frame - slow_end_frame) * 0.05)

        margin = 200.0 * self.scale
        span = wrap_h + margin * 1.5
        wrapped_y = ((self.y0 + travel + margin * 0.5) % span) - margin * 0.5
        cur_x = lerp(self.x0, cx, consolidate_t)
        cur_y = lerp(wrapped_y, cy, consolidate_t)

        font, font_spacing = fonts[self.z]
        tick = frame // 4
        for i in range(self.length):
            ch_alpha = max(0, int(255.0 * alpha_norm * (1.0 - i / self.length)))
            if ch_alpha <= 5:
                continue
            ch = "1" if ((self.seed * 131 + i * 37 + tick * 17) & 1) else "0"
            if i == 0:
                color = hero_rgb
            else:
                decay = max(0.2, 1.0 - i * 0.055)
                color = (int(emerald_rgb[0] * decay), int(emerald_rgb[1] * decay), int(emerald_rgb[2] * decay))
            surface.draw_text(ch, (int(cur_x), int(cur_y - i * font_spacing)), font=font, color=(*color[:3], ch_alpha))
