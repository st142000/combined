"""
Google Skia High-Impact Graphic & Visual Asset Canvas.
Dedicated studio builder for thumbnails, social cards, infographics, and 4K banners.
"""

import math
import os
from typing import Any, Dict, List, Optional, Tuple, Union
import skia

from engine.core.font import get_font
from engine.core.rect import Rect
from engine.core.surface import Surface, _parse_color
from engine.graphics.elements import draw_curved_arrow, draw_emphasis_ring, draw_stat_card, draw_versus_badge
from engine.graphics.mockups import draw_browser_window, draw_laptop_mockup, draw_macos_window, draw_phone_mockup
from engine.graphics.presets import GRAPHIC_PRESETS
from engine.typesetting.formula import Formula
from ._canvas_journalism import _GraphicCanvasJournalismMixin
from ._canvas_lighting import _GraphicCanvasLightingMixin, _to_rgb_tuple

__all__ = ["GraphicCanvas"]


def _surface_shade(base_col: Any, delta: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """Returns a subtly lifted surface tint on dark backgrounds or shaded surface on light backgrounds."""
    r, g, b = _to_rgb_tuple(base_col, (12, 18, 32))
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    sign = -1 if lum >= 128.0 else 1
    return (
        max(0, min(255, int(r + sign * delta[0]))),
        max(0, min(255, int(g + sign * delta[1]))),
        max(0, min(255, int(b + sign * delta[2]))),
    )


class GraphicCanvas(_GraphicCanvasLightingMixin, _GraphicCanvasJournalismMixin):
    """Dedicated high-resolution static canvas builder for marketing visuals and infographics."""

    def __init__(
        self,
        preset: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        bg_color: Any = (12, 18, 32),
        client_palette: Optional[Dict[str, Any]] = None,
        font: str = "Inter",
    ):
        """Initializes surface size from ``preset`` or explicit bounds and ingests optional palette."""
        if preset is not None:
            preset_key = str(preset).strip().lower()
            if preset_key not in GRAPHIC_PRESETS:
                raise ValueError(f"Unknown graphic preset {preset!r}. Valid presets: {', '.join(sorted(GRAPHIC_PRESETS))}")
            self.width, self.height = GRAPHIC_PRESETS[preset_key]
            self.preset_name = preset_key
        else:
            self.width, self.height = width or 1920, height or 1080
            self.preset_name = "custom"
        self.font = font

        if client_palette:
            self.bg_color = _to_rgb_tuple(client_palette.get("BG_DEEP", client_palette.get("BG", bg_color)), (12, 18, 32))
            self.accent_color = _to_rgb_tuple(client_palette.get("ACCENT", client_palette.get("CYAN", client_palette.get("GOLD", (0, 229, 255)))), (0, 229, 255))
            self.text_color = _to_rgb_tuple(client_palette.get("TEXT_MAIN", client_palette.get("WHITE", (248, 250, 255))), (248, 250, 255))
            self.muted_color = _to_rgb_tuple(client_palette.get("MUTED", (145, 185, 230)), (145, 185, 230))
        else:
            self.bg_color = _to_rgb_tuple(bg_color, (12, 18, 32))
            self.accent_color = (0, 229, 255)
            self.text_color = (248, 250, 255)
            self.muted_color = (145, 185, 230)

        self.surface = Surface(self.width, self.height, transparent=False)
        self.canvas = self.surface.canvas
        self.clear()

    def clear(self) -> None:
        """Clears canvas with current background color."""
        self.surface.clear(self.bg_color)

    def add_split_screen(
        self,
        divider_x: float,
        angle_deg: float = 12.0,
        left_color: Optional[Tuple[int, int, int]] = None,
        right_color: Optional[Tuple[int, int, int]] = None,
        line_color: Tuple[int, int, int] = (255, 255, 255),
        line_width: float = 3.0,
    ) -> "GraphicCanvas":
        """Creates an angled split-screen background for comparison compositions."""
        eff_angle = max(-85.0, min(85.0, float(angle_deg)))
        offset_y = (self.height / 2.0) * math.tan(math.radians(eff_angle))
        top_x, bot_x = divider_x + offset_y, divider_x - offset_y
        if right_color:
            p_right = skia.Path()
            p_right.moveTo(top_x, 0.0)
            p_right.lineTo(float(self.width), 0.0)
            p_right.lineTo(float(self.width), float(self.height))
            p_right.lineTo(bot_x, float(self.height))
            p_right.close()
            self.canvas.drawPath(p_right, skia.Paint(Color=_parse_color(right_color, 1.0), AntiAlias=True))
        if left_color:
            p_left = skia.Path()
            p_left.moveTo(0.0, 0.0)
            p_left.lineTo(top_x, 0.0)
            p_left.lineTo(bot_x, float(self.height))
            p_left.lineTo(0.0, float(self.height))
            p_left.close()
            self.canvas.drawPath(p_left, skia.Paint(Color=_parse_color(left_color, 1.0), AntiAlias=True))
        if line_width > 0:
            self.canvas.drawLine(top_x, 0.0, bot_x, float(self.height), skia.Paint(Color=_parse_color(line_color, 0.85), Style=skia.Paint.kStroke_Style, StrokeWidth=line_width, AntiAlias=True))
        return self

    def add_badge(
        self,
        text: str,
        pos: Tuple[float, float],
        font_size: int = 20,
        text_color: Optional[Tuple[int, int, int]] = None,
        bg_color: Optional[Tuple[int, int, int]] = None,
        border_color: Optional[Tuple[int, int, int]] = None,
        border_width: float = 1.5,
        radius: float = 6.0,
        padding: Tuple[int, int] = (16, 8),
    ) -> Rect:
        """Draws a crisp pill / category badge sticker."""
        t_col = _to_rgb_tuple(text_color, self.accent_color) if text_color is not None else self.accent_color
        b_col = _to_rgb_tuple(border_color, self.accent_color) if border_color is not None else self.accent_color
        bg = _to_rgb_tuple(bg_color) if bg_color is not None else _surface_shade(self.bg_color, (16, 20, 32))
        font = get_font(self.font, size=font_size, bold=True)
        tw, th = font.text_size(text)
        bx, by, bw, bh = float(pos[0]), float(pos[1]), tw + padding[0] * 2, th + padding[1] * 2
        self.canvas.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(bx, by, bw, bh), radius, radius), skia.Paint(Color=_parse_color(bg, 0.9), Style=skia.Paint.kFill_Style, AntiAlias=True))
        if border_width > 0:
            bw_f = float(border_width)
            inset_box = skia.Rect.MakeXYWH(bx, by, bw, bh).makeInset(bw_f * 0.5, bw_f * 0.5)
            inset_r = max(0.0, float(radius) - bw_f * 0.5)
            self.canvas.drawRRect(skia.RRect.MakeRectXY(inset_box, inset_r, inset_r), skia.Paint(Color=_parse_color(b_col, 0.85), Style=skia.Paint.kStroke_Style, StrokeWidth=bw_f, AntiAlias=True))
        font.draw_to_canvas(self.canvas, text, pos=(bx + padding[0], by + padding[1]), color=t_col, anchor="topleft")
        return Rect(bx, by, bw, bh)

    def add_headline(
        self,
        title: str,
        subtitle: Optional[str] = None,
        pos: Tuple[float, float] = (120, 300),
        size: int = 72,
        subtitle_size: int = 32,
        color: Optional[Tuple[int, int, int]] = None,
        subtitle_color: Optional[Tuple[int, int, int]] = None,
        align: str = "left",
        shadow: bool = True,
    ) -> "GraphicCanvas":
        """Renders high-contrast headline typography with optional backing shadow."""
        t_col = _to_rgb_tuple(color, self.text_color) if color is not None else self.text_color
        sub_col = _to_rgb_tuple(subtitle_color, self.muted_color) if subtitle_color is not None else self.muted_color
        font_title = get_font(self.font, size=size, bold=True)
        x, y = float(pos[0]), float(pos[1])
        _, title_h = font_title.text_size(title)
        if shadow:
            font_title.draw_to_canvas(self.canvas, title, pos=(x + 3, y + 4), color=(0, 0, 0), anchor="topleft", align=align, alpha=0.8)
        font_title.draw_to_canvas(self.canvas, title, pos=(x, y), color=t_col, anchor="topleft", align=align)
        if subtitle:
            font_sub = get_font(self.font, size=subtitle_size, bold=False)
            sub_y = y + title_h + max(8.0, size * 0.22)
            if shadow:
                font_sub.draw_to_canvas(self.canvas, subtitle, pos=(x + 2, sub_y + 2), color=(0, 0, 0), anchor="topleft", align=align, alpha=0.6)
            font_sub.draw_to_canvas(self.canvas, subtitle, pos=(x, sub_y), color=sub_col, anchor="topleft", align=align)
        return self

    def add_formula(
        self,
        expression: str,
        pos: Tuple[float, float],
        font_size: int = 56,
        color: Optional[Tuple[int, int, int]] = None,
        bloom_backing: bool = True,
    ) -> "GraphicCanvas":
        """Renders LaTeX / Typst mathematical equation with subtle bloom backing."""
        col = color or self.accent_color
        mf = Formula(expression, font_size=font_size, color=col)
        mf.x, mf.y, mf.centered = float(pos[0]), float(pos[1]), True
        if bloom_backing:
            mf_glow = Formula(expression, font_size=font_size, color=(0, 0, 0))
            mf_glow.x, mf_glow.y, mf_glow.centered = mf.x + 2, mf.y + 3, True
            mf_glow.draw(self.surface)
        mf.draw(self.surface)
        return self

    def add_card(
        self,
        rect: Union[Rect, Tuple[float, float, float, float]],
        title: str = "",
        body: str = "",
        accent_color: Optional[Tuple[int, int, int]] = None,
        bg_color: Optional[Tuple[int, int, int]] = None,
        radius: float = 12.0,
    ) -> Rect:
        """Draws a frosted glassmorphic card container."""
        rx, ry, rw, rh = float(rect[0]), float(rect[1]), max(0.0, float(rect[2])), max(0.0, float(rect[3]))
        accent = _to_rgb_tuple(accent_color, self.accent_color) if accent_color is not None else self.accent_color
        bg = _to_rgb_tuple(bg_color) if bg_color is not None else _surface_shade(self.bg_color, (12, 16, 28))
        card_rrect = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(rx, ry, rw, rh), radius, radius)
        self.canvas.drawRRect(card_rrect, skia.Paint(Color=_parse_color(bg, 0.88), Style=skia.Paint.kFill_Style, AntiAlias=True))
        inset_box = skia.Rect.MakeXYWH(rx, ry, rw, rh).makeInset(0.75, 0.75)
        inset_r = max(0.0, float(radius) - 0.75)
        self.canvas.drawRRect(skia.RRect.MakeRectXY(inset_box, inset_r, inset_r), skia.Paint(Color=_parse_color(accent, 0.5), Style=skia.Paint.kStroke_Style, StrokeWidth=1.5, AntiAlias=True))
        self.canvas.save()
        self.canvas.clipRRect(card_rrect, doAntiAlias=True)
        body_y = ry + 20.0
        if title:
            title_font = get_font(self.font, size=24, bold=True)
            _, th = title_font.text_size(title)
            title_font.draw_to_canvas(self.canvas, title, pos=(rx + 24, ry + 20), color=accent)
            body_y = ry + 20.0 + th + 10.0
        if body:
            get_font(self.font, size=18, bold=False).draw_to_canvas(self.canvas, body, pos=(rx + 24, body_y), color=self.text_color)
        self.canvas.restore()
        return Rect(rx, ry, rw, rh)

    def add_macos_window(self, rect: Union[Rect, Tuple[float, float, float, float]], title: str = "terminal — zsh", content_surface: Optional[Surface] = None, dark_mode: bool = True, radius: float = 12.0) -> Rect:
        """Embeds an authentic macOS application window with traffic light buttons."""
        return draw_macos_window(self.surface, rect, title=title, content_surface=content_surface, dark_mode=dark_mode, radius=radius)

    def add_browser_window(self, rect: Union[Rect, Tuple[float, float, float, float]], url: str = "https://antigravity.studio", content_surface: Optional[Surface] = None, dark_mode: bool = True, radius: float = 12.0) -> Rect:
        """Embeds a modern web browser mockup frame with URL bar."""
        return draw_browser_window(self.surface, rect, url=url, content_surface=content_surface, dark_mode=dark_mode, radius=radius)

    def add_phone_mockup(self, rect: Union[Rect, Tuple[float, float, float, float]], content_surface: Optional[Surface] = None, dark_mode: bool = True, radius: float = 48.0) -> Rect:
        """Embeds an iPhone-style smartphone frame with Dynamic Island."""
        return draw_phone_mockup(self.surface, rect, content_surface=content_surface, dark_mode=dark_mode, radius=radius)

    def add_laptop_mockup(self, rect: Union[Rect, Tuple[float, float, float, float]], content_surface: Optional[Surface] = None, dark_mode: bool = True) -> Rect:
        """Embeds a MacBook Pro style laptop frame."""
        return draw_laptop_mockup(self.surface, rect, content_surface=content_surface, dark_mode=dark_mode)

    def add_curved_arrow(self, start: Tuple[float, float], end: Tuple[float, float], control: Optional[Tuple[float, float]] = None, color: Optional[Tuple[int, int, int]] = None, width: float = 6.0, head_size: float = 24.0) -> "GraphicCanvas":
        """Draws a dynamic curved highlight arrow pointing to an element."""
        draw_curved_arrow(self.canvas, start, end, control=control, color=color or self.accent_color, width=width, head_size=head_size)
        return self

    def add_emphasis_ring(self, center: Tuple[float, float], radius: float, color: Optional[Tuple[int, int, int]] = None, stroke_width: float = 6.0) -> "GraphicCanvas":
        """Draws a curiosity/emphasis callout circle."""
        draw_emphasis_ring(self.canvas, center, radius, color=color or (255, 60, 60), stroke_width=stroke_width)
        return self

    def add_versus_badge(self, center: Tuple[float, float], text: str = "VS", radius: float = 44.0, accent_color: Optional[Tuple[int, int, int]] = None) -> Rect:
        """Draws a high-impact 'VS' comparison medallion."""
        return draw_versus_badge(
            self.canvas, center, text=text, radius=radius,
            accent_color=_to_rgb_tuple(accent_color, self.accent_color) if accent_color is not None else self.accent_color,
            bg_color=self.bg_color, font=self.font,
        )

    def add_stat_card(self, pos: Tuple[float, float], value: str, label: str, delta: Optional[str] = None, width: float = 280.0, height: float = 140.0, accent_color: Optional[Tuple[int, int, int]] = None) -> Rect:
        """Renders an executive/creator KPI card."""
        return draw_stat_card(
            self.canvas, pos, value=value, label=label, delta=delta, width=width, height=height,
            bg_color=_surface_shade(self.bg_color, (6, 8, 14)),
            accent_color=_to_rgb_tuple(accent_color, self.accent_color) if accent_color is not None else self.accent_color,
            font=self.font,
        )

    def add_stat_row(self, pos: Tuple[float, float], stats: List[Dict[str, str]], card_w: float = 260.0, card_h: float = 130.0, gap: float = 20.0) -> List[Rect]:
        """Renders a horizontal row of KPI cards side-by-side."""
        x, y = float(pos[0]), float(pos[1])
        return [
            self.add_stat_card(pos=(x + idx * (card_w + gap), y), value=s.get("value", ""), label=s.get("label", ""), delta=s.get("delta"), width=card_w, height=card_h)
            for idx, s in enumerate(stats)
        ]

    def add_image(self, image_source: Union[str, os.PathLike, Surface, skia.Image], rect: Union[Rect, Tuple[float, float, float, float]], radius: float = 8.0, shadow: bool = True) -> Rect:
        """Blits an image file, Surface, or ``skia.Image`` into ``rect``."""
        rx, ry, rw, rh = float(rect[0]), float(rect[1]), max(0.0, float(rect[2])), max(0.0, float(rect[3]))
        if isinstance(image_source, (str, os.PathLike)):
            img_path = os.fspath(image_source)
            if not os.path.exists(img_path):
                return Rect(rx, ry, rw, rh)
            try:
                sk_img = skia.Image.open(img_path)
            except (RuntimeError, OSError):
                return Rect(rx, ry, rw, rh)
            if sk_img is None:
                return Rect(rx, ry, rw, rh)
        elif isinstance(image_source, Surface):
            sk_img = image_source.surface.makeImageSnapshot()
        elif isinstance(image_source, skia.Image):
            sk_img = image_source
        else:
            return Rect(rx, ry, rw, rh)

        if rw <= 0.0 or rh <= 0.0:
            return Rect(rx, ry, rw, rh)

        dest_rect = skia.Rect.MakeXYWH(rx, ry, rw, rh)
        if shadow:
            p_shadow = skia.Paint(Color=skia.ColorSetARGB(110, 0, 0, 0), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 16.0), AntiAlias=True)
            self.canvas.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(rx + 2, ry + 8, rw, rh), radius, radius), p_shadow)
        self.canvas.save()
        self.canvas.clipRRect(skia.RRect.MakeRectXY(dest_rect, radius, radius), doAntiAlias=True)
        self.canvas.drawImageRect(sk_img, dest_rect, skia.SamplingOptions(skia.FilterMode.kLinear))
        self.canvas.restore()
        return Rect(rx, ry, rw, rh)

    def export(self, output_path: Union[str, os.PathLike], quality: int = 95) -> str:
        """Saves canvas to PNG, WEBP, or JPG image file."""
        out_path = os.fspath(output_path)
        parent_dir = os.path.dirname(os.path.abspath(out_path))
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        snap = self.surface.surface.makeImageSnapshot()
        ext = os.path.splitext(out_path)[1].lower()
        fmt = skia.EncodedImageFormat.kJPEG if ext in (".jpg", ".jpeg") else (skia.EncodedImageFormat.kWEBP if ext == ".webp" else skia.EncodedImageFormat.kPNG)
        clamped_q = max(1, min(100, int(quality)))
        encoded = snap.encodeToData(fmt, clamped_q if fmt != skia.EncodedImageFormat.kPNG else 100)
        if encoded is None:
            raise RuntimeError(f"Failed to encode graphic image for {out_path!r} (format={fmt})")
        img_bytes = bytes(encoded)
        with open(out_path, "wb") as f:
            f.write(img_bytes)
        print(f"[+] Graphic Asset exported: {out_path} ({self.width}x{self.height}, {len(img_bytes) / 1024.0:.1f} KB)")
        return out_path

    def save(self, output_path: Union[str, os.PathLike], quality: int = 95) -> str:
        """Alias for ``export()`` preserving a consistent ``.save()`` deliverable interface."""
        return self.export(output_path, quality=quality)
