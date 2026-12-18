"""
Google Skia Graphics Engine — High-Level AI Marketing Graphic Factory.
Synthesizes high-CTR YouTube thumbnails, banners, and social assets from simple prompts.
"""

from __future__ import annotations

from typing import Optional, Tuple
from engine.core.design_intelligence import get_palette
from engine.core.font import get_font
from engine.graphics.canvas import GraphicCanvas
from engine.ui import CodeBlock

__all__ = ["create_marketing_graphic"]


def _add_terminal_and_stat_panels(
    canvas: GraphicCanvas,
    accent: tuple,
    mac_rect: Tuple[float, float, float, float],
    stat_pos: Tuple[float, float],
    stat_size: Tuple[float, float],
    code_snippet: Optional[str],
    stat_val: Optional[str],
    stat_lbl: Optional[str],
) -> None:
    """Populates code preview window and KPI metric card at computed responsive bounds."""
    code_text = code_snippet or (
        "# High-Performance Engine\nfrom engine import compile_spec\n\n"
        "asset = compile_spec(spec_data)\nprint(f'[+] Ready: {asset}')"
    )
    code_w = max(240, int(mac_rect[2] - 20))
    code_surf = CodeBlock(code=code_text, lang="python", window_chrome=False, width=code_w).render_surface()
    canvas.add_macos_window(rect=mac_rect, title="synthesis — zsh", content_surface=code_surf, dark_mode=True)
    canvas.add_stat_card(
        pos=stat_pos, value=stat_val or "< 150ms", label=stat_lbl or "Compile Latency",
        delta="10x Faster Than Browser Renders", width=stat_size[0], height=stat_size[1], accent_color=accent,
    )


def _measure_headline_bottom(canvas: GraphicCanvas, title: str, subtitle: Optional[str], y: float, size: int, sub_size: int) -> float:
    """Computes the exact vertical bottom coordinate after headline and subtitle."""
    _, title_h = get_font(canvas.font, size=size, bold=True).text_size(title)
    bottom = y + title_h
    if subtitle:
        sub_y = bottom + max(8.0, size * 0.22)
        _, sub_h = get_font(canvas.font, size=sub_size, bold=False).text_size(subtitle)
        bottom = sub_y + sub_h
    return bottom


def create_marketing_graphic(
    headline: str,
    subtitle: Optional[str] = None,
    badge: str = "ENGINE 2026",
    preset: str = "youtube_thumbnail",
    theme: str = "midnight",
    code_snippet: Optional[str] = None,
    stat_val: Optional[str] = None,
    stat_lbl: Optional[str] = None,
) -> GraphicCanvas:
    """Synthesizes an agency-grade marketing graphic configured from ``preset`` and ``theme``."""
    pal = get_palette(theme)
    canvas = GraphicCanvas(preset=preset)
    w, h = float(canvas.width), float(canvas.height)
    aspect = w / max(1.0, h)

    canvas.set_gradient_background(
        color_top=pal.bg,
        color_bottom=(max(0, pal.bg[0] - 7), max(0, pal.bg[1] - 8), max(0, pal.bg[2] - 11)),
        direction="diagonal",
    )
    grid_step = max(32, int(round(min(w, h) * 0.055)))
    canvas.draw_blueprint_grid(micro_step=grid_step, major_step=grid_step * 4, alpha=0.25)
    canvas.draw_radial_glow(
        center=(w * 0.75, h * 0.5),
        radius=max(60, int(h * 0.7)), color=pal.accent, alpha=0.28,
    )

    clean_head = headline.strip().upper()
    sub_text = subtitle or "Autonomous Multi-Deliverable Synthesis"
    badge_text = badge.upper()

    if aspect >= 2.2:
        # Wide banner layout (e.g. LinkedIn banner 1584x396, Twitter header 1500x500)
        mx, my = max(44.0, w * 0.045), max(28.0, h * 0.10)
        gap = max(24.0, w * 0.025)
        left_w = w * 0.42
        b_size = max(14, int(round(h * 0.042)))
        b_rect = canvas.add_badge(text=badge_text, pos=(mx, my), font_size=b_size, text_color=pal.accent, border_color=pal.accent, padding=(12, 6))
        head_y = b_rect.y + b_rect.h + max(12.0, h * 0.04)
        head_size = max(26, int(round(h * (0.105 if len(clean_head) < 25 else 0.082))))
        sub_size = max(15, int(round(h * 0.044)))
        canvas.add_headline(
            title=clean_head, subtitle=sub_text, pos=(mx, head_y),
            size=head_size, subtitle_size=sub_size,
            color=pal.text_primary, subtitle_color=pal.text_muted,
        )
        rx = mx + left_w + gap
        rw = max(280.0, w - rx - mx)
        panel_h = min(h - 2.0 * my, max(160.0, h * 0.78))
        panel_y = (h - panel_h) * 0.5
        mac_w = rw * 0.56
        stat_w = max(240.0, rw - mac_w - 20.0)
        stat_h = min(panel_h, 170.0)
        _add_terminal_and_stat_panels(
            canvas, pal.accent,
            mac_rect=(rx, panel_y, mac_w, panel_h),
            stat_pos=(rx + mac_w + 20.0, panel_y + (panel_h - stat_h) * 0.5),
            stat_size=(stat_w, stat_h),
            code_snippet=code_snippet, stat_val=stat_val, stat_lbl=stat_lbl,
        )
    elif h >= w:
        # Portrait / Square stacked layout (e.g. 1080x1080, 1080x1350, 1080x1920)
        mx = w * 0.075
        my = max(56.0, h * 0.06)
        inner_w = w - 2.0 * mx
        s = w / 1080.0
        b_rect = canvas.add_badge(text=badge_text, pos=(mx, my), font_size=max(18, int(round(22 * s))), text_color=pal.accent, border_color=pal.accent)
        head_y = b_rect.y + b_rect.h + max(20.0, 26.0 * s)
        head_size = max(36, int(round((54 if len(clean_head) < 22 else 44) * s)))
        sub_size = max(20, int(round(24 * s)))
        canvas.add_headline(
            title=clean_head, subtitle=sub_text, pos=(mx, head_y),
            size=head_size, subtitle_size=sub_size,
            color=pal.text_primary, subtitle_color=pal.text_muted,
        )
        head_bottom = _measure_headline_bottom(canvas, clean_head, sub_text, head_y, head_size, sub_size)
        panels_y = head_bottom + max(32.0, h * 0.035)
        gap = max(20.0, h * 0.025)
        avail_h = max(280.0, h - panels_y - my)
        stat_h = min(175.0, max(145.0, avail_h * 0.30))
        mac_h = max(140.0, avail_h - stat_h - gap)
        _add_terminal_and_stat_panels(
            canvas, pal.accent,
            mac_rect=(mx, panels_y, inner_w, mac_h),
            stat_pos=(mx, panels_y + mac_h + gap),
            stat_size=(min(480.0, inner_w), stat_h),
            code_snippet=code_snippet, stat_val=stat_val, stat_lbl=stat_lbl,
        )
    else:
        # Standard landscape (e.g. 1280x720, 1920x1080, 2560x1440, 3840x2160)
        sx, sy = w / 1280.0, h / 720.0
        s = min(sx, sy)
        mx, my = round(80 * sx), round(64 * sy)
        inner_w = w - 2.0 * mx
        b_size = max(18, int(round(22 * s)))
        b_pad = (max(12, int(round(16 * s))), max(6, int(round(8 * s))))
        b_rect = canvas.add_badge(text=badge_text, pos=(mx, my), font_size=b_size, text_color=pal.accent, border_color=pal.accent, padding=b_pad)
        head_y = b_rect.y + b_rect.h + round(24 * sy)
        head_size = max(36, int(round((56 if len(clean_head) < 25 else 44) * s)))
        sub_size = max(18, int(round(24 * s)))
        canvas.add_headline(
            title=clean_head, subtitle=sub_text, pos=(mx, head_y),
            size=head_size, subtitle_size=sub_size,
            color=pal.text_primary, subtitle_color=pal.text_muted,
        )
        head_bottom = _measure_headline_bottom(canvas, clean_head, sub_text, head_y, head_size, sub_size)
        panels_y = max(round(h * 0.46), head_bottom + round(36 * sy))
        panel_h = max(180.0, h - panels_y - my)
        gap = round(32 * sx)
        mac_w = round(inner_w * 0.56)
        stat_w = max(260.0, inner_w - mac_w - gap)
        stat_h = min(panel_h, max(165.0, round(190 * sy)))
        _add_terminal_and_stat_panels(
            canvas, pal.accent,
            mac_rect=(mx, panels_y, mac_w, panel_h),
            stat_pos=(mx + mac_w + gap, panels_y),
            stat_size=(stat_w, stat_h),
            code_snippet=code_snippet, stat_val=stat_val, stat_lbl=stat_lbl,
        )
    return canvas
