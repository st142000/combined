"""
Google Skia UI — Popups, Definition Boxes, Comparison Cards & Callout Tags.
"""

import math
from typing import Tuple, Optional, List
import skia

from engine.core.surface import Surface, _parse_color
from engine.ui.cards import render_sdf_card, resolve_ui_pos
from engine.utils.opts import extract_opts
from ._popups_boxes import (
    draw_center_popup,
    draw_definition_box,
    draw_titled_popup,
)


def _draw_comparison_dividers_and_vs(
    canvas: skia.Canvas,
    glow_pad: int,
    card_w: float,
    card_h: float,
    header_h: float,
    accent_color: Tuple[int, int, int],
    alpha: int,
    sc: float,
    font_vs,
) -> Tuple[float, float]:
    """Internal helper to draw comparison dividers and vs."""
    cx = glow_pad + card_w * 0.5
    div_y = glow_pad + header_h
    h_p = skia.Paint(Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, sc), AntiAlias=True)
    h_p.setShader(skia.GradientShader.MakeLinear(
        [skia.Point(glow_pad + 40.0 * sc, div_y), skia.Point(glow_pad + card_w - 40.0 * sc, div_y)],
        [skia.ColorSetARGB(0, *accent_color), skia.ColorSetARGB(int(alpha * 0.5), *accent_color), skia.ColorSetARGB(0, *accent_color)],
        [0.0, 0.5, 1.0],
    ))
    canvas.drawLine(glow_pad + 40.0 * sc, div_y, glow_pad + card_w - 40.0 * sc, div_y, h_p)

    v_y1, v_y2 = div_y + 15.0 * sc, glow_pad + card_h - 20.0 * sc
    v_p = skia.Paint(Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, sc), AntiAlias=True)
    v_p.setShader(skia.GradientShader.MakeLinear(
        [skia.Point(cx, v_y1), skia.Point(cx, v_y2)],
        [skia.ColorSetARGB(int(alpha * 0.4), *accent_color), skia.ColorSetARGB(int(alpha * 0.2), *accent_color), skia.ColorSetARGB(0, *accent_color)],
        [0.0, 0.7, 1.0],
    ))
    canvas.drawLine(cx, v_y1, cx, v_y2, v_p)

    vs_y, vs_w, vs_h, vs_r, vs_bw = v_y1 + 18.0 * sc, 36.0 * sc, 24.0 * sc, 12.0 * sc, max(1.5, 1.8 * sc)
    vs_rect = skia.Rect.MakeXYWH(cx - vs_w * 0.5, vs_y - vs_h * 0.5, vs_w, vs_h)
    canvas.drawRRect(skia.RRect.MakeRectXY(vs_rect, vs_r, vs_r), skia.Paint(Color=skia.ColorSetARGB(alpha, 20, 26, 40), Style=skia.Paint.kFill_Style, AntiAlias=True))
    canvas.drawRRect(
        skia.RRect.MakeRectXY(vs_rect.makeInset(vs_bw * 0.5, vs_bw * 0.5), max(0.0, vs_r - vs_bw * 0.5), max(0.0, vs_r - vs_bw * 0.5)),
        skia.Paint(Color=skia.ColorSetARGB(int(alpha * 0.6), *accent_color), Style=skia.Paint.kStroke_Style, StrokeWidth=vs_bw, AntiAlias=True),
    )
    font_vs.draw_to_canvas(canvas, "VS", (cx, vs_y), color=(180, 200, 225), anchor="center")
    return cx, div_y


def _draw_comparison_column(
    canvas: skia.Canvas,
    col_x: float,
    col_head_y: float,
    col_title: str,
    items: List[str],
    col_color: Tuple[int, int, int],
    sc: float,
    line_h: float,
    fonts: tuple,
) -> None:
    """Internal helper to draw comparison column."""
    font_col_header, font_body = fonts
    pill_h, pill_r, head_bw = 34.0 * sc, 8.0 * sc, max(1.5, 1.8 * sc)
    hw = font_col_header.measure(col_title.upper())[0] + 32.0 * sc
    h_rect = skia.Rect.MakeXYWH(col_x, col_head_y, hw, pill_h)
    canvas.drawRRect(skia.RRect.MakeRectXY(h_rect, pill_r, pill_r), skia.Paint(Color=skia.ColorSetARGB(30, *col_color), AntiAlias=True))
    canvas.drawRRect(
        skia.RRect.MakeRectXY(h_rect.makeInset(head_bw * 0.5, head_bw * 0.5), max(0.0, pill_r - head_bw * 0.5), max(0.0, pill_r - head_bw * 0.5)),
        skia.Paint(Color=skia.ColorSetARGB(140, *col_color), Style=skia.Paint.kStroke_Style, StrokeWidth=head_bw, AntiAlias=True),
    )
    font_col_header.draw_to_canvas(canvas, col_title.upper(), (col_x + hw * 0.5, col_head_y + pill_h * 0.5), color=col_color, anchor="center")

    bullet_r, bullet_dx, bullet_text_dx, bullet_dy = max(2.0, 3.5 * sc), 8.0 * sc, 24.0 * sc, 10.0 * sc
    item_y = col_head_y + 50.0 * sc
    for item in items:
        canvas.drawCircle(col_x + bullet_dx, item_y + bullet_dy, bullet_r, skia.Paint(Color=_parse_color(col_color), AntiAlias=True))
        font_body.draw_to_canvas(canvas, item, (col_x + bullet_text_dx, item_y + bullet_dy), color=(225, 235, 245), anchor="midleft")
        item_y += line_h


_COMPARISON_CARD_DEFAULTS = {
    "width": 1100,
    "scale": None,
    "alpha": 255,
    "left_color": (0, 215, 255),
    "right_color": (255, 95, 140),
    "accent_color": (140, 160, 200),
    "font_size": 22,
}


def draw_comparison_card(
    scene,
    title: str,
    left_title: str,
    left_items: List[str],
    right_title: str,
    right_items: List[str],
    pos: Optional[Tuple[int, int]] = None,
    **opts,
) -> Optional[Surface]:
    """Renders a studio-grade side-by-side comparative analysis card (A vs B)."""
    cfg = extract_opts(opts, _COMPARISON_CARD_DEFAULTS, "draw_comparison_card")
    a = max(0, min(255, int(cfg["alpha"])))
    if a < 2:
        return None
    sc = float(cfg["scale"] if cfg["scale"] is not None else getattr(scene, "scale", 1.0))

    card_w = max(200.0, float(cfg["width"] * sc))
    font_size = cfg["font_size"]
    font_title = scene._load_font("Oswald-Bold.ttf", max(10, int(round(28 * sc))))
    font_col_header = scene._load_font("Inter_24pt-Bold.ttf", max(8, int(round(20 * sc))))
    font_body = scene._load_font("Inter_24pt-Medium.ttf", max(8, int(round(font_size * sc))))
    font_vs = scene._load_font("Oswald-Bold.ttf", max(7, int(round(14 * sc))))

    line_h = max(12.0, float(font_size * 1.55 * sc))
    header_h = 70.0 * sc
    card_h = header_h + (max(len(left_items), len(right_items), 1) * line_h + 30.0 * sc) + 50.0 * sc
    glow_pad = max(8, int(round(28 * sc)))
    accent_color = cfg["accent_color"]
    card = render_sdf_card(
        width=card_w, height=card_h, corner_radius=20.0 * sc,
        bg_color=(12, 17, 26, int(255 * 0.90)), border_color=(*accent_color[:3], int(255 * 0.50)),
        border_width=max(1.0, 1.5 * sc), glow_pad=glow_pad, glow_color=accent_color[:3],
        glow_alpha=0.25, glow_width=16.0 * sc, sheen_factor=0.0, top_rim=False,
    )
    cx, div_y = _draw_comparison_dividers_and_vs(card.canvas, glow_pad, card_w, card_h, header_h, accent_color, 255, sc, font_vs)
    title_y = glow_pad + 26.0 * sc
    font_title.draw_to_canvas(card.canvas, title.upper(), (cx, title_y), color=(0, 0, 0, 140), anchor="midtop")
    font_title.draw_to_canvas(card.canvas, title.upper(), (cx, title_y - max(1.0, sc)), color=(245, 250, 255), anchor="midtop")

    col_head_y = div_y + 20.0 * sc
    _draw_comparison_column(card.canvas, glow_pad + 40.0 * sc, col_head_y, left_title, left_items, cfg["left_color"], sc, line_h, (font_col_header, font_body))
    _draw_comparison_column(card.canvas, cx + 30.0 * sc, col_head_y, right_title, right_items, cfg["right_color"], sc, line_h, (font_col_header, font_body))

    target_x, target_y = resolve_ui_pos(scene, pos, sc, ((scene.screen.get_width() - card_w) * 0.5, (scene.screen.get_height() - card_h) * 0.5))
    if a < 255:
        card.set_alpha(a)
    scene.screen.blit(card, (target_x - glow_pad, target_y - glow_pad))
    return card


def draw_annotation_tag(
    scene,
    text: str,
    target_pos: Tuple[float, float],
    tag_pos: Tuple[float, float],
    subtitle: Optional[str] = None,
    scale: Optional[float] = None,
    alpha: int = 255,
    color: Tuple[int, int, int] = (0, 220, 255),
    font_size: int = 20,
    pointer_dot: bool = True,
) -> None:
    """Renders a floating annotation tag connected to `target_pos` via a leader line and glowing dot."""
    a = max(0, min(255, int(alpha)))
    if a < 2:
        return
    sc = float(scale if scale is not None else getattr(scene, "scale", 1.0))
    tx, ty = resolve_ui_pos(scene, target_pos, sc)
    gx, gy = resolve_ui_pos(scene, tag_pos, sc)

    font_main = scene._load_font("Inter_24pt-Bold.ttf", int(font_size * sc))
    font_sub = scene._load_font("FiraCode-Medium.ttf", int(max(12, font_size - 4) * sc))
    pad_h, pad_v = int(18 * sc), int(12 * sc)
    tag_w = int(math.ceil(max(font_main.measure(text)[0], font_sub.measure(subtitle)[0] if subtitle else 0.0))) + pad_h * 2
    tag_h = int(font_size * (2.1 if subtitle else 1.3) * sc) + pad_v * 2

    canvas = scene.screen.canvas
    conn_x = gx if tx < gx else (gx + tag_w if tx > gx + tag_w else gx + tag_w * 0.5)
    conn_y = gy if ty < gy else (gy + tag_h if ty > gy + tag_h else gy + tag_h * 0.5)
    canvas.drawLine(tx, ty, conn_x, conn_y, skia.Paint(
        Color=_parse_color(color, (a / 255.0) * 0.7), Style=skia.Paint.kStroke_Style,
        StrokeWidth=max(1.0, 1.5 * sc), AntiAlias=True,
    ))
    if pointer_dot:
        dot_r = max(3.0, 4.5 * sc)
        scene.screen.draw_glow_circle(center=(tx, ty), radius=dot_r, color=color, glow_radius=dot_r * 2.8, alpha=a / 255.0, white_core=True, white_core_radius=max(1.5, dot_r * 0.38))

    tag_rect, tag_rad, tag_bw = skia.Rect.MakeXYWH(gx, gy, float(tag_w), float(tag_h)), float(10.0 * sc), max(1.8, 2.0 * sc)
    canvas.drawRRect(skia.RRect.MakeRectXY(tag_rect, tag_rad, tag_rad), skia.Paint(Color=skia.ColorSetARGB(int(a * 0.92), 14, 20, 32), Style=skia.Paint.kFill_Style, AntiAlias=True))
    canvas.drawRRect(
        skia.RRect.MakeRectXY(tag_rect.makeInset(tag_bw * 0.5, tag_bw * 0.5), max(0.0, tag_rad - tag_bw * 0.5), max(0.0, tag_rad - tag_bw * 0.5)),
        skia.Paint(Color=_parse_color(color, a / 255.0), Style=skia.Paint.kStroke_Style, StrokeWidth=tag_bw, AntiAlias=True),
    )

    txt_x = gx + pad_h
    if subtitle:
        font_main.draw_to_canvas(canvas, text, (txt_x, gy + pad_v + (tag_h - pad_v * 2) * 0.32), color=(255, 255, 255), alpha=a / 255.0, anchor="midleft")
        font_sub.draw_to_canvas(canvas, subtitle, (txt_x, gy + pad_v + (tag_h - pad_v * 2) * 0.75), color=(160, 185, 215), alpha=a / 255.0, anchor="midleft")
    else:
        font_main.draw_to_canvas(canvas, text, (txt_x, gy + tag_h * 0.5), color=(255, 255, 255), alpha=a / 255.0, anchor="midleft")


__all__ = [
    "draw_annotation_tag",
    "draw_center_popup",
    "draw_comparison_card",
    "draw_definition_box",
    "draw_titled_popup",
]
