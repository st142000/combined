"""
Google Skia UI — Dynamic Motion Boxes and Animated Checklists.
Provides fluid animated sliding boxes with directional transitions,
staggered animated checklists with glowing badges, and metric stat pills.
"""

import math
from typing import List, Tuple, Optional, Union

from engine.core.rect import Rect
from engine.core.surface import Surface
from engine.ui.cards import render_sdf_card, draw_badge, resolve_ui_pos
from engine.utils.opts import extract_opts


def _compute_window_alpha(frame: int, start_frame: int, end_frame: int) -> int:
    """Internal helper to compute window alpha."""
    if frame < start_frame or frame > end_frame + 18:
        return 0
    alpha = 255
    if frame < start_frame + 12:
        alpha = int(255 * ((frame - start_frame) / 12.0))
    elif frame > end_frame:
        alpha = int(255 * max(0, (end_frame + 18 - frame) / 18.0))
    return max(0, min(255, alpha))


def _compute_slide_offset(slide_direction: str, offset: float) -> Tuple[float, float]:
    """Internal helper to compute slide offset."""
    dirs = {
        "left": (offset, 0.0),
        "right": (-offset, 0.0),
        "up": (0.0, offset),
        "down": (0.0, -offset),
    }
    return dirs.get(slide_direction, (0.0, 0.0))


def _wrap_raw_lines(raw_lines: List[str], font_body, max_text_w: int) -> List[str]:
    """Internal helper to wrap raw lines."""
    final_lines: List[str] = []
    for line in raw_lines:
        if not line:
            final_lines.append("")
            continue
        cur_line = ""
        for word in str(line).split(" "):
            test_line = f"{cur_line} {word}" if cur_line else word
            if font_body.measure(test_line)[0] <= max_text_w:
                cur_line = test_line
            else:
                if cur_line:
                    final_lines.append(cur_line)
                cur_line = word
        if cur_line:
            final_lines.append(cur_line)
    return final_lines


def _draw_box_text(box_surf: Surface, font_body, final_lines: List[str], w: int, h: int, total_text_h: int, glow_pad: int, line_height: int, scale: float, text_color: Tuple[int, int, int]) -> None:
    """Internal helper to draw box text (optically centered for single-line and multiline boxes)."""
    card_center_x = glow_pad + w * 0.5
    shadow_d = max(1.0, 1.5 * scale)
    if len(final_lines) == 1 and final_lines[0]:
        cy = glow_pad + h * 0.5
        font_body.draw_to_canvas(box_surf.canvas, final_lines[0], (card_center_x + shadow_d, cy + shadow_d), color=(0, 0, 0, 180), anchor="center")
        font_body.draw_to_canvas(box_surf.canvas, final_lines[0], (card_center_x, cy), color=text_color, anchor="center")
        return
    current_y = glow_pad + (h - total_text_h) * 0.5
    for line in final_lines:
        if line:
            font_body.draw_to_canvas(box_surf.canvas, line, (card_center_x + shadow_d, current_y + shadow_d), color=(0, 0, 0, 180), anchor="midtop")
            font_body.draw_to_canvas(box_surf.canvas, line, (card_center_x, current_y), color=text_color, anchor="midtop")
        current_y += line_height


def _prepare_dynamic_box_lines(scene, text, font_name: str, font_size: int, line_spacing_factor: int, sc: float, box_w: Optional[int], pad_x: int, word_wrap: bool):
    """Internal helper to prepare dynamic box lines."""
    font_body = scene._load_font(font_name, max(4, int(font_size * sc)))
    line_spacing = int(line_spacing_factor * sc)
    font_h = font_body.get_height()
    raw_lines = text.split("\n") if isinstance(text, str) else list(text)
    final_lines = _wrap_raw_lines(raw_lines, font_body, int(box_w * sc) - int(pad_x * sc) * 2) if (box_w is not None and word_wrap) else raw_lines
    actual_text_w = max((font_body.measure(l)[0] for l in final_lines if l), default=0.0)
    total_text_h = (len(final_lines) * font_h + (len(final_lines) - 1) * line_spacing) if final_lines else 0
    return font_body, final_lines, actual_text_w, total_text_h, font_h + line_spacing


_DYNAMIC_BOX_DEFAULTS = {
    "box_w": None,
    "box_h": None,
    "color": (55, 210, 220),
    "bg_color": (8, 12, 24),
    "bg_alpha": 238,
    "text_color": (240, 245, 255),
    "border_w": 2,
    "corner_rad": 32,
    "glow_intensity": 45,
    "pad_x": 40,
    "pad_y": 30,
    "font_name": "Oswald-Regular.ttf",
    "font_size": 36,
    "word_wrap": False,
    "line_spacing_factor": 12,
    "anim_sec": 0.5,
    "slide_direction": "up",
    "slide_distance": 80,
}


def draw_dynamic_box(
    scene,
    text: Union[str, List[str]],
    frame: int,
    start_frame: int,
    end_frame: int = 999999,
    scale: Optional[float] = None,
    pos: Optional[Tuple[int, int]] = None,
    **opts,
) -> None:
    """Draws a fluid, animated glowing box with customizable sliding direction and fade timings."""
    cfg = extract_opts(opts, _DYNAMIC_BOX_DEFAULTS, "draw_dynamic_box")
    alpha = _compute_window_alpha(frame, start_frame, end_frame)
    if alpha <= 0:
        return
    sc = float(scale if scale is not None else getattr(scene, "scale", 1.0))
    px, py = int(cfg["pad_x"] * sc), int(cfg["pad_y"] * sc)
    glow_pad = int(32 * sc) + (1 if int(32 * sc) % 2 != 0 else 0)
    font_body, final_lines, actual_text_w, total_text_h, line_height = _prepare_dynamic_box_lines(
        scene, text, cfg["font_name"], cfg["font_size"], cfg["line_spacing_factor"], sc, cfg["box_w"], cfg["pad_x"], cfg["word_wrap"]
    )

    box_w, box_h = cfg["box_w"], cfg["box_h"]
    w = max(int(round(box_w * sc)) if box_w is not None else 0, int(math.ceil(actual_text_w)) + px * 2)
    h = max(int(round(box_h * sc)) if box_h is not None else 0, total_text_h + py * 2)
    ux, uy = resolve_ui_pos(scene, pos, sc, (scene.screen.get_width() * 0.5 - w * 0.5, scene.screen.get_height() * 0.5 - h * 0.5))

    t = max(0.0, min(1.0, (frame - start_frame) / float(max(1, int(cfg["anim_sec"] * scene.fps)))))
    slide_x, slide_y = _compute_slide_offset(cfg["slide_direction"], float(cfg["slide_distance"]) * sc * (1.0 - (1.0 - (1.0 - t) ** 3)))
    cx, cy = ux + w * 0.5 + slide_x, uy + h * 0.5 + slide_y
    bw_val = max(1.8, float(cfg["border_w"] * sc)) if float(cfg["border_w"]) > 0 else 0.0
    color, bg_color = cfg["color"], cfg["bg_color"]
    glow_a = float(cfg["glow_intensity"])
    box_surf = render_sdf_card(
        width=w, height=h, corner_radius=float(cfg["corner_rad"] * sc), bg_color=(*bg_color[:3], cfg["bg_alpha"]),
        border_color=(*color[:3], 255 if bw_val > 0 else 0), border_width=bw_val,
        glow_pad=glow_pad, glow_color=color[:3], glow_alpha=(glow_a / 255.0) * 0.6 if glow_a > 0 else 0.0,
        glow_width=float(glow_pad * 0.8) if glow_a > 0 else 0.0,
        gradient=((min(255, bg_color[0] + 14), min(255, bg_color[1] + 16), min(255, bg_color[2] + 24)), bg_color[:3]),
        gradient_angle=90.0, sheen_factor=0.0,
    )
    _draw_box_text(box_surf, font_body, final_lines, w, h, total_text_h, glow_pad, line_height, sc, cfg["text_color"])
    box_surf.set_alpha(alpha)
    scene.screen.blit(box_surf, (cx - w * 0.5 - glow_pad, cy - h * 0.5 - glow_pad))


def _draw_checklist_row(scene, font_card, text: str, row_geom: Tuple[int, int, int, int, int], style: dict) -> None:
    """Internal helper to draw checklist row."""
    x, y, actual_box_w, actual_box_h, alpha = row_geom
    sc, color, text_color, glow_intensity = style["sc"], style["color"], style["text_color"], style["glow_intensity"]
    pad = int(24 * sc)
    item_card = render_sdf_card(
        width=actual_box_w, height=actual_box_h, corner_radius=int(14 * sc),
        bg_color=(15, 25, 35, min(230, alpha)), border_color=(*color[:3], alpha),
        border_width=max(1.5, float(2.5 * sc)), glow_pad=pad, glow_color=color[:3],
        glow_alpha=(glow_intensity / 255.0) * (alpha / 255.0) * 0.6 if glow_intensity > 0 else 0.0,
        glow_width=float(pad * 0.70) if glow_intensity > 0 else 0.0, sheen_factor=0.0, top_rim=False,
    )
    scene.screen.blit(item_card, (x - pad, y - pad))
    rect = Rect(x, y, actual_box_w, actual_box_h)
    draw_badge(scene.screen, rect.x + int(44 * sc), rect.y + rect.h * 0.5, int(18 * sc), color, alpha)

    tx, ty = rect.x + int(84 * sc), rect.y + rect.h * 0.5
    sd = max(1.0, 1.5 * sc)
    font_card.draw_to_canvas(scene.screen.canvas, text.upper(), (tx + sd, ty + sd), color=(0, 0, 0), alpha=(alpha / 255.0) * 0.7, anchor="midleft")
    font_card.draw_to_canvas(scene.screen.canvas, text.upper(), (tx, ty), color=text_color, alpha=alpha / 255.0, anchor="midleft")


_CHECKLIST_DEFAULTS = {
    "box_w": 620,
    "box_h": 88,
    "gap": 24,
    "color": (255, 80, 80),
    "text_color": (255, 250, 230),
    "stagger_sec": 1.1,
    "anim_sec": 0.45,
    "slide_direction": "left",
    "glow_intensity": 45,
}


def draw_dynamic_checklist(
    scene,
    items: List[str],
    frame: int,
    start_frame: int,
    end_frame: int = 999999,
    scale: Optional[float] = None,
    pos: Optional[Tuple[int, int]] = None,
    **opts,
) -> None:
    """Draws a staggered animated glowing checklist with animated entrance transitions and badge icons."""
    cfg = extract_opts(opts, _CHECKLIST_DEFAULTS, "draw_dynamic_checklist")
    sc = float(scale if scale is not None else getattr(scene, "scale", 1.0))
    sx_res, sy_res = resolve_ui_pos(scene, pos, sc, (scene.screen.get_width() * 0.55, scene.screen.get_height() * 0.28))
    start_x, start_y = int(round(sx_res)), int(round(sy_res))

    font_card = scene._load_font("Oswald-Medium.ttf", max(16, int(round(34 * sc))))
    max_item_w = max((font_card.measure(text.upper())[0] for text in items), default=0.0)
    actual_box_w = max(int(round(cfg["box_w"] * sc)), int(math.ceil(max_item_w)) + int(120 * sc))
    actual_box_h = max(int(round(cfg["box_h"] * sc)), font_card.get_height() + int(36 * sc))
    gap_scaled = int(round(cfg["gap"] * sc))
    stagger_frames, anim_frames = int(cfg["stagger_sec"] * scene.fps), max(1, int(cfg["anim_sec"] * scene.fps))
    style = {"sc": sc, "color": cfg["color"], "text_color": cfg["text_color"], "glow_intensity": cfg["glow_intensity"]}

    for i, text in enumerate(items):
        t_start = start_frame + (i * stagger_frames)
        alpha = _compute_window_alpha(frame, t_start, end_frame)
        if alpha <= 0:
            continue
        t = max(0.0, min(1.0, (frame - t_start) / float(anim_frames)))
        slide_x, slide_y = _compute_slide_offset(cfg["slide_direction"], int((1.0 - (1.0 - (1.0 - t) ** 3)) * 120 * sc))
        _draw_checklist_row(
            scene, font_card, text,
            (int(start_x + slide_x), int(start_y + i * (actual_box_h + gap_scaled) + slide_y), actual_box_w, actual_box_h, alpha),
            style,
        )


def draw_stat_pill(
    scene,
    value: str,
    label: Optional[str] = None,
    pos: Tuple[int, int] = (100, 100),
    scale: Optional[float] = None,
    alpha: int = 255,
    color: Tuple[int, int, int] = (0, 215, 255),
    dot_color: Optional[Tuple[int, int, int]] = None,
    height: int = 42,
    font_size: int = 20,
) -> Optional[Surface]:
    """Renders a compact HUD stat pill with glowing dot, optional uppercase label, and metric value."""
    a = max(0, min(255, int(alpha)))
    if a < 2:
        return None
    sc = float(scale if scale is not None else getattr(scene, "scale", 1.0))
    c_dot = dot_color if dot_color is not None else color
    val_font = scene._load_font("FiraCode-Medium.ttf", max(8, int(round(max(14, font_size) * sc))))
    lbl_font = scene._load_font("Inter_24pt-Bold.ttf", max(6, int(round(max(11, int(font_size * 0.75)) * sc))))

    val_w, lbl_w = val_font.measure(str(value))[0], (lbl_font.measure(str(label).upper())[0] if label else 0.0)
    h = max(12, int(round(height * sc)))
    pad_side, dot_r, dot_gap = int(round(h * 0.45)), max(2.0, 4.5 * sc), 10.0 * sc
    gap_label_val = (8.0 * sc) if label else 0.0
    total_w = int(math.ceil((dot_r * 2.0 + dot_gap) + (lbl_w + gap_label_val if label else 0.0) + val_w)) + pad_side * 2

    glow_pad = max(8, int(round(20 * sc)))
    pill_card = render_sdf_card(
        width=total_w, height=h, corner_radius=h * 0.5,
        bg_color=(12, 18, 30, int(255 * 0.88)), border_color=(*color[:3], 255),
        border_width=max(1.5, float(2.0 * sc)), glow_pad=glow_pad, glow_color=color[:3],
        glow_alpha=0.35, glow_width=12.0 * sc, sheen_factor=0.0, top_rim=False,
    )
    cy = glow_pad + h * 0.5
    dot_cx = glow_pad + pad_side + dot_r
    pill_card.draw_glow_circle(center=(dot_cx, cy), radius=dot_r, color=c_dot, glow_radius=dot_r * 2.6, alpha=1.0, white_core=True, white_core_radius=max(1.2, dot_r * 0.35))
    cur_x = dot_cx + dot_r + dot_gap
    if label:
        lbl_font.draw_to_canvas(pill_card.canvas, str(label).upper(), (cur_x, cy), color=(150, 175, 205), anchor="midleft")
        cur_x += lbl_w + gap_label_val
    val_font.draw_to_canvas(pill_card.canvas, str(value), (cur_x, cy), color=(250, 252, 255), anchor="midleft")

    target_x, target_y = resolve_ui_pos(scene, pos, sc)
    if a < 255:
        pill_card.set_alpha(a)
    scene.screen.blit(pill_card, (target_x - glow_pad, target_y - glow_pad))
    return pill_card


__all__ = [
    "draw_dynamic_box",
    "draw_dynamic_checklist",
    "draw_stat_pill",
]
