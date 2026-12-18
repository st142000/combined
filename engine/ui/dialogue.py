"""
Google Skia UI — Modern Cinematic Dialogue HUD.
Provides clean glassmorphic narrative subtitle cards with floating speaker badges,
high-legibility modern sans-serif typography (Inter), subpixel drop shadows,
typewriter animation, and smooth layer alpha blending.
"""

import math
from typing import Tuple, Optional, List
import skia

from engine.core.rect import Rect
from engine.core.surface import _parse_color
from engine.ui.cards import render_sdf_card, resolve_ui_pos
from engine.utils.opts import expose_opts_signature, extract_opts


def _wrap_dialogue_lines(text: str, font_dial, max_wrap_w: float) -> List[str]:
    """Internal helper to wrap dialogue lines."""
    full_lines: List[str] = []
    for paragraph in text.split("\n"):
        if not paragraph:
            full_lines.append("")
            continue
        cur_line = ""
        for word in paragraph.split(" "):
            if not word:
                continue
            test = f"{cur_line} {word}" if cur_line else word
            if font_dial.measure(test)[0] <= max_wrap_w:
                cur_line = test
            else:
                if cur_line:
                    full_lines.append(cur_line)
                cur_line = word
        if cur_line:
            full_lines.append(cur_line)
    return full_lines


def _compute_dialogue_geometry(
    scene,
    text: str,
    speaker_text: str,
    font_dial,
    font_name_obj,
    opts: dict,
) -> dict:
    """Internal helper to compute dialogue geometry."""
    sc = opts["scale"]
    if speaker_text:
        min_badge_w = int(math.ceil(font_name_obj.measure(speaker_text)[0])) + int(88 * sc)
        name_w = opts["name_w"]
        nw = max(min_badge_w, int(round(name_w * sc))) if (name_w is not None and name_w > 0) else max(int(round(250 * sc)), min_badge_w)
        nh = max(int(round(opts["name_h"] * sc)), font_name_obj.get_height() + int(18 * sc))
    else:
        nw, nh = 0, 0

    bw = max(int(round(opts["box_w"] * sc)), nw + int(80 * sc))
    full_lines = _wrap_dialogue_lines(text, font_dial, bw - int(96 * sc))
    font_h = font_dial.get_height()
    line_h = font_h + max(1, int(round(font_h * 0.28)))
    num_lines = max(1, len(full_lines))
    pad_y = int(round(38 * sc)) if speaker_text else int(round(30 * sc))
    needed_h = (num_lines - 1) * line_h + font_h + 2 * pad_y
    box_h = opts["box_h"]
    bh = needed_h if box_h is None else max(int(round(box_h * sc)), needed_h)

    if opts["pos"] is not None:
        bx_f, by_f = resolve_ui_pos(scene, opts["pos"], sc)
        bx, by = int(round(bx_f)), int(round(by_f))
    else:
        bx = (scene.screen.get_width() - bw) * 0.5
        by = scene.screen.get_height() - bh - int(48 * sc)
        if num_lines == 1:
            by -= int(round(25 * sc))
    return {"nw": nw, "nh": nh, "bw": bw, "bh": bh, "bx": bx, "by": by, "line_h": line_h, "top_pad": pad_y, "lines": full_lines}


def _draw_dialogue_panels(scene, geom: dict, speaker_text: str, font_name_obj, sc: float, colors: dict) -> None:
    """Internal helper to draw dialogue panels."""
    glow_pad = geom["glow_pad"]
    name_pad = geom["name_pad"]
    bw, bh, bx, by = geom["bw"], geom["bh"], geom["bx"], geom["by"]
    nw, nh = geom["nw"], geom["nh"]
    border_rgb = colors["border_color"][:3]
    border_a = colors["border_color"][3] if len(colors["border_color"]) > 3 else 255
    name_x_rel = float(int(42 * sc))
    notch = (name_x_rel, name_x_rel + nw) if speaker_text else None

    panel = render_sdf_card(
        width=bw, height=bh, corner_radius=int(20 * sc),
        bg_color=colors["bg_color"], border_color=(*border_rgb, border_a),
        border_width=max(1.8, float(2.0 * sc)), glow_pad=glow_pad,
        glow_color=border_rgb, glow_alpha=0.14, glow_width=float(16.0 * sc),
        sheen_factor=0.14, top_notch=notch,
    )
    scene.screen.blit(panel, (bx - glow_pad, by - glow_pad))

    if speaker_text:
        name_panel = render_sdf_card(
            width=nw, height=nh, corner_radius=float(nh * 0.5),
            bg_color=(*colors["name_bg_color"][:3], 245), border_color=(*border_rgb, 210),
            border_width=max(1.8, float(2.0 * sc)), glow_pad=name_pad,
            glow_color=border_rgb, glow_alpha=0.18, glow_width=float(10.0 * sc), sheen_factor=0.10,
        )
        font_name_obj.draw_to_canvas(
            name_panel.canvas, speaker_text, (name_pad + nw * 0.5, name_pad + nh * 0.5),
            color=colors["name_color"], anchor="center", shadow=True,
            shadow_offset=(0, max(1.0, 1.2 * sc)), shadow_color=(0, 0, 0), shadow_alpha=0.40,
        )
        scene.screen.blit(name_panel, (bx + int(42 * sc) - name_pad, by - float(nh * 0.5) - name_pad))


def _draw_dialogue_text_and_caret(
    canvas: skia.Canvas,
    geom: dict,
    text: str,
    revealed_chars: int,
    font_dial,
    sc: float,
    text_color: Tuple[int, int, int],
    cursor_color: Tuple[int, int, int],
) -> None:
    """Internal helper to draw dialogue text and caret."""
    bx, by, top_pad, line_h = geom["bx"], geom["by"], geom["top_pad"], geom["line_h"]
    padx = int(52 * sc)
    text_y = by + top_pad
    drawn_lines: List[str] = []
    chars_left = revealed_chars

    for ln in geom["lines"]:
        if chars_left <= 0:
            break
        display_ln = ln if chars_left >= len(ln) else ln[:chars_left]
        chars_left = (chars_left - len(ln) - 1) if chars_left >= len(ln) else 0
        drawn_lines.append(display_ln)
        if display_ln:
            font_dial.draw_to_canvas(
                canvas, display_ln, (bx + padx, text_y), color=text_color, anchor="topleft",
                shadow=True, shadow_offset=(0, max(1.0, 1.5 * sc)), shadow_color=(0, 0, 0), shadow_alpha=0.45,
            )
        text_y += line_h

    if 0 < revealed_chars < len(text):
        caret_h = float(font_dial.get_height() * 0.82)
        if drawn_lines and drawn_lines[-1]:
            cx = bx + padx + font_dial.measure(drawn_lines[-1])[0] + max(3.0, 5.0 * sc)
            cy = by + top_pad + (len(drawn_lines) - 1) * line_h + float(font_dial.get_height() * 0.09)
        else:
            cx, cy = bx + padx, by + top_pad + float(font_dial.get_height() * 0.09)
        cursor_rrect = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(float(cx), float(cy), max(2.5, 3.0 * sc), caret_h), 1.5, 1.5)
        canvas.drawRRect(cursor_rrect, skia.Paint(
            Color=_parse_color(cursor_color, 0.35), AntiAlias=True, Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(1.5, 2.0 * sc), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 2.0 * sc),
        ))
        canvas.drawRRect(cursor_rrect, skia.Paint(Color=_parse_color(cursor_color, 0.95), AntiAlias=True, Style=skia.Paint.kFill_Style))


def _resolve_dialogue_font_names(font_name: str) -> Tuple[str, str]:
    """Internal helper to resolve dialogue font names."""
    fname = str(font_name or "Inter").strip()
    if fname.lower() == "inter":
        return "Inter_24pt-Medium.ttf", "Inter_24pt-Bold.ttf"
    return fname, fname


def _render_dialogue_layers(
    scene,
    text: str,
    speaker: str,
    eff_chars: int,
    norm_alpha: float,
    sc: float,
    opts: dict,
) -> None:
    """Internal helper to render dialogue layers."""
    body_fn, name_fn = _resolve_dialogue_font_names(opts["font_name"])
    font_dial = scene._load_font(body_fn, max(8, int(round(34 * sc))))
    font_name_obj = scene._load_font(name_fn, max(8, int(round(24 * sc))))
    speaker_text = str(speaker).strip().upper() if speaker else ""
    geom = _compute_dialogue_geometry(scene, text, speaker_text, font_dial, font_name_obj, {**opts, "scale": sc})
    geom["glow_pad"] = max(24, int(math.ceil(36 * sc)))
    geom["name_pad"] = max(14, int(math.ceil(22 * sc)))

    has_layer = norm_alpha < 0.999
    if has_layer:
        gp, npd = geom["glow_pad"], geom["name_pad"]
        hud_y = min(geom["by"] - gp, (geom["by"] - geom["nh"] * 0.5) - npd) if speaker_text else (geom["by"] - gp)
        scene.screen.save_layer_alpha(
            Rect(geom["bx"] - gp, hud_y, geom["bw"] + gp * 2, (geom["by"] + geom["bh"] + gp) - hud_y),
            int(255 * norm_alpha),
        )

    _draw_dialogue_panels(scene, geom, speaker_text, font_name_obj, sc, opts)
    _draw_dialogue_text_and_caret(
        scene.screen.canvas, geom, text, eff_chars, font_dial, sc, opts["text_color"], opts["cursor_color"]
    )
    if opts["show_continue_prompt"] and eff_chars >= len(text):
        pulse_a = 0.4 + 0.5 * (0.5 + 0.5 * math.sin((opts["frame"] / 12.0) * math.pi))
        scene._load_font(name_fn, max(4, int(14 * sc))).draw_to_canvas(
            scene.screen.canvas, "•", (geom["bx"] + geom["bw"] - int(36 * sc), geom["by"] + geom["bh"] - int(24 * sc)),
            color=(*opts["name_color"][:3], int(255 * pulse_a)), anchor="center",
        )
    if has_layer:
        scene.screen.restore()


_DIALOGUE_DEFAULTS = {
    "box_w": 1200,
    "box_h": None,
    "name_w": None,
    "name_h": 52,
    "bg_color": (20, 26, 40, 225),
    "border_color": (100, 180, 255, 160),
    "name_bg_color": (14, 18, 28, 240),
    "text_color": (242, 246, 255),
    "name_color": (140, 220, 255),
    "cursor_color": (0, 210, 255),
    "alpha": 1.0,
    "font_name": "Inter",
    "show_continue_prompt": False,
}


def draw_dialogue_hud(
    scene,
    text: str,
    speaker: str = "NARRATOR",
    revealed_chars: Optional[int] = None,
    frame: int = 0,
    scale: Optional[float] = None,
    pos: Optional[Tuple[int, int]] = None,
    **kwargs,
) -> None:
    """Draws a modern glassmorphic dialogue card with floating speaker badge and typewriter caret."""
    cfg = extract_opts(kwargs, _DIALOGUE_DEFAULTS, "draw_dialogue_hud")
    sc = float(scale if scale is not None else getattr(scene, "scale", 1.0))
    eff_chars = len(text) if revealed_chars is None else revealed_chars
    alpha = cfg["alpha"]
    norm_alpha = max(0.0, min(1.0, (alpha / 255.0) if ((isinstance(alpha, int) and not isinstance(alpha, bool)) or alpha > 1.0) else float(alpha)))
    if norm_alpha <= 0.001:
        return
    opts = {**cfg, "frame": frame, "pos": pos}
    _render_dialogue_layers(scene, text, speaker, eff_chars, norm_alpha, sc, opts)


expose_opts_signature(draw_dialogue_hud, _DIALOGUE_DEFAULTS)

__all__ = ["draw_dialogue_hud"]
