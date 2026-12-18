"""Shared popup helpers and center, titled, and definition popup renderers."""

import math
from typing import Tuple, Optional, List
import skia

from engine.core.surface import Surface, _parse_color
from engine.ui.cards import render_sdf_card, resolve_ui_pos
from engine.utils.opts import extract_opts


def wrap_popup_text(text: str, font, max_line_w: float) -> Tuple[List[str], float]:
    """Wraps text across paragraphs to `max_line_w`, returning `(lines, widest_px)`."""
    lines: List[str] = []
    max_w = 0.0
    for paragraph in text.split("\n"):
        if not paragraph:
            lines.append("")
            continue
        cur = ""
        for word in paragraph.split(" "):
            if not word:
                continue
            cand = f"{cur} {word}" if cur else word
            if font.measure(cand)[0] <= max_line_w:
                cur = cand
            else:
                if cur:
                    lines.append(cur)
                    max_w = max(max_w, font.measure(cur)[0])
                cur = word
        if cur:
            lines.append(cur)
            max_w = max(max_w, font.measure(cur)[0])
    return lines, max_w


def draw_popup_vignette(scene, alpha: int) -> None:
    """Draws a radial backdrop dim vignette scaled by `alpha`."""
    dim_a = int(180 * (alpha / 255.0))
    if dim_a <= 0:
        return
    center_pt = skia.Point(float(scene.screen.width * 0.5), float(scene.screen.height * 0.5))
    vignette_r = float(max(scene.screen.width, scene.screen.height) * 0.72)
    dim_paint = skia.Paint(Style=skia.Paint.kFill_Style, AntiAlias=True)
    dim_paint.setShader(skia.GradientShader.MakeRadial(
        center_pt, vignette_r,
        [skia.ColorSetARGB(int(dim_a * 0.7), 0, 0, 0), skia.ColorSetARGB(min(255, int(dim_a * 1.2)), 0, 0, 0)],
        [0.0, 1.0],
    ))
    scene.screen.canvas.drawRect(skia.Rect.MakeWH(float(scene.screen.width), float(scene.screen.height)), dim_paint)


def composite_popup_surface(
    scene,
    popup_surf: Surface,
    box_x: float,
    box_y: float,
    box_w: int,
    box_h: int,
    glow_pad: int,
    alpha: int,
    animated: bool,
) -> None:
    """Blits a popup surface directly or with `easeOutBack` spring overshoot when `animated`."""
    if animated and alpha < 255:
        prog = alpha / 255.0
        t = prog - 1.0
        s = 1.70158
        scale_factor = max(0.01, t * t * ((s + 1) * t + s) + 1.0)
        canvas = scene.screen.canvas
        canvas.save()
        canvas.translate(float(box_x + box_w * 0.5), float(box_y + box_h * 0.5))
        canvas.scale(float(scale_factor), float(scale_factor))
        canvas.drawImage(
            popup_surf.surface.makeImageSnapshot(), -popup_surf.width * 0.5, -popup_surf.height * 0.5,
            skia.SamplingOptions(skia.CubicResampler.Mitchell()), skia.Paint(Alphaf=prog, AntiAlias=True),
        )
        canvas.restore()
    else:
        popup_surf.set_alpha(alpha)
        scene.screen.blit(popup_surf, (box_x - glow_pad, box_y - glow_pad))


def _draw_shadowed_centered_lines(
    canvas: skia.Canvas,
    font,
    lines: List[str],
    cx: float,
    start_y: float,
    line_height: int,
    font_h: int,
    color: Tuple[int, ...],
    sh_off: float,
) -> float:
    """Internal helper to draw shadowed centered lines."""
    cursor_y = start_y
    for i, line in enumerate(lines):
        if line:
            font.draw_to_canvas(canvas, line, (cx + sh_off, cursor_y + sh_off), color=(0, 0, 0, 200), anchor="midtop")
            font.draw_to_canvas(canvas, line, (cx, cursor_y), color=color[:3], anchor="midtop")
        cursor_y += line_height if i < len(lines) - 1 else font_h
    return cursor_y


def _maybe_emit_popup_cue(
    scene,
    event_type: str,
    label: str,
    alpha: int,
    cue_timeline=None,
    cue_frame: Optional[int] = None,
) -> None:
    """Logs a deduplicated popup onset cue when ``cue_timeline`` or ``scene.auto_cue_sheet`` is active."""
    if alpha < 12:
        return
    target = cue_timeline if cue_timeline is not None else (scene if getattr(scene, "auto_cue_sheet", False) else None)
    if target is None:
        return
    from engine.scene.cue_sheet import emit_runtime_cue

    lbl = str(label)[:40]
    if cue_frame is not None:
        emit_runtime_cue(target, int(cue_frame), event_type, source="popup", label=lbl)
        return
    cur_f = int(getattr(scene, "frame", 0) or 0)
    seen = getattr(scene, "_popup_cue_seen", None)
    if seen is None:
        seen = {}
        setattr(scene, "_popup_cue_seen", seen)
    key = (event_type, lbl)
    prev_f = seen.get(key)
    if prev_f is None or cur_f <= prev_f:
        if prev_f is not None and cur_f < prev_f:
            tl = getattr(target, "timeline", target)
            cs = getattr(tl, "cue_sheet", None)
            if cs is not None and hasattr(cs, "_events"):
                cs._events.pop((prev_f, event_type, "popup", lbl), None)
        seen[key] = cur_f
        emit_runtime_cue(target, cur_f, event_type, source="popup", label=lbl)


def draw_center_popup(
    scene,
    text: str,
    alpha: int = 255,
    scale: Optional[float] = None,
    pulse_color: Optional[tuple] = None,
    animated: bool = True,
    pos: Optional[tuple] = None,
    font_size: int = 54,
    pad_x: int = 60,
    pad_y: int = 50,
    cue_timeline=None,
    cue_frame: Optional[int] = None,
) -> None:
    """Minimal text-only centered popup with vignette dim and spring-overshoot scaling."""
    a = max(0, min(255, int(alpha)))
    if a < 2:
        return
    _maybe_emit_popup_cue(scene, "popup", text, a, cue_timeline=cue_timeline, cue_frame=cue_frame)
    sc = float(scale if scale is not None else getattr(scene, "scale", 1.0))
    text_font = scene._load_font("Oswald-Medium.ttf", max(4, int(round(font_size * sc))))
    main_col = pulse_color if pulse_color else (255, 250, 230)
    border_col = (0, 200, 255, 255)
    px, py = int(pad_x * sc), int(pad_y * sc)

    lines, max_w = wrap_popup_text(text, text_font, int(scene.screen.get_width() * 0.75) - px * 2)
    font_h = text_font.get_height()
    line_height = int(font_h * 1.1) + int(4 * sc)
    box_w = int(math.ceil(max_w)) + px * 2
    box_h = (max(0, (len(lines) - 1) * line_height + font_h) if lines else 0) + py * 2
    box_x, box_y = resolve_ui_pos(scene, pos, sc, ((scene.screen.get_width() - box_w) * 0.5, (scene.screen.get_height() - box_h) * 0.5))

    draw_popup_vignette(scene, a)
    glow_pad = int(30 * sc)
    popup_surf = render_sdf_card(
        width=box_w, height=box_h, corner_radius=int(24 * sc),
        bg_color=(15, 20, 30, 200), border_color=border_col, border_width=max(1.5, float(2.0 * sc)),
        glow_pad=glow_pad, glow_color=border_col[:3], glow_alpha=0.22,
        glow_width=int(18 * sc), sheen_factor=0.0,
    )
    if len(lines) == 1 and lines[0]:
        cx = glow_pad + box_w * 0.5
        cy = glow_pad + box_h * 0.5
        sh = max(1.0, 2.0 * sc)
        text_font.draw_to_canvas(popup_surf.canvas, lines[0], (cx + sh, cy + sh), color=(0, 0, 0, 200), anchor="center")
        text_font.draw_to_canvas(popup_surf.canvas, lines[0], (cx, cy), color=main_col[:3], anchor="center")
    else:
        _draw_shadowed_centered_lines(
            popup_surf.canvas, text_font, lines, glow_pad + box_w * 0.5, glow_pad + py,
            line_height, font_h, main_col, max(1.0, 2.0 * sc),
        )
    composite_popup_surface(scene, popup_surf, box_x, box_y, box_w, box_h, glow_pad, a, animated)


def _draw_titled_header(
    canvas: skia.Canvas,
    title_font,
    title: str,
    cx: float,
    box_w: int,
    glow_pad: int,
    cursor_y: float,
    sc: float,
    border_rgb: Tuple[int, int, int],
) -> float:
    """Internal helper to draw titled header."""
    sh_off = max(1.0, 2.0 * sc)
    title_font.draw_to_canvas(canvas, title.upper(), (cx + sh_off, glow_pad + cursor_y + sh_off), color=(0, 0, 0, 150), anchor="midtop")
    title_font.draw_to_canvas(canvas, title.upper(), (cx, glow_pad + cursor_y), color=border_rgb, anchor="midtop")

    gap_above, line_t, gap_below = int(24 * sc), max(1, int(3 * sc)), int(36 * sc)
    cursor_y += title_font.get_height() + gap_above
    accent_w = int(box_w * 0.75)
    div_x1 = glow_pad + (box_w - accent_w) * 0.5
    div_y = float(glow_pad + cursor_y + line_t * 0.5)
    div_paint = skia.Paint(Style=skia.Paint.kStroke_Style, StrokeWidth=float(line_t), StrokeCap=skia.Paint.kRound_Cap, AntiAlias=True)
    div_paint.setShader(skia.GradientShader.MakeLinear(
        [skia.Point(float(div_x1), div_y), skia.Point(float(div_x1 + accent_w), div_y)],
        [skia.ColorSetARGB(0, *border_rgb), skia.ColorSetARGB(220, *border_rgb), skia.ColorSetARGB(0, *border_rgb)],
        [0.0, 0.5, 1.0],
    ))
    canvas.drawLine(float(div_x1), div_y, float(div_x1 + accent_w), div_y, div_paint)
    return cursor_y + line_t + gap_below


def draw_titled_popup(
    scene,
    text: str,
    alpha: int = 255,
    scale: Optional[float] = None,
    pulse_color: Optional[tuple] = None,
    animated: bool = True,
    title: Optional[str] = None,
    subtitle: Optional[str] = None,
    pos: Optional[tuple] = None,
    pad_x: int = 60,
    pad_y: int = 50,
    cue_timeline=None,
    cue_frame: Optional[int] = None,
) -> None:
    """Popup window with uppercase title, gradient divider, wrapped body text, and subtitle."""
    a = max(0, min(255, int(alpha)))
    if a < 2:
        return
    _maybe_emit_popup_cue(scene, "popup", title or text, a, cue_timeline=cue_timeline, cue_frame=cue_frame)
    sc = float(scale if scale is not None else getattr(scene, "scale", 1.0))
    title_font = scene._load_font("Oswald-Bold.ttf", max(14, int(round(36 * sc))))
    text_font = scene._load_font("Oswald-Medium.ttf", max(16, int(round(44 * sc))))
    sub_font = scene._load_font("Oswald-Medium.ttf", max(12, int(round(26 * sc))))

    border_col = (0, 200, 255, 255)
    main_col = pulse_color if pulse_color else (255, 250, 230)
    px, py = int(round(pad_x * sc)), int(round(pad_y * sc))

    lines, max_w = wrap_popup_text(text, text_font, int(scene.screen.get_width() * 0.75) - px * 2)
    sub_w = sub_font.measure(subtitle)[0] if subtitle else 0.0
    sub_h = sub_font.get_height() if subtitle else 0
    title_w = title_font.measure(title.upper())[0] if title else 0.0
    title_h = title_font.get_height() if title else 0

    box_w = int(math.ceil(max(max_w, title_w, sub_w))) + px * 2
    font_h = text_font.get_height()
    line_height = int(font_h * 1.1) + int(4 * sc)
    title_sp = (title_h + int(24 * sc) + max(1, int(3 * sc)) + int(36 * sc)) if title else 0
    sub_sp = (int(28 * sc) + sub_h) if subtitle else 0
    box_h = title_sp + (max(0, (len(lines) - 1) * line_height + font_h) if lines else 0) + sub_sp + py * 2
    box_x, box_y = resolve_ui_pos(scene, pos, sc, ((scene.screen.get_width() - box_w) * 0.5, (scene.screen.get_height() - box_h) * 0.5))

    draw_popup_vignette(scene, a)
    glow_pad = int(30 * sc)
    popup_surf = render_sdf_card(
        width=box_w, height=box_h, corner_radius=int(24 * sc),
        bg_color=(15, 20, 30, 200), border_color=border_col, border_width=max(1.5, float(2.0 * sc)),
        glow_pad=glow_pad, glow_color=border_col[:3], glow_alpha=0.22,
        glow_width=int(18 * sc), sheen_factor=0.0,
    )
    cx, sh_off = glow_pad + box_w * 0.5, max(1.0, 2.0 * sc)
    cursor_y = float(py)
    if title:
        cursor_y = _draw_titled_header(popup_surf.canvas, title_font, title, cx, box_w, glow_pad, cursor_y, sc, border_col[:3])
    cursor_y = _draw_shadowed_centered_lines(
        popup_surf.canvas, text_font, lines, cx, glow_pad + cursor_y, line_height, font_h, main_col, sh_off,
    ) - glow_pad
    if subtitle:
        cy = glow_pad + cursor_y + int(28 * sc)
        sub_font.draw_to_canvas(popup_surf.canvas, subtitle, (cx + sh_off, cy + sh_off), color=(0, 0, 0, 150), anchor="midtop")
        sub_font.draw_to_canvas(popup_surf.canvas, subtitle, (cx, cy), color=(180, 180, 200), anchor="midtop")
    composite_popup_surface(scene, popup_surf, box_x, box_y, box_w, box_h, glow_pad, a, animated)


def _draw_definition_typewriter_and_cursor(
    scene,
    full_lines: List[str],
    text: str,
    revealed_chars: int,
    frame: int,
    font_text,
    geom: dict,
    text_color: Tuple[int, int, int],
    cursor_color: Tuple[int, int, int],
) -> None:
    """Internal helper to draw definition typewriter and cursor."""
    sc, bx, padx, text_y_start, line_h = geom["sc"], geom["bx"], geom["padx"], geom["text_y_start"], geom["line_h"]
    drawn_lines: List[str] = []
    chars_left = revealed_chars
    for ln in full_lines:
        if chars_left <= 0:
            break
        part = ln if chars_left >= len(ln) else ln[:chars_left]
        chars_left = (chars_left - len(ln) - 1) if chars_left >= len(ln) else 0
        drawn_lines.append(part)

    text_y = text_y_start
    for ln in drawn_lines:
        if ln:
            font_text.draw_to_canvas(scene.screen.canvas, ln, (bx + padx + 2, text_y + 2), color=(0, 0, 0, 180), anchor="topleft")
            font_text.draw_to_canvas(scene.screen.canvas, ln, (bx + padx, text_y), color=text_color, anchor="topleft")
        text_y += line_h

    if revealed_chars < len(text) or ((frame // 18) % 2 == 0):
        cursor_w = max(4.0, 16.0 * sc)
        cursor_h = float(font_text.get_height() - int(6 * sc))
        last_w = (font_text.measure(drawn_lines[-1])[0] if drawn_lines and drawn_lines[-1] else 0.0)
        cx = bx + padx + (last_w + int(10 * sc) if drawn_lines else 0)
        cy = text_y_start + max(0, len(drawn_lines) - 1) * line_h + int(3 * sc)
        rrect = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(float(cx), float(cy), cursor_w, cursor_h), 2.0, 2.0)
        scene.screen.canvas.drawRRect(rrect, skia.Paint(
            Color=_parse_color(cursor_color, 0.4), AntiAlias=True, Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(2.0, 3.0 * sc), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 3.0),
        ))
        scene.screen.canvas.drawRRect(rrect, skia.Paint(Color=_parse_color(cursor_color), AntiAlias=True, Style=skia.Paint.kFill_Style))


def _draw_definition_panels(
    scene,
    topic: str,
    geom: Tuple[float, float, int, int, int, int],
    sc: float,
    font_topic,
    cfg: dict,
) -> None:
    """Internal helper to draw definition panels."""
    bx, by, bw, bh, tw, th = geom
    border_color = cfg["border_color"]
    border_rgb, border_a = border_color[:3], (border_color[3] if len(border_color) > 3 else 255)
    glow_pad, top_pad = max(24, int(math.ceil(36 * sc))), max(14, int(math.ceil(22 * sc)))
    topic_x_rel = float((bw - tw) * 0.5)
    panel = render_sdf_card(
        width=bw, height=bh, corner_radius=int(16 * sc), bg_color=cfg["bg_color"],
        border_color=(*border_rgb, border_a), border_width=max(1.5, float(2.0 * sc)),
        glow_pad=glow_pad, glow_color=border_rgb, glow_alpha=0.22, glow_width=float(16.0 * sc),
        sheen_factor=0.0, top_notch=(topic_x_rel, topic_x_rel + tw) if topic else None,
    )
    scene.screen.blit(panel, (bx - glow_pad, by - glow_pad))

    if topic:
        topic_panel = render_sdf_card(
            width=tw, height=th, corner_radius=int(10 * sc), bg_color=(*cfg["topic_bg_color"][:3], 255),
            border_color=border_color, border_width=max(1.5, float(2.0 * sc)),
            glow_pad=top_pad, glow_color=border_rgb, glow_alpha=0.25, glow_width=float(10.0 * sc), sheen_factor=0.0,
        )
        font_topic.draw_to_canvas(topic_panel.canvas, topic.upper(), (top_pad + tw * 0.5, top_pad + th * 0.5 + 2 * sc), color=cfg["topic_color"], anchor="center")
        scene.screen.blit(topic_panel, (bx + (bw - tw) * 0.5 - top_pad, by - th * 0.5 - top_pad))


_DEFINITION_BOX_DEFAULTS = {
    "box_w": 1200,
    "box_h": 220,
    "topic_w": 400,
    "topic_h": 70,
    "bg_color": (15, 20, 30, 200),
    "border_color": (0, 200, 255, 180),
    "topic_bg_color": (10, 40, 80, 210),
    "text_color": (240, 245, 255),
    "topic_color": (255, 255, 255),
    "cursor_color": (0, 200, 255),
}


def draw_definition_box(
    scene,
    text: str,
    topic: str = "DEFINITION",
    revealed_chars: Optional[int] = None,
    frame: int = 0,
    scale: Optional[float] = None,
    pos: Optional[Tuple[int, int]] = None,
    cue_timeline=None,
    cue_frame: Optional[int] = None,
    **opts,
) -> None:
    """Draws a centered definition box with top topic badge and typewriter reveal."""
    topic_str = str(topic).strip().upper() if topic else ""
    _maybe_emit_popup_cue(scene, "definition_box", topic_str or text, 255, cue_timeline=cue_timeline, cue_frame=cue_frame)
    cfg = extract_opts(opts, _DEFINITION_BOX_DEFAULTS, "draw_definition_box")
    sc = float(scale if scale is not None else getattr(scene, "scale", 1.0))
    eff_chars = len(text) if revealed_chars is None else revealed_chars
    font_text = scene._load_font("Oswald-Medium.ttf", max(14, int(round(36 * sc))))
    font_topic = scene._load_font("Oswald-Bold.ttf", max(12, int(round(26 * sc))))

    tw = (max(int(round(cfg["topic_w"] * sc)), int(math.ceil(font_topic.measure(topic_str)[0])) + int(50 * sc))) if topic_str else 0
    th = (max(int(round(cfg["topic_h"] * sc)), font_topic.get_height() + int(24 * sc))) if topic_str else 0
    bw = max(int(round(cfg["box_w"] * sc)), tw + int(60 * sc))
    padx = int(48 * sc)
    full_lines, _ = wrap_popup_text(text, font_text, bw - padx * 2)
    line_h = font_text.get_height() * 1.15 + 4.0 * sc
    bh = max(float(cfg["box_h"] * sc), (th * 0.5) + (20.0 * sc) + len(full_lines) * line_h + (30.0 * sc))
    bx, by = resolve_ui_pos(scene, pos, sc, ((scene.screen.get_width() - bw) * 0.5, (scene.screen.get_height() - bh) * 0.5))

    _draw_definition_panels(scene, topic_str, (bx, by, bw, bh, tw, th), sc, font_topic, cfg)
    avail_start_y = (th * 0.5) + 18.0 * sc
    text_y_start = by + avail_start_y + max(0.0, ((bh - avail_start_y - 18.0 * sc) - len(full_lines) * line_h) * 0.5)
    _draw_definition_typewriter_and_cursor(
        scene, full_lines, text, eff_chars, frame, font_text,
        {"sc": sc, "bx": bx, "padx": padx, "text_y_start": text_y_start, "line_h": line_h},
        cfg["text_color"], cfg["cursor_color"],
    )


__all__ = [
    "composite_popup_surface",
    "draw_center_popup",
    "draw_definition_box",
    "draw_popup_vignette",
    "draw_titled_popup",
    "wrap_popup_text",
]
