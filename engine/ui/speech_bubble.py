"""
Google Skia UI — Comic & Narrative Speech Bubbles.
Provides adaptive, organic speech bubbles with customizable curved tails,
proportional tail dimensions, cached Skia surfaces, and bounce animations.
"""

import math
from typing import Tuple, Optional
import skia

from engine.core.rect import Rect
from engine.core.surface import Surface
from engine.ui.cards import resolve_ui_pos
from engine.utils.opts import extract_opts


def _bottom_arc_point_and_deg(px_x: float, side: str, left: float, right: float, bottom: float, r: float) -> Tuple[float, float, float]:
    """Returns `(x, y, angle_deg)` on the bubble bottom perimeter (flat segment or circular corner)."""
    if side == "right":
        arc_cx = right - r
        if px_x <= arc_cx or r <= 1e-4:
            return float(px_x), float(bottom), 90.0
        dx = min(r * 0.97, max(0.0, px_x - arc_cx))
        theta_rad = math.acos(dx / r)
        return float(arc_cx + dx), float((bottom - r) + r * math.sin(theta_rad)), math.degrees(theta_rad)

    arc_cx = left + r
    if px_x >= arc_cx or r <= 1e-4:
        return float(px_x), float(bottom), 90.0
    dx = min(r * 0.97, max(0.0, arc_cx - px_x))
    theta_rad = math.pi - math.acos(dx / r)
    return float(arc_cx - dx), float((bottom - r) + r * math.sin(theta_rad)), math.degrees(theta_rad)


def _compute_tail_dimensions(
    w: int,
    h: int,
    scale: float,
    tail_height: Optional[int],
    tail_width: Optional[int],
    proportional_tail: bool,
) -> Tuple[int, int]:
    """Internal helper to compute tail dimensions."""
    nominal_th = (float(tail_height) if tail_height is not None else 41.0) * scale
    nominal_tw = (float(tail_width) * scale) if tail_width is not None else (nominal_th * 1.024)
    if not proportional_tail:
        return max(int(14 * scale), int(round(nominal_th))), max(int(14 * scale), int(round(nominal_tw)))

    eff_w = min(float(w), float(h) * 5.0)
    body_factor = ((float(h) / (77.0 * scale)) ** 0.80) * ((eff_w / (354.0 * scale)) ** 0.20)
    th_tail = max(int(max(14 * scale, h * 0.32)), min(int(min(160 * scale, h * 0.60)), int(round(nominal_th * body_factor))))
    min_tw = int(max(14 * scale, th_tail * 0.80))
    max_tw = int(min(w * 0.35, max(th_tail * 1.25, 20 * scale)))
    bw_tail = max(min_tw, min(max_tw, int(round(nominal_tw * body_factor))))
    return th_tail, bw_tail


def _compute_bubble_tail_geom(rect: Rect, r: float, scale: float, tail_s: str, th_tail: int, bw_tail: int) -> dict:
    """Internal helper to compute bubble tail geom."""
    left, right, bottom = rect.left, rect.right, rect.bottom
    base_margin = 6.0 * scale
    min_cx, max_cx = left + r + bw_tail * 0.5 + base_margin, right - r - bw_tail * 0.5 - base_margin

    if tail_s == "right":
        base_cx = max(min_cx, min(max_cx, right - rect.width * 0.25)) if min_cx <= max_cx else rect.centerx
        tip_x = base_cx + bw_tail * 0.50 + th_tail * 0.52
    elif tail_s == "center":
        base_cx = tip_x = rect.centerx
    else:
        base_cx = max(min_cx, min(max_cx, left + rect.width * 0.25)) if min_cx <= max_cx else rect.centerx
        tip_x = base_cx - bw_tail * 0.50 - th_tail * 0.52

    max_half = max(4.0 * scale, rect.width * 0.5 - r * 0.18)
    raw_l = max(base_cx - max_half, min(base_cx - bw_tail * 0.5, right - r - 2.0 * scale if min_cx <= max_cx else base_cx))
    raw_r = min(base_cx + max_half, max(base_cx + bw_tail * 0.5, left + r + 2.0 * scale if min_cx <= max_cx else base_cx))
    if raw_r - raw_l < 6.0 * scale:
        half_min = min(max_half, 3.0 * scale)
        raw_l, raw_r = base_cx - half_min, base_cx + half_min

    br_x, br_y, br_deg = _bottom_arc_point_and_deg(raw_r, "right", left, right, bottom, r)
    bl_x, bl_y, bl_deg = _bottom_arc_point_and_deg(raw_l, "left", left, right, bottom, r)
    return {
        "p_base_r": (br_x, br_y), "p_base_l": (bl_x, bl_y),
        "br_deg": br_deg, "bl_deg": bl_deg, "p_tip": (float(tip_x), float(bottom + th_tail)),
    }


def _append_curved_tail(path: skia.Path, geom: dict, tail_s: str, th_tail: int, bw_tail: int, scale: float) -> None:
    """Internal helper to append curved tail."""
    p_br, p_bl, p_tip = geom["p_base_r"], geom["p_base_l"], geom["p_tip"]
    tip_x = p_tip[0]
    if tail_s == "right":
        ctrl_r = (p_br[0] - (tip_x - p_br[0]) * 0.10, p_br[1] + th_tail * 0.55)
        ctrl_l = (p_bl[0] + (tip_x - p_bl[0]) * 0.25, p_bl[1] + th_tail * 0.60)
    elif tail_s == "center":
        ctrl_r = (p_br[0] - bw_tail * 0.20, p_br[1] + th_tail * 0.55)
        ctrl_l = (p_bl[0] + bw_tail * 0.20, p_bl[1] + th_tail * 0.55)
    else:
        ctrl_r = (p_br[0] - (p_br[0] - tip_x) * 0.25, p_br[1] + th_tail * 0.60)
        ctrl_l = (p_bl[0] + (p_bl[0] - tip_x) * 0.10, p_bl[1] + th_tail * 0.55)

    r_tip = max(3.5, 5.0 * scale)
    vin_x, vin_y = ctrl_r[0] - p_tip[0], ctrl_r[1] - p_tip[1]
    vout_x, vout_y = ctrl_l[0] - p_tip[0], ctrl_l[1] - p_tip[1]
    in_len, out_len = max(1e-4, math.hypot(vin_x, vin_y)), max(1e-4, math.hypot(vout_x, vout_y))
    tip_in = (p_tip[0] + (vin_x / in_len) * min(r_tip, in_len * 0.35), p_tip[1] + (vin_y / in_len) * min(r_tip, in_len * 0.35))
    tip_out = (p_tip[0] + (vout_x / out_len) * min(r_tip, out_len * 0.35), p_tip[1] + (vout_y / out_len) * min(r_tip, out_len * 0.35))
    path.quadTo(ctrl_r[0], ctrl_r[1], tip_in[0], tip_in[1])
    path.quadTo(p_tip[0], p_tip[1], tip_out[0], tip_out[1])
    path.quadTo(ctrl_l[0], ctrl_l[1], p_bl[0], p_bl[1])


def _build_bubble_path(rect: Rect, r: float, geom: dict, tail_s: str, th_tail: int, bw_tail: int, scale: float, tail_curve: bool) -> skia.Path:
    """Internal helper to build bubble path."""
    left, right, top, bottom = rect.left, rect.right, rect.top, rect.bottom
    d = 2.0 * r
    path = skia.Path()
    path.moveTo(left, top + r)
    path.arcTo(skia.Rect.MakeXYWH(left, top, d, d), 180.0, 90.0, False)
    if right - r > left + r + 1e-3:
        path.lineTo(right - r, top)
    path.arcTo(skia.Rect.MakeXYWH(right - d, top, d, d), 270.0, 90.0, False)
    if bottom - r > top + r + 1e-3:
        path.lineTo(right, bottom - r)

    path.arcTo(skia.Rect.MakeXYWH(right - d, bottom - d, d, d), 0.0, geom["br_deg"], False)
    if geom["p_base_r"][0] < right - r - 1e-3:
        path.lineTo(geom["p_base_r"][0], geom["p_base_r"][1])

    if tail_curve:
        _append_curved_tail(path, geom, tail_s, th_tail, bw_tail, scale)
    else:
        path.lineTo(geom["p_tip"][0], geom["p_tip"][1])
        path.lineTo(geom["p_base_l"][0], geom["p_base_l"][1])

    if geom["p_base_l"][0] > left + r + 1e-3:
        path.lineTo(left + r, bottom)
    path.arcTo(skia.Rect.MakeXYWH(left, bottom - d, d, d), geom["bl_deg"], 180.0 - geom["bl_deg"], False)
    path.close()
    return path


def _paint_bubble_surface(
    full_surf: Surface,
    path: skia.Path,
    bg_color: tuple,
    border_color: tuple,
    bw_val: float,
    blur_sigma: float,
    shadow_dy: float,
) -> None:
    """Internal helper to paint bubble surface."""
    bg_rgb, bg_a = bg_color[:3], int(bg_color[3]) if len(bg_color) > 3 else int(255 * 0.95)
    b_rgb, border_a = border_color[:3], int(border_color[3]) if len(border_color) > 3 else 255

    if bg_a > 10:
        shadow_paint = skia.Paint(
            Color=skia.ColorSetARGB(int(50 * (bg_a / 255.0)), 0, 0, 0), Style=skia.Paint.kFill_Style,
            AntiAlias=True, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, blur_sigma),
        )
        full_surf.canvas.save()
        full_surf.canvas.clipPath(path, skia.ClipOp.kDifference, doAntiAlias=True)
        full_surf.canvas.translate(0.0, shadow_dy)
        full_surf.canvas.drawPath(path, shadow_paint)
        full_surf.canvas.restore()

    fill_paint = skia.Paint(Color=skia.ColorSetARGB(bg_a, int(bg_rgb[0]), int(bg_rgb[1]), int(bg_rgb[2])), Style=skia.Paint.kFill_Style, AntiAlias=True)
    if bw_val > 0 and border_a > 0:
        outer_stroke = skia.Paint(
            Color=skia.ColorSetARGB(border_a, int(b_rgb[0]), int(b_rgb[1]), int(b_rgb[2])),
            Style=skia.Paint.kStroke_Style, StrokeWidth=float(bw_val * 2.0),
            StrokeJoin=skia.Paint.kRound_Join, StrokeCap=skia.Paint.kRound_Cap, AntiAlias=True,
        )
        if bg_a < 250:
            full_surf.canvas.save()
            full_surf.canvas.clipPath(path, skia.ClipOp.kDifference, doAntiAlias=True)
            full_surf.canvas.drawPath(path, outer_stroke)
            full_surf.canvas.restore()
        else:
            full_surf.canvas.drawPath(path, outer_stroke)
    full_surf.canvas.drawPath(path, fill_paint)


_SPEECH_BUBBLE_STYLE_DEFAULTS = {
    "bg_color": (255, 255, 255),
    "border_color": (0, 0, 0),
    "text_color": (0, 0, 0),
    "font_name": "Inter_24pt-Medium.ttf",
    "font_size": 42,
    "tail_height": None,
    "tail_width": None,
    "pad_x": 30,
    "pad_y": 20,
    "corner_radius": 15,
    "tail_curve": True,
    "proportional_tail": True,
}

_DYNAMIC_SPEECH_BUBBLE_DEFAULTS = {
    **_SPEECH_BUBBLE_STYLE_DEFAULTS,
    "tail_side": "left",
    "anim_sec": 0.5,
}


def build_speech_bubble(
    scene,
    text: str,
    scale: float = 1.0,
    tail_side: str = "left",
    **opts,
) -> Tuple[Surface, int, int, int]:
    """Builds a unified polygon speech bubble surface with body, tail, drop shadow, and text."""
    cfg = extract_opts(opts, _SPEECH_BUBBLE_STYLE_DEFAULTS, "build_speech_bubble")
    font = scene._load_font(cfg["font_name"], max(4, int(round(cfg["font_size"] * scale))))
    lines = text.split("\n")
    max_txt_w = max((font.measure(ln)[0] for ln in lines), default=1.0)
    line_h = int(font.get_height() * 1.22) if hasattr(font, "get_height") else 24
    total_txt_h = (len(lines) - 1) * line_h + font.get_height() if lines else 1

    w, h = int(math.ceil(max_txt_w)) + int(cfg["pad_x"] * scale) * 2, total_txt_h + int(cfg["pad_y"] * scale) * 2
    th_tail, bw_tail = _compute_tail_dimensions(w, h, scale, cfg["tail_height"], cfg["tail_width"], cfg["proportional_tail"])
    tail_s = "center" if str(tail_side or "left").lower() == "bottom" else str(tail_side or "left").lower()

    bw_val, blur_sigma, shadow_dy = max(2.5, 3.5 * scale), max(3.0, 8.0 * scale), max(2.0, 4.0 * scale)
    pad_blur = int(math.ceil(3.0 * blur_sigma + bw_val + 4.0))
    r = max(1.0, min(float(cfg["corner_radius"] * scale), min(float(w) * 0.5, float(h) * 0.5)))

    top_pad = max(pad_blur, int(math.ceil(16.0 * scale + pad_blur * 0.25)))
    bot_pad = int(math.ceil(th_tail + shadow_dy + pad_blur))
    side_pad = int(math.ceil(max(pad_blur, 0.55 * bw_tail + 0.65 * th_tail + pad_blur)))
    surf_w, surf_h = int(math.ceil(w + side_pad * 2)), int(math.ceil(h + top_pad + bot_pad))

    full_surf = Surface(surf_w, surf_h, transparent=True)
    scx, scy = surf_w * 0.5, float(top_pad) + h * 0.5
    rect = Rect(scx - w * 0.5, scy - h * 0.5, w, h)
    geom = _compute_bubble_tail_geom(rect, r, scale, tail_s, th_tail, bw_tail)
    path = _build_bubble_path(rect, r, geom, tail_s, th_tail, bw_tail, scale, cfg["tail_curve"])
    _paint_bubble_surface(full_surf, path, cfg["bg_color"], cfg["border_color"], bw_val, blur_sigma, shadow_dy)

    curr_y = scy - total_txt_h * 0.5
    for line in lines:
        font.draw_to_canvas(full_surf.canvas, line, (scx, curr_y), color=cfg["text_color"], anchor="midtop")
        curr_y += line_h
    return (full_surf, surf_w, surf_h, int(round(surf_h * 0.5 - scy)))


def _blit_scaled_bubble(scene, full_surf: Surface, final_x: float, final_y: float, scale_b: float) -> None:
    """Internal helper to blit scaled bubble."""
    if abs(scale_b - 1.0) < 1e-4:
        scene.screen.blit(full_surf, (final_x, final_y))
        return
    canvas = scene.screen.canvas
    canvas.save()
    canvas.translate(float(final_x), float(final_y))
    canvas.scale(float(scale_b), float(scale_b))
    canvas.drawImage(
        full_surf.surface.makeImageSnapshot(), 0.0, 0.0,
        skia.SamplingOptions(skia.CubicResampler.Mitchell()), skia.Paint(AntiAlias=True),
    )
    canvas.restore()


def draw_dynamic_speech_bubble(
    scene,
    cache: dict,
    text: str,
    frame: int,
    start_frame: int,
    end_frame: int,
    scale: Optional[float] = None,
    pos: tuple = (0, 0),
    **opts,
) -> None:
    """Renders an animated speech bubble with scale bounce-in and bounce-out."""
    cfg = extract_opts(opts, _DYNAMIC_SPEECH_BUBBLE_DEFAULTS, "draw_dynamic_speech_bubble")
    anim_frames = max(1, int(cfg["anim_sec"] * scene.fps))
    if frame < start_frame or frame > end_frame + int(cfg["anim_sec"] * scene.fps):
        return
    prog = min(1.0, (frame - start_frame) / float(anim_frames))
    scale_b = (prog + 0.2 * math.sin(prog * math.pi)) if frame < end_frame else max(0.0, 1.0 - (frame - end_frame) / float(anim_frames))
    if scale_b <= 0.01:
        return

    eff_scale = float(scale if scale is not None else getattr(scene, "scale", 1.0))
    bg_col, bdr_col, txt_col = cfg["bg_color"], cfg["border_color"], cfg["text_color"]
    cache_key = (
        text, round(eff_scale, 4),
        tuple(bg_col) if isinstance(bg_col, (tuple, list)) else bg_col,
        tuple(bdr_col) if isinstance(bdr_col, (tuple, list)) else bdr_col,
        tuple(txt_col) if isinstance(txt_col, (tuple, list)) else txt_col,
        cfg["font_name"], cfg["font_size"], cfg["tail_side"], cfg["tail_height"], cfg["tail_width"],
        cfg["pad_x"], cfg["pad_y"], cfg["corner_radius"], cfg["tail_curve"], cfg["proportional_tail"],
    )
    if cache_key not in cache:
        if len(cache) >= 128:
            cache.pop(next(iter(cache)))
        style_opts = {k: cfg[k] for k in _SPEECH_BUBBLE_STYLE_DEFAULTS}
        cache[cache_key] = build_speech_bubble(scene=scene, text=text, scale=eff_scale, tail_side=cfg["tail_side"], **style_opts)
    full_surf, surf_w, surf_h, scy_offset = cache[cache_key]
    px, py = resolve_ui_pos(scene, pos, eff_scale)
    _blit_scaled_bubble(
        scene, full_surf,
        px - max(1.0, float(surf_w) * scale_b) * 0.5,
        py - max(1.0, float(surf_h) * scale_b) * 0.5 + scy_offset * scale_b,
        scale_b,
    )


__all__ = ["build_speech_bubble", "draw_dynamic_speech_bubble"]
