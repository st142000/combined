"""
engine/ui/_scanner_doc.py
Dynamic document laser/plasma scanner renderer and forensic overlay helpers.
"""

import math
from typing import Any, Dict, Optional, Tuple

import skia

from engine.core.font import get_font
from engine.core.rect import canvas_ui_scale
from engine.ui.cards import resolve_skia_canvas
from engine.utils.opts import extract_opts
from engine.ui._scanner_palettes import resolve_scanner_palette


def _draw_revealed_layer(
    canvas: skia.Canvas,
    revealed_surface: Optional[Any],
    rx: float,
    ry: float,
    rw: float,
    rh: float,
    scan_pos: float,
    is_vert: bool,
    eff_a: float,
) -> None:
    """Draws the secondary surface revealed behind the active scan line."""
    if revealed_surface is None:
        return
    canvas.save()
    clip_rect = (
        skia.Rect(rx, ry, rx + rw, scan_pos)
        if is_vert
        else skia.Rect(rx, ry, scan_pos, ry + rh)
    )
    canvas.clipRect(clip_rect, skia.ClipOp.kIntersect, True)

    img = getattr(revealed_surface, "image", None)
    if img is None and hasattr(revealed_surface, "surface"):
        img = revealed_surface.surface.makeImageSnapshot()
    elif img is None and isinstance(revealed_surface, skia.Image):
        img = revealed_surface

    if img is not None:
        p_img = skia.Paint(Alphaf=eff_a, AntiAlias=True)
        canvas_w = canvas.getBaseLayerSize().width() if hasattr(canvas, "getBaseLayerSize") else img.width()
        canvas_h = canvas.getBaseLayerSize().height() if hasattr(canvas, "getBaseLayerSize") else img.height()
        if img.width() == canvas_w and img.height() == canvas_h:
            canvas.drawImage(img, 0.0, 0.0, paint=p_img)
        elif abs(img.width() - rw) <= 1 and abs(img.height() - rh) <= 1:
            canvas.drawImage(img, rx, ry, paint=p_img)
        else:
            canvas.drawImageRect(
                img,
                skia.Rect(rx, ry, rx + rw, ry + rh),
                skia.SamplingOptions(),
                p_img,
            )
    canvas.restore()


def _draw_scanner_trail(
    canvas: skia.Canvas,
    rx: float,
    ry: float,
    rw: float,
    rh: float,
    scan_pos: float,
    is_vert: bool,
    trail_rgb: Tuple[int, int, int],
    trail_length: float,
    eff_a: float,
) -> None:
    """Draws the trailing exponential phosphor afterglow gradient."""
    t_len = max(10.0, float(trail_length))
    tr_r, tr_g, tr_b = trail_rgb
    origin = ry if is_vert else rx
    trail_start = max(origin, scan_pos - t_len)
    if scan_pos - trail_start <= 1.0:
        return

    if is_vert:
        pts = [skia.Point(rx, trail_start), skia.Point(rx, scan_pos)]
        rect = skia.Rect(rx, trail_start, rx + rw, scan_pos)
    else:
        pts = [skia.Point(trail_start, ry), skia.Point(scan_pos, ry)]
        rect = skia.Rect(trail_start, ry, scan_pos, ry + rh)

    shader_trail = skia.GradientShader.MakeLinear(
        points=pts,
        colors=[
            skia.ColorSetARGB(0, tr_r, tr_g, tr_b),
            skia.ColorSetARGB(int(65 * eff_a), tr_r, tr_g, tr_b),
        ],
        positions=[0.0, 1.0],
    )
    p_trail = skia.Paint(Shader=shader_trail, AntiAlias=True)
    p_trail.setBlendMode(skia.BlendMode.kScreen)
    canvas.drawRect(rect, p_trail)


def _draw_scanner_beam(
    canvas: skia.Canvas,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    pal: Dict[str, Tuple[int, int, int]],
    beam_width: float,
    glow: bool,
    eff_a: float,
) -> None:
    """Renders the 4-tier luminous laser beam across the scan line."""
    cr_r, cr_g, cr_b = pal["core"]
    gl_r, gl_g, gl_b = pal["glow"]
    ac_r, ac_g, ac_b = pal["accent"]

    if glow:
        glow_tiers = (
            (int(35 * eff_a), (gl_r, gl_g, gl_b), 18.0, 14.0),
            (int(90 * eff_a), (gl_r, gl_g, gl_b), 8.0, 6.0),
            (int(190 * eff_a), (cr_r, cr_g, cr_b), max(2.0, beam_width + 2.5), 2.0),
        )
        for alpha_i, (r, g, b), stroke_w, blur_r in glow_tiers:
            p_tier = skia.Paint(
                Color=skia.ColorSetARGB(alpha_i, r, g, b),
                StrokeWidth=stroke_w,
                Style=skia.Paint.kStroke_Style,
                AntiAlias=True,
            )
            p_tier.setImageFilter(skia.ImageFilters.Blur(blur_r, blur_r))
            canvas.drawLine(p1[0], p1[1], p2[0], p2[1], p_tier)

    p_center = skia.Paint(
        Color=skia.ColorSetARGB(int(255 * eff_a), ac_r, ac_g, ac_b),
        StrokeWidth=max(1.0, float(beam_width)),
        Style=skia.Paint.kStroke_Style,
        AntiAlias=True,
    )
    canvas.drawLine(p1[0], p1[1], p2[0], p2[1], p_center)


def _draw_scanner_calipers(
    canvas: skia.Canvas,
    rx: float,
    ry: float,
    rw: float,
    rh: float,
    scan_pos: float,
    is_vert: bool,
    pal: Dict[str, Tuple[int, int, int]],
    eff_a: float,
) -> None:
    """Draws dimensional caliper end-brackets and millimeter sub-ticks along the beam."""
    ac_r, ac_g, ac_b = pal["accent"]
    cr_r, cr_g, cr_b = pal["core"]
    p_ret = skia.Paint(
        Color=skia.ColorSetARGB(int(220 * eff_a), ac_r, ac_g, ac_b),
        StrokeWidth=1.5,
        Style=skia.Paint.kStroke_Style,
        AntiAlias=True,
    )

    if is_vert:
        half_c = 8.0
        for edge_x, arm_dx in ((rx, 6.0), (rx + rw, -6.0)):
            canvas.drawLine(edge_x, scan_pos - half_c, edge_x, scan_pos + half_c, p_ret)
            canvas.drawLine(edge_x, scan_pos - half_c, edge_x + arm_dx, scan_pos - half_c, p_ret)
            canvas.drawLine(edge_x, scan_pos + half_c, edge_x + arm_dx, scan_pos + half_c, p_ret)

        p_sub = skia.Paint(
            Color=skia.ColorSetARGB(int(140 * eff_a), cr_r, cr_g, cr_b),
            StrokeWidth=1.0,
            Style=skia.Paint.kStroke_Style,
            AntiAlias=True,
        )
        for i in range(1, int(float(rw) / 40.0)):
            tx = rx + i * 40.0
            canvas.drawLine(tx, scan_pos - 3.0, tx, scan_pos + 3.0, p_sub)
    else:
        half_c = 8.0
        for edge_y, arm_dy in ((ry, 6.0), (ry + rh, -6.0)):
            canvas.drawLine(scan_pos - half_c, edge_y, scan_pos + half_c, edge_y, p_ret)
            canvas.drawLine(scan_pos - half_c, edge_y, scan_pos - half_c, edge_y + arm_dy, p_ret)
            canvas.drawLine(scan_pos + half_c, edge_y, scan_pos + half_c, edge_y + arm_dy, p_ret)


def _draw_scanner_sparkles(
    canvas: skia.Canvas,
    rx: float,
    ry: float,
    rw: float,
    rh: float,
    scan_pos: float,
    is_vert: bool,
    ac_rgb: Tuple[int, int, int],
    time_sec: float,
    eff_a: float,
) -> None:
    """Draws deterministic micro-particle scatter along the active scan wavefront."""
    ac_r, ac_g, ac_b = ac_rgb
    t_val = float(time_sec)
    p_sp = skia.Paint(AntiAlias=True)
    for i in range(18):
        seed_u = (i * 0.0557 + t_val * 0.18) % 1.0
        jitter = math.sin(seed_u * 40.0 + t_val * 14.0 + i) * 3.5
        spark_r = 1.0 + ((i % 4) * 0.5)
        sp_alpha = max(20, min(255, int((140 + math.sin(t_val * 20.0 + i * 2.0) * 100) * eff_a)))
        p_sp.setColor(skia.ColorSetARGB(sp_alpha, ac_r, ac_g, ac_b))
        sx = rx + seed_u * rw if is_vert else scan_pos + jitter
        sy = scan_pos + jitter if is_vert else ry + seed_u * rh
        canvas.drawCircle(sx, sy, spark_r, p_sp)


def _draw_target_label_tag(
    canvas: skia.Canvas,
    tx: float,
    ty: float,
    half_s: float,
    tag_str: str,
    ac_rgb: Tuple[int, int, int],
    ui_sc: float,
    eff_a: float,
) -> None:
    """Draws the anomaly uppercase label plate above the target reticle."""
    f_tgt = get_font("Inter", max(6, int(round(9 * ui_sc))), bold=True)
    pad_tag_x = max(4.0, 5.0 * ui_sc)
    tag_w = f_tgt.measure(tag_str)[0] + pad_tag_x * 2.0
    tag_h = max(14.0 * ui_sc, float(f_tgt.get_height()) + max(4.0, 5.0 * ui_sc))
    tag_pad = max(3.0, 4.0 * ui_sc)
    tag_rect = skia.Rect(
        tx - half_s,
        ty - half_s - tag_h - tag_pad,
        tx - half_s + tag_w,
        ty - half_s - tag_pad,
    )
    rad = max(2.0, 2.5 * ui_sc)
    canvas.drawRoundRect(
        tag_rect, rad, rad, skia.Paint(Color=skia.ColorSetARGB(int(200 * eff_a), 15, 23, 42), AntiAlias=True)
    )
    f_tgt.draw_to_canvas(
        canvas, tag_str, pos=(tag_rect.left() + pad_tag_x, tag_rect.centerY()),
        color=ac_rgb, alpha=eff_a, anchor="midleft",
    )


def _draw_single_target_bracket(
    canvas: skia.Canvas,
    idx: int,
    tgt: Dict[str, Any],
    geom: Tuple[float, float, float, float, float, bool],
    pal: Dict[str, Tuple[int, int, int]],
    ui_sc: float,
    eff_a: float,
) -> None:
    """Draws corner brackets, ping ring, and label tag for a single swept anomaly."""
    rx, ry, rw, rh, scan_pos, is_vert = geom
    t_pos = tgt.get("pos", (rx + rw * 0.5, ry + rh * 0.5))
    tx, ty = float(t_pos[0]), float(t_pos[1])
    ts = float(tgt.get("size", 34.0))
    t_lbl = str(tgt.get("label", f"ANOMALY {idx + 1:02d}"))

    dist_to_beam = (scan_pos - ty) if is_vert else (scan_pos - tx)
    if dist_to_beam < 0.0:
        return

    cr_r, cr_g, cr_b = pal["core"]
    ac_r, ac_g, ac_b = pal["accent"]
    half_s = ts * 0.5
    arm = ts * 0.35

    p_bkt = skia.Paint(
        Color=skia.ColorSetARGB(int(240 * eff_a), cr_r, cr_g, cr_b),
        StrokeWidth=2.0,
        Style=skia.Paint.kStroke_Style,
        AntiAlias=True,
    )
    for sx_sign in (-1.0, 1.0):
        for sy_sign in (-1.0, 1.0):
            cx_k, cy_k = tx + sx_sign * half_s, ty + sy_sign * half_s
            canvas.drawLine(cx_k, cy_k, cx_k - sx_sign * arm, cy_k, p_bkt)
            canvas.drawLine(cx_k, cy_k, cx_k, cy_k - sy_sign * arm, p_bkt)

    if dist_to_beam < 60.0:
        ping_p = dist_to_beam / 60.0
        p_ping = skia.Paint(
            Color=skia.ColorSetARGB(int((1.0 - ping_p) * 200 * eff_a), ac_r, ac_g, ac_b),
            StrokeWidth=1.5, Style=skia.Paint.kStroke_Style, AntiAlias=True,
        )
        canvas.drawCircle(tx, ty, half_s + ping_p * 24.0, p_ping)

    _draw_target_label_tag(canvas, tx, ty, half_s, t_lbl.upper(), (ac_r, ac_g, ac_b), ui_sc, eff_a)


def _draw_scanner_hud(
    canvas: skia.Canvas,
    geom: Tuple[float, float, float, float, float, bool],
    pal: Dict[str, Tuple[int, int, int]],
    hud_text: Optional[str],
    ui_sc: float,
    time_sec: float,
    eff_a: float,
) -> None:
    """Draws the pulsing telemetry HUD pill badge tracking the scan beam."""
    rx, ry, rw, scan_pos, prog, is_vert = geom
    coord_str = f"Y:{scan_pos:.0f}" if is_vert else f"X:{scan_pos:.0f}"
    msg_up = (str(hud_text) if hud_text else f"SCAN {prog * 100.0:04.1f}% // {coord_str}").upper()

    cr_r, cr_g, cr_b = pal["core"]
    ac_r, ac_g, ac_b = pal["accent"]
    f_hud = get_font("Inter", max(6, int(round(9 * ui_sc))), bold=True)
    dot_margin = max(15.0, 20.0 * ui_sc)
    hud_w = max(140.0 * ui_sc, f_hud.measure(msg_up)[0] + dot_margin + max(8.0, 12.0 * ui_sc))
    hud_h = max(22.0 * ui_sc, float(f_hud.get_height()) + max(6.0, 8.0 * ui_sc))

    if is_vert:
        hud_x = max(rx + 6.0 * ui_sc, rx + rw - hud_w - 8.0 * ui_sc)
        hud_y = scan_pos - hud_h - 6.0 * ui_sc if (scan_pos - ry > hud_h + 10.0 * ui_sc) else scan_pos + 8.0 * ui_sc
    else:
        hud_x = scan_pos - hud_w - 6.0 * ui_sc if (scan_pos - rx > hud_w + 10.0 * ui_sc) else scan_pos + 8.0 * ui_sc
        hud_y = ry + 8.0 * ui_sc

    hud_bw, hud_rad = max(1.0, 1.5 * ui_sc), max(3.0, 4.0 * ui_sc)
    hud_rect = skia.Rect(hud_x, hud_y, hud_x + hud_w, hud_y + hud_h)
    canvas.drawRoundRect(hud_rect, hud_rad, hud_rad, skia.Paint(Color=skia.ColorSetARGB(int(215 * eff_a), 10, 15, 26), AntiAlias=True))
    p_bdr = skia.Paint(Color=skia.ColorSetARGB(int(110 * eff_a), cr_r, cr_g, cr_b), StrokeWidth=hud_bw, Style=skia.Paint.kStroke_Style, AntiAlias=True)
    inner_rad = max(0.0, hud_rad - hud_bw * 0.5)
    canvas.drawRoundRect(hud_rect.makeInset(hud_bw * 0.5, hud_bw * 0.5), inner_rad, inner_rad, p_bdr)

    dot_a = int((160 + math.sin(time_sec * 8.0) * 80) * eff_a)
    canvas.drawCircle(hud_x + dot_margin * 0.5, hud_y + hud_h * 0.5, max(2.0, 3.2 * ui_sc), skia.Paint(Color=skia.ColorSetARGB(dot_a, ac_r, ac_g, ac_b), AntiAlias=True))
    f_hud.draw_to_canvas(canvas, msg_up, pos=(hud_x + dot_margin, hud_y + hud_h * 0.5), color=(ac_r, ac_g, ac_b), alpha=eff_a, anchor="midleft")


_DOC_SCANNER_DEFAULTS = {
    "beam_color": None,
    "trail_length": 120.0,
    "beam_width": 3.0,
    "glow": True,
    "sparkles": True,
    "show_hud": True,
    "hud_text": None,
    "target_brackets": None,
    "revealed_surface": None,
    "alpha": 1.0,
    "time_sec": 0.0,
}


def draw_document_scanner(
    canvas: skia.Canvas,
    rect: Tuple[float, float, float, float],
    progress: float = 0.5,
    direction: str = "vertical",
    palette: str = "cyan",
    **opts,
) -> None:
    """Renders a broadcast-grade holographic laser scanning bar across a document rect."""
    cfg = extract_opts(opts, _DOC_SCANNER_DEFAULTS, "draw_document_scanner")
    eff_a = max(0.0, min(1.0, float(cfg["alpha"])))
    if eff_a < 0.005:
        return

    canvas = resolve_skia_canvas(canvas)
    rx, ry, rw, rh = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
    if rw <= 0.0 or rh <= 0.0:
        return
    ui_sc = canvas_ui_scale(canvas)
    prog = max(0.0, min(1.0, float(progress)))
    pal = resolve_scanner_palette(cfg["beam_color"] if cfg["beam_color"] is not None else palette)
    is_vert = str(direction).lower() != "horizontal"

    scan_pos = (ry + rh * prog) if is_vert else (rx + rw * prog)
    p1 = (rx, scan_pos) if is_vert else (scan_pos, ry)
    p2 = (rx + rw, scan_pos) if is_vert else (scan_pos, ry + rh)

    _draw_revealed_layer(canvas, cfg["revealed_surface"], rx, ry, rw, rh, scan_pos, is_vert, eff_a)
    _draw_scanner_trail(canvas, rx, ry, rw, rh, scan_pos, is_vert, pal["trail"], cfg["trail_length"], eff_a)
    _draw_scanner_beam(canvas, p1, p2, pal, cfg["beam_width"], bool(cfg["glow"]), eff_a)
    _draw_scanner_calipers(canvas, rx, ry, rw, rh, scan_pos, is_vert, pal, eff_a)

    time_sec = float(cfg["time_sec"])
    if cfg["sparkles"]:
        _draw_scanner_sparkles(canvas, rx, ry, rw, rh, scan_pos, is_vert, pal["accent"], time_sec, eff_a)

    if cfg["target_brackets"]:
        bkt_geom = (rx, ry, rw, rh, scan_pos, is_vert)
        for idx, tgt in enumerate(cfg["target_brackets"]):
            _draw_single_target_bracket(canvas, idx, tgt, bkt_geom, pal, ui_sc, eff_a)

    if cfg["show_hud"]:
        _draw_scanner_hud(canvas, (rx, ry, rw, scan_pos, prog, is_vert), pal, cfg["hud_text"], ui_sc, time_sec, eff_a)


__all__ = ["draw_document_scanner"]
