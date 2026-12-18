"""
engine/environment/_bg_studio.py
High-craft procedural architectural studio backdrops for anchor/presenter scenes.

Styles:
- ``executive_study``: Warm greige-slate gallery plaster, shallow-DoF recessed bookcases, sconce wash, walnut floor.
- ``ivory_studio``: Bright sunlit warm limestone paneling, chair rail, diagonal daylight wash, light-oak floor.
- ``cosmic_halo``: Obsidian-navy base, centered slate-sapphire backlight halo, subtle coordinate grid, gold trim floor.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple
import skia

from ._bg_base import AnimatedBackground, _bake_dithered_backdrop, _resolve_surface_size

__all__ = ["ARCHITECTURAL_STUDIO_STYLES", "ArchitecturalStudioBackdrop"]

ARCHITECTURAL_STUDIO_STYLES: Tuple[str, ...] = (
    "executive_study",
    "ivory_studio",
    "cosmic_halo",
)

_BOOK_SPINE_PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (204, 194, 178),   # Warm oatmeal linen
    (84, 96, 114),     # Deep slate navy
    (124, 68, 62),     # Oxblood leather
    (148, 134, 116),   # Travertine taupe
    (56, 58, 66),      # Smoked charcoal cloth
    (142, 98, 68),     # Cognac saddle leather
    (92, 106, 94),     # Muted architectural sage
)


def _draw_spine_bands(
    c: skia.Canvas, bx: float, by: float, bw: float, bh: float, sc: float, band_style: int,
) -> None:
    """Adds 2.5D cylindrical spine rounding, recessed side seam shadow, headcap gilt edge, and collector motifs."""
    # Cylindrical spine curvature + darker edge seam shading so neighboring books separate crisply
    round_g = skia.GradientShader.MakeLinear(
        points=[(bx, by), (bx + bw, by)],
        colors=[
            skia.ColorSetARGB(42, 12, 10, 12),
            skia.ColorSetARGB(58, 255, 248, 236),
            skia.ColorSetARGB(0, 255, 248, 236),
            skia.ColorSetARGB(92, 10, 9, 12),
        ],
        positions=[0.0, 0.22, 0.56, 1.0],
    )
    c.drawRect(skia.Rect.MakeXYWH(bx, by, bw, bh), skia.Paint(Shader=round_g, AntiAlias=True))
    # Crisp 1.2px recessed seam shadow along right edge + warm top page-edge headcap
    c.drawLine(bx + bw - 0.6 * sc, by, bx + bw - 0.6 * sc, by + bh, skia.Paint(Color=skia.ColorSetARGB(105, 8, 7, 10), StrokeWidth=max(0.8, 1.3 * sc)))
    c.drawRect(
        skia.Rect.MakeXYWH(bx + 1.4 * sc, by, max(1.0, bw - 2.8 * sc), max(1.5, 2.4 * sc)),
        skia.Paint(Color=skia.ColorSetARGB(88, 244, 234, 214), AntiAlias=True),
    )

    gold_p = skia.Paint(Color=skia.ColorSetARGB(158, 222, 188, 122), AntiAlias=True)
    ivory_p = skia.Paint(Color=skia.ColorSetARGB(126, 236, 228, 214), AntiAlias=True)
    ridge_hi = skia.Paint(Color=skia.ColorSetARGB(60, 255, 246, 228), AntiAlias=True)
    ridge_lo = skia.Paint(Color=skia.ColorSetARGB(82, 12, 10, 12), AntiAlias=True)
    motif = band_style % 5

    if motif == 0:
        # Raised heritage leather hub ribs + gold-foil title plate
        for ry_k in (0.14, 0.44, 0.72, 0.86):
            ry = by + bh * ry_k
            rh = max(1.0, 1.6 * sc)
            c.drawRect(skia.Rect.MakeXYWH(bx, ry, bw, rh * 0.6), ridge_hi)
            c.drawRect(skia.Rect.MakeXYWH(bx, ry + rh * 0.6, bw, rh), ridge_lo)
        c.drawRoundRect(
            skia.Rect.MakeXYWH(bx + bw * 0.16, by + bh * 0.22, bw * 0.68, max(3.5, bh * 0.14)),
            1.0 * sc, 1.0 * sc, skia.Paint(Color=skia.ColorSetARGB(128, 166, 62, 54), AntiAlias=True),
        )
        c.drawRect(skia.Rect.MakeXYWH(bx + bw * 0.24, by + bh * 0.27, bw * 0.52, max(1.0, 1.5 * sc)), gold_p)
    elif motif == 1:
        # Minimalist linen double hairline fillets + embossed crest dot
        fh = max(0.9, 1.3 * sc)
        c.drawRect(skia.Rect.MakeXYWH(bx + bw * 0.14, by + bh * 0.11, bw * 0.72, fh), gold_p)
        c.drawRect(skia.Rect.MakeXYWH(bx + bw * 0.14, by + bh * 0.15, bw * 0.72, fh), gold_p)
        c.drawRect(skia.Rect.MakeXYWH(bx + bw * 0.14, by + bh * 0.87, bw * 0.72, fh), gold_p)
        c.drawCircle(bx + bw * 0.5, by + bh * 0.34, max(1.2, min(bw * 0.16, 2.6 * sc)), gold_p)
    elif motif == 2:
        # Quarter-bound collector spine with subtle dark leather crown/foot wrap + framed label
        c.drawRect(skia.Rect.MakeXYWH(bx, by, bw, bh * 0.16), skia.Paint(Color=skia.ColorSetARGB(68, 24, 20, 18), AntiAlias=True))
        c.drawRect(skia.Rect.MakeXYWH(bx, by + bh * 0.84, bw, bh * 0.16), skia.Paint(Color=skia.ColorSetARGB(68, 24, 20, 18), AntiAlias=True))
        c.drawRoundRect(
            skia.Rect.MakeXYWH(bx + bw * 0.18, by + bh * 0.24, bw * 0.64, max(4.5, bh * 0.16)),
            1.0 * sc, 1.0 * sc, ivory_p,
        )
    elif motif == 3:
        # Modernist gallery monograph: minimalist title band + foot colophon tick
        c.drawRect(skia.Rect.MakeXYWH(bx + bw * 0.14, by + bh * 0.19, bw * 0.72, max(4.0, bh * 0.12)), gold_p)
        c.drawRect(skia.Rect.MakeXYWH(bx + bw * 0.32, by + bh * 0.84, bw * 0.36, max(1.4, 2.2 * sc)), ivory_p)
    else:
        # Boxed slipcase / embossed upper frame rule
        c.drawRect(
            skia.Rect.MakeXYWH(bx + bw * 0.18, by + bh * 0.16, bw * 0.64, max(5.5, bh * 0.22)),
            skia.Paint(Color=skia.ColorSetARGB(120, 224, 198, 142), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.8, 1.1 * sc), AntiAlias=True),
        )
        c.drawRect(skia.Rect.MakeXYWH(bx + bw * 0.28, by + bh * 0.24, bw * 0.44, max(1.3, 1.8 * sc)), ivory_p)


def _draw_study_horizontal_stack(
    c: skia.Canvas, sx: float, shelf_y: float, stack_w: float, max_h: float, sc: float, seed: int,
) -> Tuple[float, float, float]:
    """Draws 2-3 substantial flat coffee-table volumes resting flush on `shelf_y`, returning `(top_y, top_width, top_center_x)`."""
    n_books = 2 + (seed % 2)
    cur_y = shelf_y
    top_w = stack_w
    top_cx = sx + stack_w * 0.5
    horiz_palette = _BOOK_SPINE_PALETTE[1:]
    c.drawOval(
        skia.Rect.MakeXYWH(sx - 3.0 * sc, shelf_y - 2.0 * sc, stack_w + 6.0 * sc, 4.0 * sc),
        skia.Paint(Color=skia.ColorSetARGB(120, 8, 7, 9), AntiAlias=True),
    )
    for k in range(n_books):
        bw = stack_w * (1.0 - k * 0.085)
        bh = min(max_h * 0.21, (14.5 + ((seed + k * 2) % 3) * 3.2) * sc)
        max_shift = max(0.0, (stack_w - bw) * 0.32)
        shift_dir = 1.0 if ((seed + k) % 2 == 0) else -1.0
        bx = sx + (stack_w - bw) * 0.5 + shift_dir * max_shift
        by = cur_y - bh
        col = horiz_palette[(seed + k * 2) % len(horiz_palette)]
        cover_t = max(2.2, bh * 0.21)
        spine_left = ((seed + k) % 2 == 0)
        spine_w = max(7.0 * sc, bw * 0.16)

        c.drawRect(skia.Rect.MakeXYWH(bx, by, bw, bh), skia.Paint(Color=skia.ColorSetARGB(245, *col), AntiAlias=True))
        px0 = (bx + spine_w) if spine_left else (bx + 2.5 * sc)
        pw = max(6.0, bw - spine_w - 2.5 * sc)
        py0 = by + cover_t
        ph = max(3.0, bh - 2.0 * cover_t)
        # Shaded recessed paper fore-edge with upper cover shadow lip
        pg_g = skia.GradientShader.MakeLinear(
            points=[(px0, py0), (px0, py0 + ph)],
            colors=[skia.ColorSetARGB(240, 174, 166, 152), skia.ColorSetARGB(240, 234, 226, 210), skia.ColorSetARGB(240, 198, 190, 176)],
            positions=[0.0, 0.45, 1.0],
        )
        c.drawRect(skia.Rect.MakeXYWH(px0, py0, pw, ph), skia.Paint(Shader=pg_g, AntiAlias=True))
        for p_frac in (0.40, 0.62):
            c.drawLine(px0, by + bh * p_frac, px0 + pw, by + bh * p_frac, skia.Paint(Color=skia.ColorSetARGB(44, 118, 108, 96), StrokeWidth=max(0.5, 0.7 * sc)))
        # Top cover bevel catchlight & spine foil accent
        c.drawLine(bx, by + 0.9 * sc, bx + bw, by + 0.9 * sc, skia.Paint(Color=skia.ColorSetARGB(82, 255, 248, 236), StrokeWidth=max(0.8, 1.1 * sc)))
        sp_cx = (bx + spine_w * 0.5) if spine_left else (bx + bw - spine_w * 0.5)
        c.drawRect(skia.Rect.MakeXYWH(sp_cx - 1.2 * sc, by + cover_t + 1.0 * sc, 2.4 * sc, max(2.0, ph - 2.0 * sc)), skia.Paint(Color=skia.ColorSetARGB(130, 222, 188, 122), AntiAlias=True))
        if k > 0:
            c.drawRect(skia.Rect.MakeXYWH(bx, cur_y - 2.0 * sc, bw, 2.0 * sc), skia.Paint(Color=skia.ColorSetARGB(105, 10, 8, 10), AntiAlias=True))
        cur_y = by
        top_w = bw
        top_cx = bx + bw * 0.5
    return cur_y, top_w, top_cx


def _draw_study_decor_object(
    c: skia.Canvas, cx: float, base_y: float, max_w: float, max_h: float, sc: float, kind: str,
) -> None:
    """Renders subtle museum-grade architectural shelf decor (vase, brass orb, framed print, or sage planter)."""
    sh_p = skia.Paint(Color=skia.ColorSetARGB(72, 12, 10, 12), AntiAlias=True)
    c.drawOval(skia.Rect.MakeXYWH(cx - max_w * 0.36, base_y - 2.2 * sc, max_w * 0.72, 4.4 * sc), sh_p)
    if kind == "ceramic_vase":
        # Sculpted stoneware amphora with base foot ring, curved belly, flared collar lip & recessed mouth
        vh = min(max_h * 0.64, max_w * 1.20)
        vw = min(max_w * 0.72, vh * 0.64)
        neck_w = vw * 0.34
        lip_w = vw * 0.44
        foot_w = vw * 0.56
        body = skia.Path()
        body.moveTo(cx - foot_w * 0.5, base_y)
        body.lineTo(cx - foot_w * 0.54, base_y - vh * 0.05)
        body.cubicTo(cx - vw * 0.58, base_y - vh * 0.28, cx - vw * 0.46, base_y - vh * 0.64, cx - neck_w * 0.5, base_y - vh * 0.82)
        body.lineTo(cx - lip_w * 0.5, base_y - vh * 0.96)
        body.lineTo(cx - lip_w * 0.5, base_y - vh)
        body.lineTo(cx + lip_w * 0.5, base_y - vh)
        body.lineTo(cx + lip_w * 0.5, base_y - vh * 0.96)
        body.lineTo(cx + neck_w * 0.5, base_y - vh * 0.82)
        body.cubicTo(cx + vw * 0.46, base_y - vh * 0.64, cx + vw * 0.58, base_y - vh * 0.28, cx + foot_w * 0.54, base_y - vh * 0.05)
        body.lineTo(cx + foot_w * 0.5, base_y)
        body.close()
        g = skia.GradientShader.MakeLinear(
            points=[(cx - vw * 0.5, base_y - vh), (cx + vw * 0.5, base_y)],
            colors=[skia.ColorSetARGB(248, 228, 218, 202), skia.ColorSetARGB(248, 182, 170, 152), skia.ColorSetARGB(248, 114, 104, 92)],
            positions=[0.0, 0.52, 1.0],
        )
        c.drawPath(body, skia.Paint(Shader=g, AntiAlias=True))
        # Recessed mouth opening & soft neck collar shadow
        mouth_h = max(2.2, vh * 0.065)
        c.drawOval(skia.Rect.MakeXYWH(cx - lip_w * 0.42, base_y - vh - mouth_h * 0.35, lip_w * 0.84, mouth_h), skia.Paint(Color=skia.ColorSetARGB(230, 52, 46, 42), AntiAlias=True))
        c.drawLine(cx - lip_w * 0.48, base_y - vh, cx + lip_w * 0.48, base_y - vh, skia.Paint(Color=skia.ColorSetARGB(150, 240, 232, 218), StrokeWidth=max(0.8, 1.1 * sc)))
        c.drawLine(cx - neck_w * 0.5, base_y - vh * 0.84, cx + neck_w * 0.5, base_y - vh * 0.84, skia.Paint(Color=skia.ColorSetARGB(60, 42, 36, 32), StrokeWidth=max(0.7, 1.0 * sc)))
    elif kind == "pedestal_bowl":
        # Sculptural stoneware pedestal bowl with collar stem, curved basin & recessed interior depth
        bw = min(max_w * 0.88, 50.0 * sc)
        bh = min(max_h * 0.44, bw * 0.64)
        foot_w = bw * 0.38
        foot_h = bh * 0.32
        foot_y = base_y - foot_h
        rim_y = base_y - bh
        bowl_g = skia.GradientShader.MakeLinear(
            points=[(cx - bw * 0.5, rim_y), (cx + bw * 0.5, base_y)],
            colors=[skia.ColorSetARGB(245, 214, 204, 190), skia.ColorSetARGB(245, 166, 156, 142), skia.ColorSetARGB(245, 108, 100, 90)],
            positions=[0.0, 0.55, 1.0],
        )
        foot_p = skia.Path()
        foot_p.moveTo(cx - foot_w * 0.58, base_y)
        foot_p.lineTo(cx - foot_w * 0.30, foot_y)
        foot_p.lineTo(cx + foot_w * 0.30, foot_y)
        foot_p.lineTo(cx + foot_w * 0.58, base_y)
        foot_p.close()
        c.drawPath(foot_p, skia.Paint(Shader=bowl_g, AntiAlias=True))
        bowl_p = skia.Path()
        bowl_p.moveTo(cx - bw * 0.50, rim_y + bh * 0.14)
        bowl_p.cubicTo(cx - bw * 0.48, base_y - foot_h * 0.62, cx - foot_w * 0.36, foot_y + 1.2 * sc, cx, foot_y + 1.2 * sc)
        bowl_p.cubicTo(cx + foot_w * 0.36, foot_y + 1.2 * sc, cx + bw * 0.48, base_y - foot_h * 0.62, cx + bw * 0.50, rim_y + bh * 0.14)
        bowl_p.close()
        c.drawPath(bowl_p, skia.Paint(Shader=bowl_g, AntiAlias=True))
        # Subtle shadow collar under basin join
        c.drawLine(cx - foot_w * 0.28, foot_y + 0.8 * sc, cx + foot_w * 0.28, foot_y + 0.8 * sc, skia.Paint(Color=skia.ColorSetARGB(90, 22, 18, 16), StrokeWidth=max(0.8, 1.2 * sc)))
        rim_h = max(3.5, bh * 0.24)
        c.drawOval(skia.Rect.MakeXYWH(cx - bw * 0.50, rim_y, bw, rim_h), skia.Paint(Color=skia.ColorSetARGB(235, 86, 78, 70), AntiAlias=True))
        c.drawOval(skia.Rect.MakeXYWH(cx - bw * 0.50, rim_y, bw, rim_h), skia.Paint(Color=skia.ColorSetARGB(155, 232, 224, 210), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.9, 1.3 * sc), AntiAlias=True))
    elif kind == "framed_art":
        fw = min(max_w * 0.90, max_h * 0.68)
        fh = min(max_h * 0.78, fw * 1.24)
        fx, fy = cx - fw * 0.5, base_y - fh
        c.drawRect(skia.Rect.MakeXYWH(fx, fy, fw, fh), skia.Paint(Color=skia.ColorSetARGB(245, 42, 36, 32), AntiAlias=True))
        c.drawRect(skia.Rect.MakeXYWH(fx, fy, fw, fh), skia.Paint(Color=skia.ColorSetARGB(105, 174, 158, 138), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, 1.4 * sc), AntiAlias=True))
        ins = max(3.5, fw * 0.14)
        mx, my, mw, mh = fx + ins, fy + ins, fw - 2 * ins, fh - 2 * ins
        c.drawRect(skia.Rect.MakeXYWH(mx, my, mw, mh), skia.Paint(Color=skia.ColorSetARGB(238, 226, 220, 210), AntiAlias=True))
        # Inner mat bevel shadow + minimalist layered abstract horizon gallery print
        c.drawRect(skia.Rect.MakeXYWH(mx, my, mw, mh), skia.Paint(Color=skia.ColorSetARGB(65, 24, 22, 20), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.8, 1.1 * sc), AntiAlias=True))
        art_w, art_h = mw * 0.72, mh * 0.72
        ax0, ay0 = mx + (mw - art_w) * 0.5, my + (mh - art_h) * 0.5
        c.drawRect(skia.Rect.MakeXYWH(ax0, ay0, art_w, art_h), skia.Paint(Color=skia.ColorSetARGB(220, 208, 202, 192), AntiAlias=True))
        hill = skia.Path()
        hill.moveTo(ax0, ay0 + art_h)
        hill.lineTo(ax0, ay0 + art_h * 0.58)
        hill.quadTo(ax0 + art_w * 0.42, ay0 + art_h * 0.36, ax0 + art_w, ay0 + art_h * 0.54)
        hill.lineTo(ax0 + art_w, ay0 + art_h)
        hill.close()
        c.drawPath(hill, skia.Paint(Color=skia.ColorSetARGB(200, 88, 98, 94), AntiAlias=True))
        dune = skia.Path()
        dune.moveTo(ax0, ay0 + art_h)
        dune.lineTo(ax0, ay0 + art_h * 0.76)
        dune.quadTo(ax0 + art_w * 0.58, ay0 + art_h * 0.62, ax0 + art_w, ay0 + art_h * 0.78)
        dune.lineTo(ax0 + art_w, ay0 + art_h)
        dune.close()
        c.drawPath(dune, skia.Paint(Color=skia.ColorSetARGB(215, 58, 62, 70), AntiAlias=True))
        # Subtle glass glare diagonal across upper-left corner
        glare = skia.Path()
        glare.moveTo(mx, my)
        glare.lineTo(mx + mw * 0.55, my)
        glare.lineTo(mx, my + mh * 0.48)
        glare.close()
        c.drawPath(glare, skia.Paint(Color=skia.ColorSetARGB(24, 255, 252, 246), AntiAlias=True))
    elif kind == "stoneware_trio":
        # Sculpted bottle carafe + low tea vessel arranged cleanly on a beveled travertine tray
        tw = min(max_w * 0.88, 54.0 * sc)
        th = max(3.5, 5.0 * sc)
        c.drawRect(skia.Rect.MakeXYWH(cx - tw * 0.5, base_y - th, tw, th), skia.Paint(Color=skia.ColorSetARGB(240, 152, 142, 128), AntiAlias=True))
        c.drawLine(cx - tw * 0.5, base_y - th, cx + tw * 0.5, base_y - th, skia.Paint(Color=skia.ColorSetARGB(110, 224, 214, 198), StrokeWidth=max(0.7, 1.0 * sc)))
        base_tray = base_y - th
        # Left tall stoneware decanter bottle with tapered shoulder & collared lip
        bx_v = cx - tw * 0.18
        bw_v = tw * 0.34
        bh_v = min(max_h * 0.62, max_w * 0.62)
        bot = skia.Path()
        bot.moveTo(bx_v - bw_v * 0.46, base_tray)
        bot.cubicTo(bx_v - bw_v * 0.52, base_tray - bh_v * 0.36, bx_v - bw_v * 0.44, base_tray - bh_v * 0.62, bx_v - bw_v * 0.18, base_tray - bh_v * 0.78)
        bot.lineTo(bx_v - bw_v * 0.22, base_tray - bh_v)
        bot.lineTo(bx_v + bw_v * 0.22, base_tray - bh_v)
        bot.lineTo(bx_v + bw_v * 0.18, base_tray - bh_v * 0.78)
        bot.cubicTo(bx_v + bw_v * 0.44, base_tray - bh_v * 0.62, bx_v + bw_v * 0.52, base_tray - bh_v * 0.36, bx_v + bw_v * 0.46, base_tray)
        bot.close()
        g_l = skia.GradientShader.MakeLinear(
            points=[(bx_v - bw_v * 0.5, base_tray - bh_v), (bx_v + bw_v * 0.5, base_tray)],
            colors=[skia.ColorSetARGB(245, 222, 214, 200), skia.ColorSetARGB(245, 168, 158, 144)],
        )
        c.drawPath(bot, skia.Paint(Shader=g_l, AntiAlias=True))
        # Right low matte-charcoal rounded tea pot vessel
        rx_v = cx + tw * 0.20
        rw_v = tw * 0.32
        rh_v = min(max_h * 0.36, max_w * 0.34)
        jug = skia.Path()
        jug.moveTo(rx_v - rw_v * 0.38, base_tray)
        jug.cubicTo(rx_v - rw_v * 0.54, base_tray - rh_v * 0.38, rx_v - rw_v * 0.44, base_tray - rh_v * 0.78, rx_v - rw_v * 0.26, base_tray - rh_v * 0.94)
        jug.lineTo(rx_v - rw_v * 0.30, base_tray - rh_v)
        jug.lineTo(rx_v + rw_v * 0.30, base_tray - rh_v)
        jug.lineTo(rx_v + rw_v * 0.26, base_tray - rh_v * 0.94)
        jug.cubicTo(rx_v + rw_v * 0.44, base_tray - rh_v * 0.78, rx_v + rw_v * 0.54, base_tray - rh_v * 0.38, rx_v + rw_v * 0.38, base_tray)
        jug.close()
        g_r = skia.GradientShader.MakeLinear(
            points=[(rx_v - rw_v * 0.5, base_tray - rh_v), (rx_v + rw_v * 0.5, base_tray)],
            colors=[skia.ColorSetARGB(245, 108, 102, 98), skia.ColorSetARGB(245, 52, 50, 48)],
        )
        c.drawPath(jug, skia.Paint(Shader=g_r, AntiAlias=True))
    else:  # muted sage botanical ceramic planter with cylindrical pot shading, rim & tapered botanical leaves
        pot_h = min(max_h * 0.36, 28.0 * sc)
        pot_w = min(max_w * 0.66, pot_h * 1.32)
        rim_y = base_y - pot_h * 0.92
        stem_p = skia.Paint(
            Color=skia.ColorSetARGB(235, 68, 84, 68),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(1.0, 1.5 * sc),
            StrokeCap=skia.Paint.kRound_Cap,
            AntiAlias=True,
        )
        leaves = ((-48, 0.36, 0.44, 0.26), (-18, 0.44, 0.62, 0.28), (14, 0.46, 0.66, 0.30), (44, 0.36, 0.46, 0.26), (-64, 0.32, 0.34, 0.24), (62, 0.32, 0.36, 0.24))
        leaf_cols = ((84, 102, 86), (104, 122, 102), (68, 86, 72))
        for ang_d, x_k, y_k, _ in leaves:
            rad_l = math.radians(-90 + ang_d)
            lx = cx + math.cos(rad_l) * pot_w * x_k
            ly = rim_y + math.sin(rad_l) * pot_h * y_k
            c.drawLine(cx + math.cos(rad_l) * pot_w * 0.12, base_y - pot_h * 0.85, float(lx), float(ly), stem_p)
        pot_g = skia.GradientShader.MakeLinear(
            points=[(cx - pot_w * 0.5, base_y - pot_h), (cx + pot_w * 0.5, base_y)],
            colors=[skia.ColorSetARGB(248, 222, 214, 198), skia.ColorSetARGB(248, 178, 168, 152), skia.ColorSetARGB(248, 124, 116, 104)],
            positions=[0.0, 0.55, 1.0],
        )
        pot_p = skia.Path()
        pot_p.moveTo(cx - pot_w * 0.42, base_y)
        pot_p.lineTo(cx - pot_w * 0.50, base_y - pot_h)
        pot_p.lineTo(cx + pot_w * 0.50, base_y - pot_h)
        pot_p.lineTo(cx + pot_w * 0.42, base_y)
        pot_p.close()
        c.drawPath(pot_p, skia.Paint(Shader=pot_g, AntiAlias=True))
        # Upper pot lip band + recessed dark soil shadow inside rim
        c.drawRect(skia.Rect.MakeXYWH(cx - pot_w * 0.51, base_y - pot_h, pot_w * 1.02, max(2.2, pot_h * 0.16)), skia.Paint(Shader=pot_g, AntiAlias=True))
        c.drawOval(skia.Rect.MakeXYWH(cx - pot_w * 0.42, base_y - pot_h - 1.5 * sc, pot_w * 0.84, 3.0 * sc), skia.Paint(Color=skia.ColorSetARGB(210, 48, 42, 36), AntiAlias=True))
        for li, (ang_d, x_k, y_k, rad_k) in enumerate(leaves):
            rad_l = math.radians(-90 + ang_d)
            lx = cx + math.cos(rad_l) * pot_w * x_k
            ly = rim_y + math.sin(rad_l) * pot_h * y_k
            lw_l, lh_l = pot_w * rad_k * 0.46, pot_h * rad_k * 1.05
            lp = skia.Path()
            lp.moveTo(0.0, lh_l)
            lp.cubicTo(-lw_l, lh_l * 0.25, -lw_l, -lh_l * 0.45, 0.0, -lh_l)
            lp.cubicTo(lw_l, -lh_l * 0.45, lw_l, lh_l * 0.25, 0.0, lh_l)
            lp.close()
            c.save()
            c.translate(float(lx), float(ly))
            c.rotate(float(ang_d * 0.72))
            c.drawPath(lp, skia.Paint(Color=skia.ColorSetARGB(238, *leaf_cols[li % len(leaf_cols)]), AntiAlias=True))
            c.restore()


def _populate_study_shelf(
    c: skia.Canvas, bay_x: float, shelf_y: float, bay_w: float, bay_h: float, sc: float, row_i: int, side_i: int,
) -> None:
    """Arranges curated book runs, leaning volumes, horizontal stacks, and museum objects inside one shelf bay."""
    pad = max(6.0, 9.0 * sc)
    x0, x1 = bay_x + pad, bay_x + bay_w - pad
    usable_w = max(24.0, x1 - x0)
    max_bh = bay_h * 0.74
    seed = row_i * 7 + side_i * 19
    # Non-repeating 5-row compositional choreography per bookcase side
    side_modes = ((0, 1, 2, 3, 4), (3, 0, 4, 1, 2))
    layout_mode = side_modes[side_i % 2][row_i % 5]

    def _draw_book_run(rx0: float, rx1: float, b_start: int, lean_end: bool = False) -> None:
        cx = rx0
        bi = b_start
        open_left = (rx0 > x0 + 6.0 * sc)
        open_right = (rx1 < x1 - 6.0 * sc)
        be_t = max(3.0, 4.2 * sc)
        be_foot = 9.0 * sc
        be_h = max_bh * 0.44
        be_p = skia.Paint(Color=skia.ColorSetARGB(245, 58, 48, 40), AntiAlias=True)
        be_edge_p = skia.Paint(Color=skia.ColorSetARGB(195, 198, 162, 102), StrokeWidth=max(0.9, 1.2 * sc), AntiAlias=True)

        # Grounded shelf ambient occlusion strip directly under book cluster
        c.drawRect(
            skia.Rect.MakeXYWH(rx0, shelf_y - 2.4 * sc, max(2.0, rx1 - rx0), 3.2 * sc),
            skia.Paint(Color=skia.ColorSetARGB(105, 8, 7, 9), AntiAlias=True),
        )
        # Support open left start of a mid-shelf cluster with a dark-bronze & brass beveled L-bookend
        if open_left and (rx1 - rx0) > 34.0 * sc:
            c.drawRect(skia.Rect.MakeXYWH(cx - be_foot + be_t, shelf_y - max(2.4, 3.2 * sc), be_foot, max(2.4, 3.2 * sc)), be_p)
            c.drawRect(skia.Rect.MakeXYWH(cx, shelf_y - be_h, be_t, be_h), be_p)
            c.drawLine(cx + 0.5 * sc, shelf_y - be_h, cx + 0.5 * sc, shelf_y, be_edge_p)
            cx += be_t + 0.8 * sc

        # Substantial studio book thicknesses (20-34px) instead of skinny paper strips
        right_limit = rx1 - (be_foot if (open_right and not lean_end) else 0.0)
        bw_table = (22.0, 31.0, 19.5, 26.5, 34.0, 21.0, 28.5, 24.0, 32.5)
        bh_table = (0.72, 0.88, 0.68, 0.94, 0.78, 0.66, 0.90, 0.82, 0.72, 0.95, 0.70)
        drew_lean = False
        while cx < right_limit - 18.0 * sc:
            gap = (0.4 if (bi % 4 == 0) else (1.3 if (bi % 4 == 2) else 0.8)) * sc
            bw_nom = bw_table[(bi * 3 + seed) % len(bw_table)] * sc
            rem_w = right_limit - cx
            if rem_w < 17.5 * sc:
                break
            bw = rem_w - 1.2 * sc if rem_w < (bw_nom + 17.5 * sc) and rem_w <= 36.0 * sc else min(rem_w - 1.8 * sc, bw_nom)
            if bw < 17.5 * sc:
                break
            bh = min(max_bh, max_bh * bh_table[(bi * 5 + seed) % len(bh_table)])
            col = _BOOK_SPINE_PALETTE[bi % len(_BOOK_SPINE_PALETTE)]
            if lean_end and bw >= 19.0 * sc and (right_limit - (cx + bw)) < 26.0 * sc and cx > rx0 + 28.0 * sc:
                # Natural shallow lean (-5.5 deg) touching upright book cleanly with grounded wedge shadow
                ang_deg = -5.5
                sin_a, cos_a = math.sin(math.radians(abs(ang_deg))), math.cos(math.radians(abs(ang_deg)))
                x_support = cx - gap
                piv_x = x_support + bh * sin_a + 1.0 * sc
                sink_y = bw * sin_a * 0.90
                if piv_x + bw * cos_a <= right_limit:
                    wedge = skia.Path()
                    wedge.moveTo(x_support - 1.0 * sc, shelf_y)
                    wedge.lineTo(x_support - 1.0 * sc, shelf_y - bh * 0.85)
                    wedge.lineTo(piv_x + 2.0 * sc, shelf_y)
                    wedge.close()
                    c.drawPath(wedge, skia.Paint(Color=skia.ColorSetARGB(95, 10, 8, 10), AntiAlias=True))
                    c.save()
                    c.clipRect(skia.Rect.MakeXYWH(bay_x, shelf_y - bay_h, bay_w, bay_h))
                    c.translate(float(piv_x), float(shelf_y + sink_y))
                    c.rotate(ang_deg)
                    c.drawRect(skia.Rect.MakeXYWH(0.0, -bh, bw, bh + sink_y * 1.4), skia.Paint(Color=skia.ColorSetARGB(245, *col), AntiAlias=True))
                    _draw_spine_bands(c, 0.0, -bh, bw, bh, sc, bi)
                    c.restore()
                    drew_lean = True
                break
            r_top = min(2.0 * sc, bw * 0.14)
            bp = skia.Path()
            bp.moveTo(cx, shelf_y)
            bp.lineTo(cx, shelf_y - bh + r_top)
            bp.quadTo(cx, shelf_y - bh, cx + r_top, shelf_y - bh)
            bp.lineTo(cx + bw - r_top, shelf_y - bh)
            bp.quadTo(cx + bw, shelf_y - bh, cx + bw, shelf_y - bh + r_top)
            bp.lineTo(cx + bw, shelf_y)
            bp.close()
            c.drawPath(bp, skia.Paint(Color=skia.ColorSetARGB(245, *col), AntiAlias=True))
            _draw_spine_bands(c, cx, shelf_y - bh, bw, bh, sc, bi)
            cx += bw + gap
            bi += 1
        # Architectural L-bookend supporting open right end only when away from right bookcase wall
        if (not drew_lean) and open_right and (cx > rx0 + 26.0 * sc) and (cx + be_foot <= rx1 + 1.0 * sc):
            be_x = cx - 0.5 * sc
            be_w = min(be_foot, rx1 - be_x)
            c.drawRect(skia.Rect.MakeXYWH(be_x, shelf_y - be_h, be_t, be_h), be_p)
            c.drawLine(be_x + be_t - 0.5 * sc, shelf_y - be_h, be_x + be_t - 0.5 * sc, shelf_y, be_edge_p)
            c.drawRect(skia.Rect.MakeXYWH(be_x, shelf_y - max(2.4, 3.2 * sc), be_w, max(2.4, 3.2 * sc)), be_p)

    decor_kinds = ("ceramic_vase", "pedestal_bowl", "framed_art", "planter", "stoneware_trio")
    stack_decor = ("ceramic_vase", "pedestal_bowl", "planter", "stoneware_trio")
    obj_kind = decor_kinds[(row_i + side_i * 3) % len(decor_kinds)]
    stack_obj_kind = stack_decor[(row_i + side_i * 3) % len(stack_decor)]
    if layout_mode == 0:
        split = x0 + usable_w * 0.62
        _draw_book_run(x0, split, seed, lean_end=True)
        stack_w = min(usable_w * 0.34, x1 - split - 4.0 * sc)
        if stack_w > 18.0 * sc:
            top_y, top_w, top_cx = _draw_study_horizontal_stack(c, x1 - stack_w, shelf_y, stack_w, bay_h, sc, seed + 3)
            avail_h = max(12.0, top_y - (shelf_y - bay_h * 0.90))
            _draw_study_decor_object(c, top_cx, top_y, top_w * 0.85, avail_h, sc, stack_obj_kind)
    elif layout_mode == 1:
        obj_w = usable_w * 0.34
        _draw_study_decor_object(c, x0 + obj_w * 0.48, shelf_y, obj_w * 0.92, bay_h * 0.82, sc, obj_kind)
        _draw_book_run(x0 + obj_w + 4.0 * sc, x1, seed + 2, lean_end=False)
    elif layout_mode == 2:
        split = x0 + usable_w * 0.46
        stack_w = min(usable_w * 0.42, split - x0)
        top_y, top_w, top_cx = _draw_study_horizontal_stack(c, x0 + 2.0 * sc, shelf_y, stack_w, bay_h, sc, seed + 5)
        avail_h = max(12.0, top_y - (shelf_y - bay_h * 0.90))
        _draw_study_decor_object(c, top_cx, top_y, top_w * 0.85, avail_h, sc, stack_obj_kind)
        _draw_book_run(x0 + stack_w + 10.0 * sc, x1, seed + 4, lean_end=True)
    elif layout_mode == 3:
        center_obj_w = usable_w * 0.34
        mid_x = x0 + (usable_w - center_obj_w) * 0.5
        _draw_book_run(x0, mid_x - 3.0 * sc, seed + 1, lean_end=False)
        _draw_study_decor_object(c, mid_x + center_obj_w * 0.5, shelf_y, center_obj_w * 0.92, bay_h * 0.84, sc, "framed_art")
        _draw_book_run(mid_x + center_obj_w + 3.0 * sc, x1, seed + 6, lean_end=True)
    else:
        split = x0 + usable_w * 0.65
        _draw_book_run(x0, split, seed + 4, lean_end=False)
        obj_w = x1 - split - 4.0 * sc
        if obj_w > 18.0 * sc:
            _draw_study_decor_object(c, x1 - obj_w * 0.5, shelf_y, obj_w * 0.92, bay_h * 0.80, sc, obj_kind)


class ArchitecturalStudioBackdrop(AnimatedBackground):
    """Stateless architectural studio room backdrop supporting full-frame and split-screen ``y_top`` modes."""

    def __init__(
        self,
        width: int,
        height: int,
        style: str = "executive_study",
        scale: Optional[float] = None,
        floor_ratio: float = 0.785,
        key_color: Optional[Tuple[int, int, int]] = None,
        rim_color: Optional[Tuple[int, int, int]] = None,
        wall_tint: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        super().__init__(width, height, scale=scale)
        norm = str(style or "executive_study").strip().lower()
        self.style = norm if norm in ARCHITECTURAL_STUDIO_STYLES else "executive_study"
        self.floor_ratio = max(0.55, min(0.95, float(floor_ratio)))
        self.key_color = tuple(key_color[:3]) if key_color is not None else None
        self.rim_color = tuple(rim_color[:3]) if rim_color is not None else None
        self.wall_tint = tuple(wall_tint[:3]) if wall_tint is not None else None
        self._baked_wall: skia.Image = self._bake_architecture()

    def _bake_ivory_studio(self, c: skia.Canvas, w: float, h: float, sc: float) -> None:
        wall_g = skia.GradientShader.MakeRadial(
            center=(w * 0.42, h * 0.34),
            radius=max(w, h) * 0.78,
            colors=[
                skia.ColorSetARGB(255, 246, 242, 236),
                skia.ColorSetARGB(255, 224, 218, 208),
                skia.ColorSetARGB(255, 202, 194, 183),
            ],
            positions=[0.0, 0.55, 1.0],
        )
        c.drawRect(skia.Rect.MakeWH(w, h), skia.Paint(Shader=wall_g))

        panel_dark = skia.Paint(
            Color=skia.ColorSetARGB(120, 182, 174, 162),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(1.0, 2.0 * sc),
            AntiAlias=True,
        )
        panel_hi = skia.Paint(
            Color=skia.ColorSetARGB(165, 255, 253, 249),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(0.8, 1.5 * sc),
            AntiAlias=True,
        )
        y_rail = h * (self.floor_ratio - 0.065)
        for px, pw in ((w * 0.05, w * 0.25), (w * 0.70, w * 0.25), (w * 0.33, w * 0.34)):
            c.drawRect(skia.Rect.MakeXYWH(px, h * 0.07, pw, h * 0.61), panel_dark)
            c.drawRect(skia.Rect.MakeXYWH(px + 2.0 * sc, h * 0.07 + 2.0 * sc, pw - 4.0 * sc, h * 0.61 - 4.0 * sc), panel_hi)

        c.drawLine(0.0, y_rail, w, y_rail, skia.Paint(Color=skia.ColorSetARGB(150, 178, 170, 158), StrokeWidth=max(1.2, 3.0 * sc)))
        c.drawLine(0.0, y_rail + 2.5 * sc, w, y_rail + 2.5 * sc, skia.Paint(Color=skia.ColorSetARGB(180, 255, 252, 246), StrokeWidth=max(0.8, 1.5 * sc)))

        c.save()
        chair_p = skia.Paint(
            Color=skia.ColorSetARGB(95, 235, 229, 218),
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(2.0, 14.0 * sc)),
            AntiAlias=True,
        )
        c.drawRoundRect(skia.Rect.MakeXYWH(-w * 0.06, h * 0.56, w * 0.34, h * 0.25), 55.0 * sc, 55.0 * sc, chair_p)
        c.restore()

        sun_g = skia.GradientShader.MakeLinear(
            points=[(0.0, 0.0), (w * 0.78, h * 0.72)],
            colors=[
                skia.ColorSetARGB(82, 255, 250, 238),
                skia.ColorSetARGB(28, 255, 248, 234),
                skia.ColorSetARGB(0, 255, 248, 234),
            ],
            positions=[0.0, 0.45, 1.0],
        )
        c.drawRect(skia.Rect.MakeWH(w, h), skia.Paint(Shader=sun_g))

        y_fl = h * self.floor_ratio
        fl_g = skia.GradientShader.MakeLinear(
            points=[(0.0, y_fl), (0.0, h)],
            colors=[skia.ColorSetARGB(255, 214, 195, 172), skia.ColorSetARGB(255, 186, 164, 138)],
        )
        c.drawRect(skia.Rect.MakeXYWH(0.0, y_fl, w, h - y_fl), skia.Paint(Shader=fl_g))
        c.drawLine(0.0, y_fl, w, y_fl, skia.Paint(Color=skia.ColorSetARGB(110, 152, 136, 116), StrokeWidth=max(1.0, 2.0 * sc)))

    def _bake_cosmic_halo(self, c: skia.Canvas, w: float, h: float, sc: float) -> None:
        base = self.wall_tint or (10, 14, 22)
        mid = (min(255, base[0] + 8), min(255, base[1] + 12), min(255, base[2] + 22))
        top = (min(255, base[0] + 4), min(255, base[1] + 6), min(255, base[2] + 12))
        bg_g = skia.GradientShader.MakeLinear(
            points=[(0.0, 0.0), (0.0, h)],
            colors=[
                skia.ColorSetARGB(255, *top),
                skia.ColorSetARGB(255, *mid),
                skia.ColorSetARGB(255, *base),
            ],
            positions=[0.0, 0.55, 1.0],
        )
        c.drawRect(skia.Rect.MakeWH(w, h), skia.Paint(Shader=bg_g))

        halo = skia.GradientShader.MakeRadial(
            center=(w * 0.50, h * 0.44),
            radius=max(w, h) * 0.50,
            colors=[
                skia.ColorSetARGB(225, 62, 86, 126),
                skia.ColorSetARGB(140, 36, 52, 82),
                skia.ColorSetARGB(0, *top),
            ],
            positions=[0.0, 0.48, 1.0],
        )
        c.drawCircle(w * 0.50, h * 0.44, max(w, h) * 0.52, skia.Paint(Shader=halo))

        y_fl = h * self.floor_ratio
        grid_p = skia.Paint(Color=skia.ColorSetARGB(22, 118, 168, 232), StrokeWidth=max(0.75, 1.0 * sc), AntiAlias=True)
        step = max(24.0, 48.0 * sc)
        gx = step
        while gx < w:
            c.drawLine(gx, 0.0, gx, y_fl, grid_p)
            gx += step
        gy = step
        while gy < y_fl:
            c.drawLine(0.0, gy, w, gy, grid_p)
            gy += step

        fl_g = skia.GradientShader.MakeLinear(
            points=[(0.0, y_fl), (0.0, h)],
            colors=[skia.ColorSetARGB(255, 22, 30, 48), skia.ColorSetARGB(255, max(4, base[0] - 1), max(6, base[1] - 1), max(10, base[2] - 1))],
        )
        c.drawRect(skia.Rect.MakeXYWH(0.0, y_fl, w, h - y_fl), skia.Paint(Shader=fl_g))
        accent = self.key_color or (234, 179, 8)
        c.drawLine(0.0, y_fl, w, y_fl, skia.Paint(Color=skia.ColorSetARGB(125, *accent), StrokeWidth=max(1.0, 1.8 * sc)))

    def _draw_study_walls(
        self, c: skia.Canvas, w: float, h: float, sc: float, y_fl: float,
        margin_x: float, alcove_w: float, case_top: float, plinth_top: float, plinth_h: float,
    ) -> None:
        """Draws warm Venetian gallery plaster walls, recessed frame moldings, architectural up/down sconces, wainscot, and skirting."""
        wall_g = skia.GradientShader.MakeLinear(
            points=[(0.0, 0.0), (0.0, y_fl)],
            colors=[
                skia.ColorSetARGB(255, 76, 73, 77),
                skia.ColorSetARGB(255, 96, 92, 95),
                skia.ColorSetARGB(255, 72, 69, 73),
            ],
            positions=[0.0, 0.44, 1.0],
        )
        c.drawRect(skia.Rect.MakeWH(w, y_fl), skia.Paint(Shader=wall_g))

        # Subtle architectural ceiling cove cornice spanning full room width + top drop shadow
        ceil_h = max(10.0 * sc, case_top * 0.62)
        c.drawRect(skia.Rect.MakeXYWH(0.0, 0.0, w, ceil_h), skia.Paint(Color=skia.ColorSetARGB(255, 52, 50, 54)))
        c.drawLine(0.0, ceil_h, w, ceil_h, skia.Paint(Color=skia.ColorSetARGB(105, 186, 176, 166), StrokeWidth=max(0.9, 1.5 * sc)))
        c.drawRect(
            skia.Rect.MakeXYWH(0.0, ceil_h, w, 14.0 * sc),
            skia.Paint(Shader=skia.GradientShader.MakeLinear(points=[(0.0, ceil_h), (0.0, ceil_h + 14.0 * sc)], colors=[skia.ColorSetARGB(95, 12, 11, 14), skia.ColorSetARGB(0, 12, 11, 14)])),
        )

        # Architectural wall paneling & wainscot connecting seamlessly between bookcases
        ctr_l, ctr_r = margin_x + alcove_w, w - margin_x - alcove_w
        ctr_w = ctr_r - ctr_l
        if ctr_w > 10.0:
            # Recessed architectural gallery frame molding on the center wall (breaks up flat plaster subtly behind presenter)
            upper_wall_h = plinth_top - case_top
            if upper_wall_h > 120.0 * sc and ctr_w > 120.0 * sc:
                m_mx = max(18.0 * sc, ctr_w * 0.052)
                m_mt = max(18.0 * sc, upper_wall_h * 0.04)
                m_x, m_y = ctr_l + m_mx, case_top + m_mt
                m_w, m_h = ctr_w - 2.0 * m_mx, upper_wall_h - 2.0 * m_mt
                c.drawRect(skia.Rect.MakeXYWH(m_x, m_y, m_w, m_h), skia.Paint(Color=skia.ColorSetARGB(42, 34, 32, 36), AntiAlias=True))
                c.drawRect(skia.Rect.MakeXYWH(m_x, m_y, m_w, m_h), skia.Paint(Color=skia.ColorSetARGB(95, 30, 28, 32), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.2, 2.0 * sc), AntiAlias=True))
                c.drawLine(m_x + 2.0 * sc, m_y + m_h - 1.5 * sc, m_x + m_w, m_y + m_h - 1.5 * sc, skia.Paint(Color=skia.ColorSetARGB(72, 178, 170, 160), StrokeWidth=max(0.8, 1.2 * sc)))
                in_m = max(12.0 * sc, m_w * 0.045)
                if m_w > in_m * 3.0 and m_h > in_m * 3.0:
                    c.drawRect(skia.Rect.MakeXYWH(m_x + in_m, m_y + in_m, m_w - 2.0 * in_m, m_h - 2.0 * in_m), skia.Paint(Color=skia.ColorSetARGB(65, 28, 26, 30), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.8, 1.2 * sc), AntiAlias=True))

                # Architectural matte-bronze & brushed-brass up/down cylinder sconces with directional wall-grazing light cones
                sconce_y = case_top + upper_wall_h * 0.295
                for sx in (ctr_l + max(26.0 * sc, ctr_w * 0.072), ctr_r - max(26.0 * sc, ctr_w * 0.072)):
                    cyl_w, cyl_h = 13.5 * sc, 46.0 * sc
                    top_lip_y, bot_lip_y = sconce_y - cyl_h * 0.5, sconce_y + cyl_h * 0.5

                    # Soft directional architectural light cones grazing the plaster above and below the fixture
                    c.save()
                    cone_up = skia.Path()
                    cone_up.moveTo(sx - cyl_w * 0.48, top_lip_y + 1.0 * sc)
                    cone_up.lineTo(sx - 64.0 * sc, top_lip_y - 165.0 * sc)
                    cone_up.lineTo(sx + 64.0 * sc, top_lip_y - 165.0 * sc)
                    cone_up.lineTo(sx + cyl_w * 0.48, top_lip_y + 1.0 * sc)
                    cone_up.close()
                    c.drawPath(cone_up, skia.Paint(
                        Shader=skia.GradientShader.MakeLinear(
                            points=[(sx, top_lip_y), (sx, top_lip_y - 165.0 * sc)],
                            colors=[skia.ColorSetARGB(122, 255, 232, 186), skia.ColorSetARGB(48, 250, 212, 156), skia.ColorSetARGB(0, 248, 206, 150)],
                            positions=[0.0, 0.44, 1.0],
                        ),
                        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(4.0, 15.0 * sc)),
                        AntiAlias=True,
                    ))

                    cone_dn = skia.Path()
                    cone_dn.moveTo(sx - cyl_w * 0.48, bot_lip_y - 1.0 * sc)
                    cone_dn.lineTo(sx - 54.0 * sc, bot_lip_y + 140.0 * sc)
                    cone_dn.lineTo(sx + 54.0 * sc, bot_lip_y + 140.0 * sc)
                    cone_dn.lineTo(sx + cyl_w * 0.48, bot_lip_y - 1.0 * sc)
                    cone_dn.close()
                    c.drawPath(cone_dn, skia.Paint(
                        Shader=skia.GradientShader.MakeLinear(
                            points=[(sx, bot_lip_y), (sx, bot_lip_y + 140.0 * sc)],
                            colors=[skia.ColorSetARGB(102, 255, 230, 182), skia.ColorSetARGB(36, 248, 208, 152), skia.ColorSetARGB(0, 245, 202, 146)],
                            positions=[0.0, 0.46, 1.0],
                        ),
                        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(4.0, 13.0 * sc)),
                        AntiAlias=True,
                    ))
                    # Warm intense aperture core bloom immediately above and below glass slits
                    for glow_y in (top_lip_y - 6.0 * sc, bot_lip_y + 6.0 * sc):
                        c.drawCircle(sx, glow_y, 24.0 * sc, skia.Paint(
                            Shader=skia.GradientShader.MakeRadial(
                                center=(sx, glow_y), radius=24.0 * sc,
                                colors=[skia.ColorSetARGB(95, 255, 238, 198), skia.ColorSetARGB(0, 255, 224, 174)],
                            ),
                            AntiAlias=True,
                        ))
                    c.restore()

                    # Wall-mount canopy shadow & brushed-brass backplate rosette
                    c.drawCircle(sx + 1.5 * sc, sconce_y + 3.0 * sc, 9.5 * sc, skia.Paint(
                        Color=skia.ColorSetARGB(90, 12, 10, 12),
                        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(2.0, 5.0 * sc)),
                        AntiAlias=True,
                    ))
                    c.drawCircle(sx, sconce_y, 8.5 * sc, skia.Paint(Color=skia.ColorSetARGB(245, 92, 74, 54), AntiAlias=True))
                    c.drawCircle(sx, sconce_y, 8.5 * sc, skia.Paint(Color=skia.ColorSetARGB(185, 226, 192, 126), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.9, 1.3 * sc), AntiAlias=True))

                    # Drop shadow cast slightly behind & down from cylinder barrel
                    c.drawRoundRect(
                        skia.Rect.MakeXYWH(sx - cyl_w * 0.5 + 1.8 * sc, top_lip_y + 3.0 * sc, cyl_w, cyl_h),
                        2.5 * sc, 2.5 * sc,
                        skia.Paint(Color=skia.ColorSetARGB(105, 10, 9, 11), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(2.0, 4.5 * sc)), AntiAlias=True),
                    )
                    # Sculpted matte dark-bronze vertical cylinder barrel with cylindrical specular shading
                    barrel_g = skia.GradientShader.MakeLinear(
                        points=[(sx - cyl_w * 0.5, sconce_y), (sx + cyl_w * 0.5, sconce_y)],
                        colors=[skia.ColorSetARGB(252, 48, 41, 37), skia.ColorSetARGB(252, 98, 84, 72), skia.ColorSetARGB(252, 38, 33, 30)],
                        positions=[0.0, 0.36, 1.0],
                    )
                    c.drawRoundRect(skia.Rect.MakeXYWH(sx - cyl_w * 0.5, top_lip_y, cyl_w, cyl_h), 2.5 * sc, 2.5 * sc, skia.Paint(Shader=barrel_g, AntiAlias=True))
                    # Brighter warm frosted glass diffuser rims at top & bottom + brushed-brass mid collar ring
                    c.drawRect(skia.Rect.MakeXYWH(sx - cyl_w * 0.44, top_lip_y - 1.2 * sc, cyl_w * 0.88, 4.0 * sc), skia.Paint(Color=skia.ColorSetARGB(255, 255, 245, 214), AntiAlias=True))
                    c.drawRect(skia.Rect.MakeXYWH(sx - cyl_w * 0.44, bot_lip_y - 2.8 * sc, cyl_w * 0.88, 4.0 * sc), skia.Paint(Color=skia.ColorSetARGB(252, 255, 242, 206), AntiAlias=True))
                    c.drawRect(skia.Rect.MakeXYWH(sx - cyl_w * 0.52, sconce_y - 1.6 * sc, cyl_w * 1.04, 3.2 * sc), skia.Paint(Color=skia.ColorSetARGB(245, 218, 182, 114), AntiAlias=True))

            # Architectural wainscot paneling & stepped baseboard connecting seamlessly between left & right bookcases
            c.drawRect(
                skia.Rect.MakeXYWH(ctr_l, plinth_top, ctr_w, plinth_h),
                skia.Paint(Color=skia.ColorSetARGB(255, 50, 49, 54)),
            )
            rail_h = max(5.5, 7.0 * sc)
            c.drawRect(skia.Rect.MakeXYWH(ctr_l, plinth_top, ctr_w, rail_h), skia.Paint(Color=skia.ColorSetARGB(255, 68, 66, 71)))
            c.drawLine(ctr_l, plinth_top, ctr_r, plinth_top, skia.Paint(Color=skia.ColorSetARGB(135, 178, 170, 160), StrokeWidth=max(1.0, 1.6 * sc)))
            c.drawLine(ctr_l, plinth_top + rail_h, ctr_r, plinth_top + rail_h, skia.Paint(Color=skia.ColorSetARGB(115, 18, 17, 20), StrokeWidth=max(1.0, 1.5 * sc)))

            # Taller architectural shaker wainscot tiles extending cleanly to the floor (no separate grey baseboard stripe)
            bot_margin = max(6.0 * sc, plinth_h * 0.03)
            p_top = plinth_top + rail_h + max(8.0 * sc, plinth_h * 0.045)
            p_bot = y_fl - bot_margin
            p_h = p_bot - p_top
            n_pan = 2 if ctr_w < 340.0 * sc else 3
            pan_gap = max(12.0 * sc, ctr_w * 0.055)
            pan_w = (ctr_w - pan_gap * float(n_pan + 1)) / float(n_pan)
            if p_h > 14.0 and pan_w > 18.0:
                for pi in range(n_pan):
                    px = ctr_l + pan_gap + float(pi) * (pan_w + pan_gap)
                    c.drawRect(skia.Rect.MakeXYWH(px, p_top, pan_w, p_h), skia.Paint(Color=skia.ColorSetARGB(255, 43, 42, 47)))
                    c.drawRect(
                        skia.Rect.MakeXYWH(px, p_top, pan_w, min(p_h, 10.0 * sc)),
                        skia.Paint(Shader=skia.GradientShader.MakeLinear(points=[(0.0, p_top), (0.0, p_top + min(p_h, 10.0 * sc))], colors=[skia.ColorSetARGB(72, 12, 11, 13), skia.ColorSetARGB(0, 12, 11, 13)])),
                    )
                    c.drawRect(skia.Rect.MakeXYWH(px, p_top, pan_w, p_h), skia.Paint(Color=skia.ColorSetARGB(92, 20, 19, 22), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, 1.6 * sc), StrokeJoin=skia.Paint.kMiter_Join, AntiAlias=False))
                    c.drawLine(px, p_bot + 0.8 * sc, px + pan_w, p_bot + 0.8 * sc, skia.Paint(Color=skia.ColorSetARGB(88, 152, 144, 136), StrokeWidth=max(0.8, 1.2 * sc)))

    def _draw_study_perspective_floor(
        self, c: skia.Canvas, w: float, h: float, sc: float, y_fl: float, case_top: float,
        margin_x: float, alcove_w: float,
    ) -> None:
        """Renders 1-point perspective matte stone/charcoal-walnut floor tiles with exact projective seams and reflection."""
        fl_h = h - y_fl
        if fl_h <= 1.0:
            return
        vp_x = w * 0.50
        vp_y = y_fl - (y_fl - case_top) * 0.44
        dz_wall = max(12.0, y_fl - vp_y)

        c.save()
        c.clipRect(skia.Rect.MakeXYWH(0.0, y_fl, w, fl_h))
        fl_base_g = skia.GradientShader.MakeLinear(
            points=[(0.0, y_fl), (0.0, h)],
            colors=[skia.ColorSetARGB(255, 62, 54, 48), skia.ColorSetARGB(255, 36, 31, 28)],
        )
        c.drawRect(skia.Rect.MakeXYWH(0.0, y_fl, w, fl_h), skia.Paint(Shader=fl_base_g))

        # Exact uniform world-depth steps Z_k = 1.0 - k * dZ mapped by y_k = vp_y + dz_wall / Z_k
        dz_step = 0.082
        row_ys = [y_fl]
        z_cur = 1.0
        while True:
            z_next = z_cur - dz_step
            if z_next <= 0.16:
                break
            yk = vp_y + dz_wall / z_next
            row_ys.append(yk)
            z_cur = z_next
            if yk >= h + 4.0:
                break
        if row_ys[-1] < h:
            row_ys.append(h + 2.0)

        tile_w_wall = max(44.0 * sc, w * 0.095)
        n_cols_half = int(math.ceil((w * 0.5) / tile_w_wall)) + 6
        tile_tones = (
            (58, 50, 44), (53, 46, 40), (63, 55, 48), (50, 44, 39), (60, 52, 46),
        )
        grout_col_top = (28, 24, 21)
        spec_col = (146, 130, 114)

        for r_idx in range(len(row_ys) - 1):
            y0 = row_ys[r_idx]
            y1 = row_ys[r_idx + 1]
            s0 = (y0 - vp_y) / dz_wall
            s1 = (y1 - vp_y) / dz_wall
            stag = 0.5 if (r_idx % 2 == 1) else 0.0
            depth_t = max(0.0, min(1.0, (y0 - y_fl) / max(1.0, fl_h)))
            tile_alpha = int(round(190 + 55 * depth_t))

            for m in range(-n_cols_half, n_cols_half):
                u0 = (float(m) + stag) * tile_w_wall
                u1 = u0 + tile_w_wall
                x00 = vp_x + u0 * s0
                x10 = vp_x + u1 * s0
                x01 = vp_x + u0 * s1
                x11 = vp_x + u1 * s1
                if max(x10, x11) < -4.0 or min(x00, x01) > w + 4.0:
                    continue
                tone_idx = ((r_idx * 7) + (m * 13) + 100) % len(tile_tones)
                tr, tg, tb = tile_tones[tone_idx]
                # Slight natural front-to-back darkening so floor deepens cleanly toward camera
                fade = 1.0 - 0.34 * depth_t
                tp = skia.Path()
                tp.moveTo(float(x00), float(y0))
                tp.lineTo(float(x10), float(y0))
                tp.lineTo(float(x11), float(y1))
                tp.lineTo(float(x01), float(y1))
                tp.close()
                c.drawPath(
                    tp,
                    skia.Paint(
                        Color=skia.ColorSetARGB(tile_alpha, int(tr * fade), int(tg * fade), int(tb * fade)),
                        AntiAlias=True,
                    ),
                )
                # Matte architectural grout line + subtle catchlight along back edge of foreground tiles
                grout_a = int(round(90 + 75 * depth_t))
                c.drawPath(
                    tp,
                    skia.Paint(
                        Color=skia.ColorSetARGB(grout_a, *grout_col_top),
                        Style=skia.Paint.kStroke_Style,
                        StrokeWidth=max(0.8, (0.9 + 0.7 * depth_t) * sc),
                        AntiAlias=True,
                    ),
                )
                c.drawLine(
                    float(x00), float(y0 + 0.7 * sc), float(x10), float(y0 + 0.7 * sc),
                    skia.Paint(Color=skia.ColorSetARGB(int(round(28 * (1.0 - 0.3 * depth_t))), *spec_col), StrokeWidth=max(0.6, 0.9 * sc)),
                )

        # Subtle overhead studio floor sheen beneath presenter + soft cabinet floor reflection
        sheen = skia.GradientShader.MakeRadial(
            center=(w * 0.50, y_fl + fl_h * 0.22),
            radius=max(w * 0.45, fl_h * 0.9),
            colors=[skia.ColorSetARGB(42, 232, 212, 186), skia.ColorSetARGB(0, 232, 212, 186)],
        )
        c.drawRect(skia.Rect.MakeXYWH(0.0, y_fl, w, fl_h), skia.Paint(Shader=sheen))
        for bx_c in (margin_x, w - margin_x - alcove_w):
            c.drawRect(
                skia.Rect.MakeXYWH(bx_c, y_fl, alcove_w, min(fl_h, 24.0 * sc)),
                skia.Paint(
                    Shader=skia.GradientShader.MakeLinear(
                        points=[(0.0, y_fl), (0.0, y_fl + min(fl_h, 24.0 * sc))],
                        colors=[skia.ColorSetARGB(45, 92, 76, 62), skia.ColorSetARGB(0, 92, 76, 62)],
                    )
                ),
            )

        # Crisp wall-to-floor ambient occlusion & seam line
        ao_h = min(fl_h, 14.0 * sc)
        c.drawRect(
            skia.Rect.MakeXYWH(0.0, y_fl, w, ao_h),
            skia.Paint(Shader=skia.GradientShader.MakeLinear(points=[(0.0, y_fl), (0.0, y_fl + ao_h)], colors=[skia.ColorSetARGB(135, 10, 9, 10), skia.ColorSetARGB(0, 10, 9, 10)])),
        )
        c.drawLine(0.0, y_fl, w, y_fl, skia.Paint(Color=skia.ColorSetARGB(120, 148, 132, 114), StrokeWidth=max(0.9, 1.4 * sc)))
        c.restore()

    def _bake_executive_study(self, c: skia.Canvas, w: float, h: float, sc: float) -> None:
        """Renders Venetian plaster walls, recessed 5-shelf walnut bookcases, wainscot, and perspective floor tiles."""
        y_fl = h * self.floor_ratio
        alcove_w = min(w * 0.295, max(160.0 * sc, w * 0.285))
        margin_x = max(5.0 * sc, w * 0.008)
        case_top = h * 0.052
        plinth_h = max(40.0 * sc, (y_fl - case_top) * 0.165)
        plinth_top = y_fl - plinth_h

        self._draw_study_walls(c, w, h, sc, y_fl, margin_x, alcove_w, case_top, plinth_top, plinth_h)

        # Render full architectural bookcases with shallow optical depth-of-field blur
        case_surf = skia.Surface(int(w), int(h))
        cc = case_surf.getCanvas()
        case_h = y_fl - case_top
        frame_t = max(7.0 * sc, alcove_w * 0.048)
        crown_h = max(12.0 * sc, case_h * 0.026)
        upper_top = case_top + crown_h
        upper_h = plinth_top - upper_top
        n_bays = 5
        bay_h = upper_h / float(n_bays)
        shelf_t = max(4.2 * sc, bay_h * 0.055)

        for side_i, bx in enumerate((margin_x, w - margin_x - alcove_w)):
            # Outer ambient wall shadow behind bookcase frame
            dir_x = 1.0 if side_i == 0 else -1.0
            cc.drawRoundRect(
                skia.Rect.MakeXYWH(bx + dir_x * 6.0 * sc, case_top + 5.0 * sc, alcove_w, case_h),
                3.0 * sc, 3.0 * sc,
                skia.Paint(Color=skia.ColorSetARGB(120, 14, 13, 16), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(2.0, 8.0 * sc)), AntiAlias=True),
            )
            # Outer smoked-walnut millwork frame & dark recessed back interior
            cc.drawRect(skia.Rect.MakeXYWH(bx, case_top, alcove_w, case_h), skia.Paint(Color=skia.ColorSetARGB(255, 52, 42, 36), AntiAlias=True))
            bay_x = bx + frame_t
            bay_w = alcove_w - frame_t * 2.0
            back_g = skia.GradientShader.MakeLinear(
                points=[(bay_x, upper_top), (bay_x + bay_w, upper_top)],
                colors=[skia.ColorSetARGB(255, 28, 25, 26), skia.ColorSetARGB(255, 38, 34, 34), skia.ColorSetARGB(255, 28, 25, 26)],
                positions=[0.0, 0.5, 1.0],
            )
            cc.drawRect(skia.Rect.MakeXYWH(bay_x, upper_top, bay_w, upper_h), skia.Paint(Shader=back_g))

            # Subtle vertical architectural fluted wood stave lines inside the backing
            flute_step = max(7.0 * sc, bay_w / 14.0)
            fx = bay_x + flute_step
            flute_p = skia.Paint(Color=skia.ColorSetARGB(32, 0, 0, 0), StrokeWidth=max(0.8, 1.0 * sc))
            while fx < bay_x + bay_w - 2.0 * sc:
                cc.drawLine(fx, upper_top, fx, plinth_top, flute_p)
                fx += flute_step

            # Left/right inner stile depth shadow
            st_sh_w = min(10.0 * sc, bay_w * 0.05)
            cc.drawRect(
                skia.Rect.MakeXYWH(bay_x, upper_top, st_sh_w, upper_h),
                skia.Paint(Shader=skia.GradientShader.MakeLinear(points=[(bay_x, 0.0), (bay_x + st_sh_w, 0.0)], colors=[skia.ColorSetARGB(95, 8, 7, 9), skia.ColorSetARGB(0, 8, 7, 9)])),
            )
            cc.drawRect(
                skia.Rect.MakeXYWH(bay_x + bay_w - st_sh_w, upper_top, st_sh_w, upper_h),
                skia.Paint(Shader=skia.GradientShader.MakeLinear(points=[(bay_x + bay_w - st_sh_w, 0.0), (bay_x + bay_w, 0.0)], colors=[skia.ColorSetARGB(0, 8, 7, 9), skia.ColorSetARGB(95, 8, 7, 9)])),
            )

            # 5 illuminated showcase shelf bays with curated books & objects
            for row_i in range(n_bays):
                b_top = upper_top + row_i * bay_h
                b_bot = b_top + bay_h
                is_bottom_bay = (row_i == n_bays - 1)
                shelf_y = b_bot if is_bottom_bay else (b_bot - shelf_t)
                # Warm recessed amber LED cove strip glow washing softly downward inside each bay
                led_g = skia.GradientShader.MakeLinear(
                    points=[(bay_x, b_top), (bay_x, b_top + bay_h * 0.68)],
                    colors=[skia.ColorSetARGB(88, 255, 218, 168), skia.ColorSetARGB(24, 240, 198, 144), skia.ColorSetARGB(0, 240, 198, 144)],
                    positions=[0.0, 0.45, 1.0],
                )
                cc.drawRect(skia.Rect.MakeXYWH(bay_x, b_top, bay_w, bay_h * 0.68), skia.Paint(Shader=led_g))
                ao_g = skia.GradientShader.MakeLinear(
                    points=[(bay_x, b_top), (bay_x, b_top + 10.0 * sc)],
                    colors=[skia.ColorSetARGB(120, 10, 8, 10), skia.ColorSetARGB(0, 10, 8, 10)],
                )
                cc.drawRect(skia.Rect.MakeXYWH(bay_x, b_top, bay_w, 10.0 * sc), skia.Paint(Shader=ao_g))

                # Draw shelf plank & warm bevel BEFORE books so objects rest squarely on top of the surface
                if not is_bottom_bay:
                    cc.drawRect(skia.Rect.MakeXYWH(bay_x, shelf_y, bay_w, shelf_t), skia.Paint(Color=skia.ColorSetARGB(255, 74, 58, 48), AntiAlias=True))
                    cc.drawLine(bay_x, shelf_y + 0.5 * sc, bay_x + bay_w, shelf_y + 0.5 * sc, skia.Paint(Color=skia.ColorSetARGB(125, 196, 168, 134), StrokeWidth=max(0.7, 1.1 * sc)))
                    cc.drawLine(bay_x, shelf_y + shelf_t * 0.65, bay_x + bay_w, shelf_y + shelf_t * 0.65, skia.Paint(Color=skia.ColorSetARGB(75, 214, 178, 114), StrokeWidth=max(0.6, 1.0 * sc)))

                _populate_study_shelf(cc, bay_x, shelf_y, bay_w, shelf_y - b_top, sc, row_i, side_i)

                # Subtle recessed under-shelf alcove shadow overlay across top edge of books/decor
                top_sh = skia.GradientShader.MakeLinear(
                    points=[(bay_x, b_top), (bay_x, b_top + 16.0 * sc)],
                    colors=[skia.ColorSetARGB(72, 8, 7, 10), skia.ColorSetARGB(0, 8, 7, 10)],
                )
                cc.drawRect(skia.Rect.MakeXYWH(bay_x, b_top, bay_w, 16.0 * sc), skia.Paint(Shader=top_sh))

            # Stepped crown cornice molding at top + brushed gold fillet + under-crown drop shadow
            cc.drawRect(
                skia.Rect.MakeXYWH(bx - 4.0 * sc, case_top, alcove_w + 8.0 * sc, crown_h * 0.60),
                skia.Paint(Color=skia.ColorSetARGB(255, 68, 55, 47), AntiAlias=True),
            )
            cc.drawRect(
                skia.Rect.MakeXYWH(bx - 1.5 * sc, case_top + crown_h * 0.60, alcove_w + 3.0 * sc, crown_h * 0.40),
                skia.Paint(Color=skia.ColorSetARGB(255, 56, 45, 38), AntiAlias=True),
            )
            cc.drawLine(bx - 4.0 * sc, case_top, bx + alcove_w + 4.0 * sc, case_top, skia.Paint(Color=skia.ColorSetARGB(120, 214, 190, 158), StrokeWidth=max(1.0, 1.5 * sc)))
            cc.drawLine(bx, upper_top - 1.0 * sc, bx + alcove_w, upper_top - 1.0 * sc, skia.Paint(Color=skia.ColorSetARGB(95, 214, 178, 114), StrokeWidth=max(0.8, 1.2 * sc)))

            # Outer wood stile edge highlights
            cc.drawRect(
                skia.Rect.MakeXYWH(bx, case_top, alcove_w, case_h),
                skia.Paint(Color=skia.ColorSetARGB(85, 194, 166, 134), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, 1.3 * sc), AntiAlias=True),
            )

        # Composite recessed bookshelf bays with shallow optical depth-of-field blur, then draw crisp 90-degree front millwork & gates
        dof_p = skia.Paint(
            ImageFilter=skia.ImageFilters.Blur(max(0.7, 1.05 * sc), max(0.7, 1.05 * sc)),
            AntiAlias=True,
        )
        c.drawImage(case_surf.makeImageSnapshot(), 0.0, 0.0, skia.SamplingOptions(skia.FilterMode.kLinear), dof_p)

        for side_i in range(2):
            bx_i = float(int(round(margin_x))) if side_i == 0 else float(int(round(w)) - int(round(margin_x)) - int(round(alcove_w)))
            alcove_w_i = float(int(round(alcove_w)))
            # Crisp 90-degree front wood stiles & outer cabinet frame
            c.drawRect(skia.Rect.MakeXYWH(bx_i, case_top, frame_t, case_h), skia.Paint(Color=skia.ColorSetARGB(255, 52, 42, 36)))
            c.drawRect(skia.Rect.MakeXYWH(bx_i + alcove_w_i - frame_t, case_top, frame_t, case_h), skia.Paint(Color=skia.ColorSetARGB(255, 52, 42, 36)))
            c.drawRect(
                skia.Rect.MakeXYWH(bx_i, case_top, alcove_w_i, case_h),
                skia.Paint(Color=skia.ColorSetARGB(85, 194, 166, 134), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, 1.3 * sc), StrokeJoin=skia.Paint.kMiter_Join),
            )

            # Lower built-in walnut credenza cabinet base: crisp 90-degree twin shaker gates extending cleanly down to floor
            ledge_h = max(6.5, 7.5 * sc)
            c.drawRect(skia.Rect.MakeXYWH(bx_i - 2.5 * sc, plinth_top, alcove_w_i + 5.0 * sc, ledge_h), skia.Paint(Color=skia.ColorSetARGB(255, 86, 68, 55)))
            c.drawLine(bx_i - 2.5 * sc, plinth_top, bx_i + alcove_w_i + 2.5 * sc, plinth_top, skia.Paint(Color=skia.ColorSetARGB(165, 224, 194, 154), StrokeWidth=max(1.0, 1.5 * sc)))
            c.drawRect(
                skia.Rect.MakeXYWH(bx_i, plinth_top + ledge_h, alcove_w_i, 10.0 * sc),
                skia.Paint(Shader=skia.GradientShader.MakeLinear(points=[(0.0, plinth_top + ledge_h), (0.0, plinth_top + ledge_h + 10.0 * sc)], colors=[skia.ColorSetARGB(135, 8, 7, 9), skia.ColorSetARGB(0, 8, 7, 9)])),
            )
            c.drawRect(
                skia.Rect.MakeXYWH(bx_i + frame_t, plinth_top + ledge_h, alcove_w_i - frame_t * 2.0, y_fl - (plinth_top + ledge_h)),
                skia.Paint(Color=skia.ColorSetARGB(255, 34, 27, 23)),
            )

            door_pad_i = float(int(round(max(6.0 * sc, frame_t * 0.85))))
            door_top_i = float(int(round(plinth_top + ledge_h + 5.0 * sc)))
            door_bot_margin = max(6.0 * sc, plinth_h * 0.03)
            door_h_i = float(max(16, int(round((y_fl - door_bot_margin) - door_top_i))))
            door_w_i = float(int(math.floor((alcove_w_i - door_pad_i * 3.0) * 0.5)))
            bar_w = float(max(2, int(round(4.0 * sc))))
            ins_raw = max(5.5, min(door_w_i, door_h_i) * 0.13)
            stile_pad = float(max(2, int(round((ins_raw - 1.0 - bar_w) * 0.5))))
            ins_d_i = bar_w + 2.0 * stile_pad + 1.0
            bar_h = float(max(18, int(round(max(18.0 * sc, door_h_i * 0.28)))))
            bar_y = float(int(round(door_top_i + door_h_i * 0.25)))

            if door_w_i > 12.0:
                for d_i in range(2):
                    dx = (bx_i + door_pad_i) if d_i == 0 else (bx_i + alcove_w_i - door_pad_i - door_w_i)
                    door_g = skia.GradientShader.MakeLinear(
                        points=[(dx, door_top_i), (dx + door_w_i, door_top_i + door_h_i)],
                        colors=[skia.ColorSetARGB(255, 62, 50, 42), skia.ColorSetARGB(255, 44, 35, 30)],
                    )
                    c.drawRect(skia.Rect.MakeXYWH(dx, door_top_i, door_w_i, door_h_i), skia.Paint(Shader=door_g, AntiAlias=False))
                    # Exact 1px inset outer door border inside [dx .. dx + door_w_i)
                    c.drawRect(
                        skia.Rect.MakeXYWH(dx + 0.5, door_top_i + 0.5, door_w_i - 1.0, door_h_i - 1.0),
                        skia.Paint(Color=skia.ColorSetARGB(105, 184, 154, 122), Style=skia.Paint.kStroke_Style, StrokeWidth=1.0, StrokeJoin=skia.Paint.kMiter_Join, AntiAlias=False),
                    )

                    ix, iy, iw, ih = dx + ins_d_i, door_top_i + ins_d_i, door_w_i - 2.0 * ins_d_i, door_h_i - 2.0 * ins_d_i
                    if iw > 8.0 and ih > 12.0:
                        c.drawRect(skia.Rect.MakeXYWH(ix, iy, iw, ih), skia.Paint(Color=skia.ColorSetARGB(255, 38, 31, 27), AntiAlias=False))
                        c.drawRect(
                            skia.Rect.MakeXYWH(ix, iy, iw, min(ih, 8.0 * sc)),
                            skia.Paint(Shader=skia.GradientShader.MakeLinear(points=[(0.0, iy), (0.0, iy + min(ih, 8.0 * sc))], colors=[skia.ColorSetARGB(85, 8, 7, 8), skia.ColorSetARGB(0, 8, 7, 8)])),
                        )
                        # Exact 1px inset inner panel border inside [ix .. ix + iw)
                        c.drawRect(
                            skia.Rect.MakeXYWH(ix + 0.5, iy + 0.5, iw - 1.0, ih - 1.0),
                            skia.Paint(Color=skia.ColorSetARGB(72, 168, 142, 112), Style=skia.Paint.kStroke_Style, StrokeWidth=1.0, StrokeJoin=skia.Paint.kMiter_Join, AntiAlias=False),
                        )

                    # Exact 0.00px equal wood pixel gap between outer border and inner border on both left and right doors
                    bar_x = (ix + iw + stile_pad) if d_i == 0 else (dx + 1.0 + stile_pad)

                    # Balanced subtle relief shadow directly beneath/around bar so neither side looks closer to its edge
                    c.drawRect(
                        skia.Rect.MakeXYWH(bar_x - 0.5, bar_y + max(1.0, round(1.5 * sc)), bar_w + 1.0, bar_h),
                        skia.Paint(Color=skia.ColorSetARGB(120, 8, 7, 9), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(1.0, 1.5 * sc))),
                    )
                    # Sleek uniform brushed-brass bar sampled identically across exact pixel bounds [bar_x .. bar_x + bar_w]
                    c.drawRect(
                        skia.Rect.MakeXYWH(bar_x, bar_y, bar_w, bar_h),
                        skia.Paint(Shader=skia.GradientShader.MakeLinear(
                            points=[(bar_x, bar_y), (bar_x + bar_w, bar_y)],
                            colors=[
                                skia.ColorSetARGB(255, 152, 122, 72),
                                skia.ColorSetARGB(255, 246, 222, 166),
                                skia.ColorSetARGB(255, 208, 172, 100),
                                skia.ColorSetARGB(255, 128, 98, 52),
                            ],
                            positions=[0.0, 0.30, 0.68, 1.0],
                        ), AntiAlias=False),
                    )
                    c.drawLine(bar_x, bar_y + 0.5, bar_x + bar_w, bar_y + 0.5, skia.Paint(Color=skia.ColorSetARGB(200, 255, 240, 198), StrokeWidth=1.0, AntiAlias=False))
                    c.drawLine(bar_x, bar_y + bar_h - 0.5, bar_x + bar_w, bar_y + bar_h - 0.5, skia.Paint(Color=skia.ColorSetARGB(165, 76, 58, 32), StrokeWidth=1.0, AntiAlias=False))

        self._draw_study_perspective_floor(c, w, h, sc, y_fl, case_top, margin_x, alcove_w)

    def _bake_architecture(self) -> skia.Image:
        bg_defaults = {
            "ivory_studio": (202, 194, 183),
            "cosmic_halo": self.wall_tint or (10, 14, 22),
            "executive_study": (52, 51, 56),
        }
        surf = _bake_dithered_backdrop(
            self.width,
            self.height,
            base_paint=None,
            bg_color=bg_defaults[self.style],
            dither=False,
        )
        c = surf.getCanvas()
        w, h = float(self.width), float(self.height)
        sc = max(0.35, float(self.scale))
        if self.style == "ivory_studio":
            self._bake_ivory_studio(c, w, h, sc)
        elif self.style == "cosmic_halo":
            self._bake_cosmic_halo(c, w, h, sc)
        else:
            self._bake_executive_study(c, w, h, sc)
        snap = _bake_dithered_backdrop(
            self.width,
            self.height,
            base_paint=skia.Paint(Shader=surf.makeImageSnapshot().makeShader(skia.SamplingOptions(skia.FilterMode.kLinear))),
            bg_color=bg_defaults[self.style],
            dither=True,
        )
        return snap.makeImageSnapshot()

    def draw(
        self,
        surface: Any,
        frame: int = 0,
        time_sec: Optional[float] = None,
        y_top: float = 0.0,
    ) -> None:
        """Draws the baked studio architecture plus subtle live key-light breathing."""
        canvas = surface.canvas if hasattr(surface, "canvas") else surface
        t = float(time_sec) if time_sec is not None else float(frame) / 30.0
        surf_w, surf_h = _resolve_surface_size(surface, self.width, self.height)
        w = float(surf_w)
        h = float(surf_h)
        span_h = max(120.0, h - float(y_top))
        pulse = 0.94 + 0.06 * math.sin(t * 1.1)

        if surf_w == self._baked_wall.width() and surf_h == self._baked_wall.height():
            canvas.drawImage(self._baked_wall, 0.0, 0.0)
        else:
            canvas.drawImageRect(
                self._baked_wall,
                skia.Rect.MakeWH(w, h),
                skia.SamplingOptions(skia.FilterMode.kLinear),
            )

        if self.style == "ivory_studio":
            kc = self.key_color or (255, 248, 232)
            rad = max(w, span_h) * 0.56
            lx, ly = w * 0.36, float(y_top) + span_h * 0.36
            wash = skia.GradientShader.MakeRadial(
                center=(lx, ly),
                radius=rad,
                colors=[
                    skia.ColorSetARGB(int(round(36 * pulse)), *kc),
                    skia.ColorSetARGB(0, *kc),
                ],
            )
            canvas.drawCircle(lx, ly, rad, skia.Paint(Shader=wash))
        elif self.style == "cosmic_halo":
            kc = self.key_color or (234, 179, 8)
            rc = self.rim_color or (56, 189, 248)
            rad_l = w * 0.45
            lx, ly = w * 0.16, float(y_top) + span_h * 0.34
            g_gold = skia.GradientShader.MakeRadial(
                center=(lx, ly), radius=rad_l,
                colors=[skia.ColorSetARGB(int(round(34 * pulse)), *kc), skia.ColorSetARGB(0, *kc)],
            )
            canvas.drawCircle(lx, ly, rad_l, skia.Paint(Shader=g_gold))
            rad_r = w * 0.42
            rx, ry = w * 0.85, float(y_top) + span_h * 0.32
            g_cyan = skia.GradientShader.MakeRadial(
                center=(rx, ry), radius=rad_r,
                colors=[skia.ColorSetARGB(int(round(36 * pulse)), *rc), skia.ColorSetARGB(0, *rc)],
            )
            canvas.drawCircle(rx, ry, rad_r, skia.Paint(Shader=g_cyan))
        else:
            kc = self.key_color or (255, 232, 198)
            rad = max(w * 0.85, span_h * 0.72)
            lx, ly = w * 0.50, float(y_top) + span_h * 0.38
            sconce = skia.GradientShader.MakeRadial(
                center=(lx, ly),
                radius=rad,
                colors=[
                    skia.ColorSetARGB(int(round(28 * pulse)), *kc),
                    skia.ColorSetARGB(int(round(10 * pulse)), 240, 212, 174),
                    skia.ColorSetARGB(0, 240, 212, 174),
                ],
                positions=[0.0, 0.55, 1.0],
            )
            canvas.drawCircle(lx, ly, rad, skia.Paint(Shader=sconce))
