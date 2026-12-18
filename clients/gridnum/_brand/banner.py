"""
Gridnum Banner — Minimalist High-Aesthetic Production Architecture
- Clean, iconic, museum-grade visual identity for the Gridnum YouTube channel.
- Stripped of cluttered perimeter textbook formulas and disjointed graphs.
- Monumental 3D Spacetime Manifold: expansive parametric fabric sweeping across the horizon.
- Monolithic 'Gridnum' typographic wordmark with chromatic gradient & multi-tier bloom.
- Cosmic obsidian-to-sapphire volumetric void layered with precision blueprint coordinate lattices,
  and constellation telemetry.
"""

import os
import sys
import math
import random
import numpy as np
import skia

# Ensure workspace root is in path
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from engine.core.surface import Surface
from engine.camera import Camera3D
from engine.geometry.three_d import ParametricSurface3D

W, H = 2560, 1440

FONT_DIR = os.path.join(ROOT_DIR, "engine", "fonts")
_TF_CACHE = {}

def get_font_tf(font_name=None, bold=False):
    if not font_name:
        font_name = "Inter_24pt-Bold.ttf" if bold else "Inter_24pt-Regular.ttf"
    k = (font_name, bold)
    if k not in _TF_CACHE:
        path = os.path.join(FONT_DIR, font_name)
        if os.path.exists(path):
            tf = skia.Typeface.MakeFromFile(path)
        else:
            style = skia.FontStyle.Bold() if bold else skia.FontStyle.Normal()
            tf = skia.Typeface.MakeFromName("sans-serif", style)
        _TF_CACHE[k] = tf
    return _TF_CACHE[k]


# ── Ingest Canonical Gridnum Brand Tokens ────────────────────────────────────
try:
    from clients.gridnum._brand.palette import (
        COLOR_BG_VOID,
        COLOR_BG_DARK,
        COLOR_BG_SURFACE,
        COLOR_BG_CARD,
        COLOR_GRID_MICRO,
        COLOR_GRID_MAJOR,
        COLOR_AXIS,
        COLOR_CYAN_GLOW,
        COLOR_NEON_BLUE,
        COLOR_VIOLET_DEPTH,
        COLOR_ACCENT_GOLD,
        COLOR_TEXT_HERO,
        COLOR_TEXT_TITLE,
        COLOR_TEXT_PRIMARY,
        COLOR_TEXT_BODY,
        COLOR_TEXT_DIM,
        COLOR_TEXT_MUTED,
        RAMP_QUANTUM,
        RAMP_SPACETIME,
        to_skia,
        to_rgba,
        to_hex,
    )
except ImportError:
    from palette import (
        COLOR_BG_VOID,
        COLOR_BG_DARK,
        COLOR_BG_SURFACE,
        COLOR_BG_CARD,
        COLOR_GRID_MICRO,
        COLOR_GRID_MAJOR,
        COLOR_AXIS,
        COLOR_CYAN_GLOW,
        COLOR_NEON_BLUE,
        COLOR_VIOLET_DEPTH,
        COLOR_ACCENT_GOLD,
        COLOR_TEXT_HERO,
        COLOR_TEXT_TITLE,
        COLOR_TEXT_PRIMARY,
        COLOR_TEXT_BODY,
        COLOR_TEXT_DIM,
        COLOR_TEXT_MUTED,
        RAMP_QUANTUM,
        RAMP_SPACETIME,
        to_skia,
        to_rgba,
        to_hex,
    )

# Banner Semantic Visual Aliases
CYAN_PRIMARY        = COLOR_CYAN_GLOW             # Signature Gridnum Cyan (0, 229, 255)
CYAN_PALE           = COLOR_TEXT_PRIMARY          # Ice Cyan White (240, 246, 255)
CYAN_DEEP           = COLOR_BG_CARD               # Deep technical cyan-slate (17, 25, 46)
COBALT              = COLOR_NEON_BLUE             # Relativistic Royal Blue (56, 102, 255)
GOLD_ACCENT         = COLOR_ACCENT_GOLD           # Precision focal gold (255, 204, 51)
GOLD_PALE           = (255, 235, 175)             # Pale gold celestial star highlight
WHITE               = COLOR_TEXT_HERO             # Platinum white (255, 255, 255)
STAR_COL            = COLOR_TEXT_TITLE            # Pure diamond white-cyan for scientific stars


def _canvas(surf):
    return getattr(surf, "_canvas", getattr(surf, "canvas", surf))


def line(surf, color, p1, p2, width=1.0, alpha=255):
    c = _canvas(surf)
    paint = skia.Paint(
        AntiAlias=True,
        Color=skia.Color(color[0], color[1], color[2], max(0, min(255, int(alpha)))),
        StrokeWidth=width,
        Style=skia.Paint.kStroke_Style,
        StrokeCap=skia.Paint.kRound_Cap
    )
    c.drawLine(p1[0], p1[1], p2[0], p2[1], paint)


def draw_aesthetic_background(surf):
    c = _canvas(surf)

    # 1. Broad continuous radial cosmic obsidian gradient (Artifact-Free Spatial Void)
    rad_shader = skia.GradientShader.MakeRadial(
        center=(W / 2.0, H / 2.0),
        radius=2100.0,
        colors=[
            to_skia(RAMP_SPACETIME[1], 255),    # Deep sapphire-navy core (10, 20, 46)
            to_skia(COLOR_BG_SURFACE, 255),     # Mid cosmic navy (9, 13, 26)
            to_skia(COLOR_BG_DARK, 255),        # Outer obsidian (5, 8, 18)
            to_skia(COLOR_BG_VOID, 255),        # Edge void (2, 4, 10)
        ],
        positions=[0.0, 0.38, 0.75, 1.0],
    )
    c.drawRect(skia.Rect.MakeWH(W, H), skia.Paint(Shader=rad_shader, Dither=True))

    # 2. Industry-Standard TPDF Debanding Dither (Eliminates 8-bit Mach bands & stepping rings)
    raw_img = getattr(surf, "surface", surf).makeImageSnapshot()
    arr = raw_img.toarray()
    np.random.seed(137)
    tpdf = (np.random.uniform(-0.6, 0.6, (H, W, 3)) + np.random.uniform(-0.6, 0.6, (H, W, 3))).astype(np.float32)
    arr[:, :, :3] = np.clip(arr[:, :, :3].astype(np.float32) + tpdf, 0, 255).astype(np.uint8)
    deb_img = skia.Image.fromarray(arr)
    c.drawImage(deb_img, 0, 0)

    # 3. Multi-Tier Scientific Blueprint Coordinate Lattice
    micro_paint = skia.Paint(
        AntiAlias=False,
        Color=to_skia(COLOR_GRID_MICRO, 18),
        StrokeWidth=0.5,
        Style=skia.Paint.kStroke_Style
    )
    for x in range(0, W + 1, 40):
        if x % 80 != 0:
            c.drawLine(x, 0, x, H, micro_paint)
    for y in range(0, H + 1, 40):
        if y % 80 != 0:
            c.drawLine(0, y, W, y, micro_paint)

    for x in range(0, W + 1, 80):
        al = 35 if (x % 320 == 0) else 15
        line(surf, COLOR_GRID_MAJOR, (x, 0), (x, H), 0.8, alpha=al)
    for y in range(0, H + 1, 80):
        al = 35 if (y % 320 == 0) else 15
        line(surf, COLOR_GRID_MAJOR, (0, y), (W, y), 0.8, alpha=al)

    # Precision Alignment Crosses at 160px intervals
    cross_paint = skia.Paint(
        AntiAlias=True,
        Color=to_skia(COLOR_AXIS, 45),
        StrokeWidth=1.0,
        Style=skia.Paint.kStroke_Style,
    )
    for x in range(160, W, 160):
        for y in range(160, H, 160):
            c.drawLine(x - 5, y, x + 5, y, cross_paint)
            c.drawLine(x, y - 5, x, y + 5, cross_paint)

    # 4. Constellation Data Network
    rnd = random.Random(42)
    nodes = []
    for _ in range(68):
        nx = rnd.uniform(100, W - 100)
        ny = rnd.uniform(80, H - 80)
        if 800 < nx < 1760 and 500 < ny < 900:
            continue
        nodes.append((nx, ny))

    edge_paint = skia.Paint(
        AntiAlias=True,
        Color=to_skia(COLOR_NEON_BLUE, 16),
        StrokeWidth=0.8,
        Style=skia.Paint.kStroke_Style
    )
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            d = math.hypot(nodes[i][0] - nodes[j][0], nodes[i][1] - nodes[j][1])
            if 100 < d < 280:
                c.drawLine(nodes[i][0], nodes[i][1], nodes[j][0], nodes[j][1], edge_paint)

    node_paint = skia.Paint(AntiAlias=True, Color=to_skia(COLOR_TEXT_PRIMARY, 36))
    for nx, ny in nodes:
        c.drawCircle(nx, ny, 2.0, node_paint)

    # 5. Computational Starfield
    rnd_stars = random.Random(137)
    for _ in range(180):
        sx = rnd_stars.uniform(20, W - 20)
        sy = rnd_stars.uniform(20, H - 20)
        if 880 < sx < 1680 and 560 < sy < 840:
            continue
        s_radius = rnd_stars.uniform(0.7, 1.8)
        s_alpha = rnd_stars.randint(14, 52)
        s_col = STAR_COL if rnd_stars.random() < 0.85 else GOLD_PALE
        
        star_paint = skia.Paint(
            AntiAlias=True,
            Color=to_skia(s_col, s_alpha)
        )
        c.drawCircle(sx, sy, s_radius, star_paint)



def draw_center_manifold(surf, cx, cy):
    # Enhanced perspective camera to showcase the grand horizontal sweep
    cam = Camera3D(pos=(0, 680, -780), look_at=(0, -25, 80), screen_w=W, screen_h=H, fov=58)

    def manifold_func(u, v):
        uc = (u - 0.5) * 2.0
        vc = (v - 0.5) * 2.0
        if vc >= 0.0:
            z_span = 1180.0 * max(0.01, 1.0 - 0.68 * uc * uc)
            x_width = 720.0 - 430.0 * (vc ** 0.88)
        else:
            z_span = 280.0 * max(0.01, 1.0 - 0.76 * uc * uc)
            x_width = 720.0 * math.sqrt(max(0.01, 1.0 - 0.52 * (vc ** 2)))

        z = vc * z_span
        x = uc * x_width
        r = math.sqrt(uc * uc + vc * vc)

        y_well = -74.0 / (1.0 + 3.2 * r * r)
        y_wave = 54.0 * math.cos(r * 3.5 * math.pi) * math.exp(-0.55 * r * r)
        y_saddle = 36.0 * math.sin(x * 0.010) * math.cos(z * 0.014)

        taper = math.exp(-2.2 * max(0.0, r - 0.74) ** 2)
        y = (y_well + y_wave + y_saddle) * taper
        return (x, y, z)

    surf3d = ParametricSurface3D(
        func=manifold_func,
        u_div=72, v_div=56,
        color=RAMP_SPACETIME[1],
        edge_color=COLOR_CYAN_GLOW,
        face_alpha=55,
        show_faces=True, show_grid=True,
        wire_mode='lines', stroke_width=1.35,
        cam=cam,
    )
    surf3d.set_rotation(rx=12, ry=0, rz=0)
    surf3d.draw(surf)


def draw_gridnum_hero(surf, cx, cy):
    c = _canvas(surf)
    text = "Gridnum"
    font_title = skia.Font(get_font_tf("Inter_24pt-Bold.ttf", bold=True), 235.0)

    t_bounds = skia.Rect()
    font_title.measureText(text, bounds=t_bounds)
    tw = t_bounds.width()
    th = t_bounds.height()
    bx = cx - tw / 2.0 - t_bounds.left()
    by = cy + th / 2.0 - t_bounds.bottom()

    # Diffuse ambient obsidian shadow
    shadow_paint = skia.Paint(
        AntiAlias=True,
        Color=to_skia(COLOR_BG_VOID, 245),
        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 28.0),
    )
    c.drawString(text, bx, by + 14, font_title, shadow_paint)

    # Monolithic linear gradient: Ice White -> Platinum Centerline -> Theorem Gold
    grad_shader = skia.GradientShader.MakeLinear(
        points=[(bx, by - th), (bx + tw, by)],
        colors=[
            to_skia(COLOR_TEXT_PRIMARY, 255),
            to_skia(COLOR_TEXT_HERO, 255),
            to_skia(COLOR_ACCENT_GOLD, 255),
        ],
        positions=[0.0, 0.58, 1.0],
    )

    # Multi-tier cyan luminescence bloom (Aura + Core Glow)
    bloom_paint_1 = skia.Paint(
        AntiAlias=True,
        Color=to_skia(COLOR_CYAN_GLOW, 75),
        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 36.0),
    )
    c.drawString(text, bx, by, font_title, bloom_paint_1)

    bloom_paint_2 = skia.Paint(
        AntiAlias=True,
        Color=to_skia(COLOR_CYAN_GLOW, 125),
        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 16.0),
    )
    c.drawString(text, bx, by, font_title, bloom_paint_2)

    core_paint = skia.Paint(AntiAlias=True, Shader=grad_shader)
    c.drawString(text, bx, by, font_title, core_paint)


def main():
    surf = Surface(W, H, transparent=False)

    # 1. Base Blueprint Cosmic Grid, Nebulae, Graph Network
    draw_aesthetic_background(surf)

    cx, cy = W // 2, H // 2

    # 2. Central 3D Undulating Spacetime Manifold (The Backbone)
    draw_center_manifold(surf, cx, cy)

    # 3. Central 'Gridnum' Hero Wordmark
    draw_gridnum_hero(surf, cx, cy)

    out = os.path.join(os.path.dirname(__file__), "gridnum-banner.png")
    surf.save(out)
    print("SUCCESS: Aesthetic Minimalist Banner rendered cleanly to:", out)


if __name__ == "__main__":
    main()
