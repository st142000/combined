"""
Gridnum Brand Identity — Canonical Logo Subsystem (Skia-Python Native)
Renders the official Masterpiece Mathematical Nexus logo:
- Luminous Bold Single Outer Boundary Ring (Maximized Canvas Fill, Minimal Edge Gap)
- Grand Enlarged Sacred Polytope: 12-Vertex Complete Graph K12 with 6-Tier Chromatic Depth
- 12 Photonic Quantum Diode Node Pips with Diamond White Cores
- Grand Maximized Inner Concentric Circle (Horological Isolation Core) with Micro Track & 12 Jewel Pips
- Grand Maximized Central Mathematical Singularity: Sculpted Ribbon Lemniscate (\\infty) with Golden Proportions & Fusion Spark
"""

import os
import sys
import math
import skia

# Ensure workspace root is in path
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from engine.core.surface import Surface, Surface
from engine.nodes import Node
from engine.scene.scene import GameScene

try:
    from clients.gridnum._brand.palette import (
        COLOR_BG_VOID,
        COLOR_BG_DARK,
        COLOR_BG_SURFACE,
        COLOR_CYAN_GLOW,
        COLOR_NEON_BLUE,
        COLOR_VIOLET_DEPTH,
        COLOR_ACCENT_GOLD,
        COLOR_TEXT_HERO,
        COLOR_TEXT_PRIMARY,
        RAMP_QUANTUM,
        to_skia,
        to_rgba,
    )
except ImportError:
    from palette import (
        COLOR_BG_VOID,
        COLOR_BG_DARK,
        COLOR_BG_SURFACE,
        COLOR_CYAN_GLOW,
        COLOR_NEON_BLUE,
        COLOR_VIOLET_DEPTH,
        COLOR_ACCENT_GOLD,
        COLOR_TEXT_HERO,
        COLOR_TEXT_PRIMARY,
        RAMP_QUANTUM,
        to_skia,
        to_rgba,
    )


class LogoObject(Node):
    """
    Gridnum Official Mathematical Nexus Logo (Pure Skia Vector):
    - Luminous bold single outer boundary circle maximized to fill canvas (minimal edge gap).
    - Grand Sacred Polytope: 12-vertex complete graph K12 with 6-tier chromatic chord depth.
    - Photonic quantum diode node pips with platinum white cores.
    - Grand Maximized Inner Concentric Isolation Core with dial tracks & 12 micro jewel pips.
    - Grand Maximized Central Luminous Ribbon Lemniscate (\\infty) with golden 2.32:1 optical loop geometry & fusion spark.
    """

    def __init__(self, draw_bg: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.draw_bg = draw_bg

    def draw(self, surface, camera=None):
        """Native Google Skia rendering pass."""
        canvas = getattr(surface, "canvas", surface)
        if hasattr(canvas, "_canvas"):
            canvas = canvas._canvas

        sw = float(getattr(surface, "width", getattr(surface, "get_width", lambda: 800)()))
        sh = float(getattr(surface, "height", getattr(surface, "get_height", lambda: 800)()))
        cx = sw / 2.0
        cy = sh / 2.0
        scale = min(sw, sh) / 800.0

        # ---------------------------------------------------------------------
        # 1. Background Cosmic Obsidian & Midnight Sapphire Radial Gradient
        # ---------------------------------------------------------------------
        if self.draw_bg:
            bg_shader = skia.GradientShader.MakeRadial(
                center=(cx, cy),
                radius=cx * 1.08,
                colors=[
                    to_skia((16, 32, 68), 255),       # Deep sapphire core
                    to_skia(COLOR_BG_SURFACE, 255),    # Midnight transition
                    to_skia(COLOR_BG_DARK, 255),       # Cosmic obsidian
                    to_skia(COLOR_BG_VOID, 255),       # Edge void
                ],
                positions=[0.0, 0.40, 0.75, 1.0],
            )
            canvas.drawRect(skia.Rect.MakeWH(sw, sh), skia.Paint(Shader=bg_shader))

        # ---------------------------------------------------------------------
        # 2. Ambient Volumetric Atmospheric Halos (Expanded Optical Dispersion)
        # ---------------------------------------------------------------------
        halos = [
            (395.0 * scale, COLOR_NEON_BLUE, 42 if self.draw_bg else 30),
            (315.0 * scale, (20, 115, 245), 40 if self.draw_bg else 35),
            (240.0 * scale, COLOR_CYAN_GLOW, 55 if self.draw_bg else 45),
            (160.0 * scale, (75, 225, 255), 75 if self.draw_bg else 60),
        ]
        for gr, col, a in halos:
            g_shader = skia.GradientShader.MakeRadial(
                center=(cx, cy),
                radius=gr,
                colors=[to_skia(col, a), to_skia(col, 0)],
                positions=[0.0, 1.0]
            )
            canvas.drawCircle(cx, cy, gr, skia.Paint(Shader=g_shader, BlendMode=skia.BlendMode.kPlus))

        # ---------------------------------------------------------------------
        # Proportional Hierarchy: Maximized Full-Canvas Scale
        # ---------------------------------------------------------------------
        r_outer_single = 384.0 * scale   # THE ONLY OUTER CIRCLE (Maximized to edge)
        r_poly         = 348.0 * scale   # Grand 12-vertex polytope radius
        r_core_bezel   = 224.0 * scale   # Refined inner concentric circle bezel
        r_core_dial    = 222.0 * scale   # Seamless dark dial face matching bezel rim
        a_param        = 108.0 * scale   # Refined balanced infinity ribbon parameter (Harmonic & Professional)

        # ---------------------------------------------------------------------
        # 3. THE SINGLE BRIGHT & THICK OUTER CIRCLE
        # 4-Tier Luminous Vector Synthesis: Atmospheric Bloom, Radiant Aura,
        # Thick Electric Cyan Core, and Pure Platinum White Centerline
        # ---------------------------------------------------------------------
        # 1. Soft atmospheric outer glow bloom
        canvas.drawCircle(cx, cy, r_outer_single, skia.Paint(
            AntiAlias=True,
            Color=to_skia(COLOR_CYAN_GLOW, 90),
            StrokeWidth=13.0 * scale,
            Style=skia.Paint.kStroke_Style,
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 6.0 * scale)
        ))
        # 2. Mid intense radiant aura
        canvas.drawCircle(cx, cy, r_outer_single, skia.Paint(
            AntiAlias=True,
            Color=to_skia(COLOR_CYAN_GLOW, 150),
            StrokeWidth=8.0 * scale,
            Style=skia.Paint.kStroke_Style,
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 2.5 * scale)
        ))
        # 3. Solid vibrant electric cyan stroke (Thick & Crisp)
        canvas.drawCircle(cx, cy, r_outer_single, skia.Paint(
            AntiAlias=True,
            Color=to_skia(COLOR_CYAN_GLOW, 255),
            StrokeWidth=4.8 * scale,
            Style=skia.Paint.kStroke_Style
        ))
        # 4. Pure luminous ice-white centerline
        canvas.drawCircle(cx, cy, r_outer_single, skia.Paint(
            AntiAlias=True,
            Color=to_skia(COLOR_TEXT_PRIMARY, 240),
            StrokeWidth=2.0 * scale,
            Style=skia.Paint.kStroke_Style
        ))

        # ---------------------------------------------------------------------
        # 4. Sacred Polytope: 12-Vertex Complete Graph K12
        # ---------------------------------------------------------------------
        n_nodes = 12
        nodes = []
        for i in range(n_nodes):
            ang = i * (2.0 * math.pi / n_nodes) - (math.pi / 2.0)
            nx = cx + r_poly * math.cos(ang)
            ny = cy + r_poly * math.sin(ang)
            nodes.append((nx, ny))

        # Harmonic chord hierarchy (Quantum dispersion following RAMP_QUANTUM)
        chord_specs = {
            1: {'color': to_rgba(COLOR_TEXT_PRIMARY, 255), 'glow': to_rgba(COLOR_CYAN_GLOW, 175), 'width': 4.2 * scale, 'glow_w': 10.0 * scale},
            2: {'color': to_rgba(COLOR_CYAN_GLOW, 255),    'glow': to_rgba(COLOR_CYAN_GLOW, 150), 'width': 3.0 * scale, 'glow_w': 7.5 * scale},
            3: {'color': (45, 185, 255, 245),              'glow': (20, 150, 255, 130),           'width': 2.4 * scale, 'glow_w': 6.0 * scale},
            4: {'color': (85, 135, 255, 230),              'glow': to_rgba(COLOR_NEON_BLUE, 110), 'width': 2.0 * scale, 'glow_w': 5.0 * scale},
            5: {'color': (130, 110, 255, 215),             'glow': (105, 95, 255, 95),            'width': 1.7 * scale, 'glow_w': 4.2 * scale},
            6: {'color': to_rgba(COLOR_VIOLET_DEPTH, 205), 'glow': to_rgba(COLOR_VIOLET_DEPTH, 85),  'width': 1.5 * scale, 'glow_w': 3.8 * scale},
        }

        # 1. Soft atmospheric neon glow pass for all chords connecting the nodes
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                diff = min(abs(i - j), n_nodes - abs(i - j))
                spec = chord_specs[diff]
                g_col = spec['glow']
                canvas.drawLine(nodes[i][0], nodes[i][1], nodes[j][0], nodes[j][1], skia.Paint(
                    AntiAlias=True,
                    Color=skia.Color(g_col[0], g_col[1], g_col[2], g_col[3]),
                    StrokeWidth=spec['glow_w'],
                    StrokeCap=skia.Paint.kRound_Cap,
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 3.2 * scale)
                ))

        # 2. Outer perimeter extra radiant bloom aura
        for i in range(n_nodes):
            j = (i + 1) % n_nodes
            canvas.drawLine(nodes[i][0], nodes[i][1], nodes[j][0], nodes[j][1], skia.Paint(
                AntiAlias=True,
                Color=to_skia(COLOR_CYAN_GLOW, 180),
                StrokeWidth=11.0 * scale,
                Style=skia.Paint.kStroke_Style,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 5.0 * scale)
            ))

        # 3. Crisp, high-luminance core lines for all chords connecting the nodes
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                diff = min(abs(i - j), n_nodes - abs(i - j))
                spec = chord_specs[diff]
                col = spec['color']
                canvas.drawLine(nodes[i][0], nodes[i][1], nodes[j][0], nodes[j][1], skia.Paint(
                    AntiAlias=True,
                    Color=skia.Color(col[0], col[1], col[2], col[3]),
                    StrokeWidth=spec['width'],
                    StrokeCap=skia.Paint.kRound_Cap
                ))

        # 4. Outer perimeter pure platinum-white centerline (Pin-sharp definition)
        for i in range(n_nodes):
            j = (i + 1) % n_nodes
            canvas.drawLine(nodes[i][0], nodes[i][1], nodes[j][0], nodes[j][1], skia.Paint(
                AntiAlias=True,
                Color=to_skia(COLOR_TEXT_HERO, 250),
                StrokeWidth=2.0 * scale,
                StrokeCap=skia.Paint.kRound_Cap
            ))

        # ---------------------------------------------------------------------
        # 5. Vertex Node Pips (Photonic Quantum Diodes)
        # ---------------------------------------------------------------------
        for nx, ny in nodes:
            canvas.drawCircle(nx, ny, 17.0 * scale, skia.Paint(
                AntiAlias=True,
                Color=to_skia(COLOR_CYAN_GLOW, 95),
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 4.5 * scale)
            ))
            canvas.drawCircle(nx, ny, 9.0 * scale, skia.Paint(
                AntiAlias=True,
                Color=to_skia(COLOR_CYAN_GLOW, 255),
                Style=skia.Paint.kFill_Style
            ))
            canvas.drawCircle(nx, ny, 5.5 * scale, skia.Paint(
                AntiAlias=True,
                Color=to_skia(COLOR_TEXT_PRIMARY, 255),
                Style=skia.Paint.kFill_Style
            ))
            canvas.drawCircle(nx, ny, 3.2 * scale, skia.Paint(
                AntiAlias=True,
                Color=to_skia(COLOR_TEXT_HERO, 255),
                Style=skia.Paint.kFill_Style
            ))

        # ---------------------------------------------------------------------
        # 6. MAXIMIZED Inner Concentric Circle: Multi-Tier Luxury Horological Aperture
        # ---------------------------------------------------------------------
        # Ambient Drop Shadow (decouples the core from polytope lines)
        canvas.drawCircle(cx, cy, r_core_bezel + 16.0 * scale, skia.Paint(
            AntiAlias=True,
            Color=to_skia(COLOR_BG_VOID, 245),
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 16.0 * scale)
        ))

        # Outer Bezel Glow Aura
        canvas.drawCircle(cx, cy, r_core_bezel, skia.Paint(
            AntiAlias=True,
            Color=to_skia(COLOR_CYAN_GLOW, 115),
            StrokeWidth=16.0 * scale,
            Style=skia.Paint.kStroke_Style,
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 8.0 * scale)
        ))
        # Outer Bezel Solid Ring
        canvas.drawCircle(cx, cy, r_core_bezel, skia.Paint(
            AntiAlias=True,
            Color=to_skia(COLOR_CYAN_GLOW, 245),
            StrokeWidth=4.2 * scale,
            Style=skia.Paint.kStroke_Style
        ))

        # Dial Face Gradient: Deep Cosmic Obsidian to Dark Midnight Blue
        dial_shader = skia.GradientShader.MakeRadial(
            center=(cx, cy - 18.0 * scale),
            radius=r_core_dial * 1.15,
            colors=[
                to_skia(COLOR_BG_SURFACE, 255),
                to_skia(COLOR_BG_DARK, 255),
                to_skia(COLOR_BG_VOID, 255),
            ],
            positions=[0.0, 0.60, 1.0]
        )
        canvas.drawCircle(cx, cy, r_core_dial, skia.Paint(Shader=dial_shader, AntiAlias=True))

        # ---------------------------------------------------------------------
        # 7. MAXIMIZED Central Mathematical Singularity: Sculpted Luminous Ribbon Lemniscate
        # ---------------------------------------------------------------------
        bloom_shader = skia.GradientShader.MakeRadial(
            center=(cx, cy),
            radius=a_param * 1.45,
            colors=[to_skia(COLOR_CYAN_GLOW, 200), to_skia(COLOR_NEON_BLUE, 55), to_skia(COLOR_BG_VOID, 0)],
            positions=[0.0, 0.55, 1.0]
        )
        canvas.drawCircle(cx, cy, a_param * 1.45, skia.Paint(Shader=bloom_shader, BlendMode=skia.BlendMode.kPlus))

        # Lemniscate Geometry with Golden Proportions:
        y_aspect = 1.22
        n_pts = 360

        lem_pts = []
        for step in range(n_pts + 1):
            t = step * (2.0 * math.pi / n_pts)
            denom = math.sin(t)**2 + 1.0
            lx = cx + (a_param * math.sqrt(2) * math.cos(t)) / denom
            ly = cy + (a_param * math.sqrt(2) * math.cos(t) * math.sin(t) * y_aspect) / denom
            lem_pts.append((lx, ly))

        path_lem = skia.Path()
        for idx, (lx, ly) in enumerate(lem_pts):
            if idx == 0:
                path_lem.moveTo(lx, ly)
            else:
                path_lem.lineTo(lx, ly)
        path_lem.close()

        # 4-Tier Luminous Stroke Synthesis:
        # 1. Radiant Aura Bloom
        canvas.drawPath(path_lem, skia.Paint(
            AntiAlias=True,
            Color=to_skia(COLOR_CYAN_GLOW, 130),
            StrokeWidth=28.0 * scale,
            Style=skia.Paint.kStroke_Style,
            StrokeCap=skia.Paint.kRound_Cap,
            StrokeJoin=skia.Paint.kRound_Join,
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 9.5 * scale)
        ))
        # 2. Electric Cyan Body
        canvas.drawPath(path_lem, skia.Paint(
            AntiAlias=True,
            Color=to_skia(COLOR_CYAN_GLOW, 245),
            StrokeWidth=17.0 * scale,
            Style=skia.Paint.kStroke_Style,
            StrokeCap=skia.Paint.kRound_Cap,
            StrokeJoin=skia.Paint.kRound_Join
        ))
        # 3. Ice-Cyan Inner Luminescence
        canvas.drawPath(path_lem, skia.Paint(
            AntiAlias=True,
            Color=to_skia(COLOR_TEXT_PRIMARY, 255),
            StrokeWidth=10.5 * scale,
            Style=skia.Paint.kStroke_Style,
            StrokeCap=skia.Paint.kRound_Cap,
            StrokeJoin=skia.Paint.kRound_Join
        ))
        # 4. Pure Platinum White Core
        canvas.drawPath(path_lem, skia.Paint(
            AntiAlias=True,
            Color=to_skia(COLOR_TEXT_HERO, 255),
            StrokeWidth=4.5 * scale,
            Style=skia.Paint.kStroke_Style,
            StrokeCap=skia.Paint.kRound_Cap,
            StrokeJoin=skia.Paint.kRound_Join
        ))

        # Central Intersection: Luminous Quantum Singularity Spark
        canvas.drawCircle(cx, cy, 13.0 * scale, skia.Paint(
            AntiAlias=True,
            Color=to_skia(COLOR_TEXT_HERO, 255),
            Style=skia.Paint.kFill_Style,
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 2.8 * scale)
        ))
        canvas.drawCircle(cx, cy, 6.5 * scale, skia.Paint(
            AntiAlias=True,
            Color=to_skia(COLOR_TEXT_HERO, 255),
            Style=skia.Paint.kFill_Style
        ))


class LogoScene(GameScene):
    """Clean, high-performance Scene for generating and exporting the Gridnum Logo."""

    def __init__(self, width: int = 800, height: int = 800):
        super().__init__(
            width=width,
            height=height,
            fps=30,
            bg_color=COLOR_BG_DARK,
        )
        self.logo = LogoObject()
        self.add(self.logo)

    def draw(self, frame: int = 0):
        self.draw_scene()
        out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gridnum-logo.png")
        self.screen.save(out_path)
        print(f"[SUCCESS] Saved modern Skia logo -> {out_path}")


if __name__ == "__main__":
    scene = LogoScene()
    scene.setup()
    scene.draw()
