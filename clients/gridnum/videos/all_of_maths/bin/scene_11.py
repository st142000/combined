"""Gridnum All of Maths — Scene 11: Modern Bridges & Web of Mathematics Finale."""

import math
import os
import random
import sys
import numpy as np
import skia

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

from clients.gridnum._brand.palette import (
    COLOR_ACCENT_EMERALD,
    COLOR_ACCENT_GOLD,
    COLOR_ALERT,
    COLOR_BG_CARD,
    COLOR_BG_DARK,
    COLOR_BG_SURFACE,
    COLOR_BORDER,
    COLOR_BORDER_HOT,
    COLOR_BRAND_PRIMARY,
    COLOR_CYAN_GLOW,
    COLOR_NEON_BLUE,
    COLOR_TEXT_HERO,
    COLOR_VIOLET_DEPTH,
    COLOR_WARNING,
)
from clients.gridnum.videos.all_of_maths._common import (
    StatelessBinaryStream,
    StatelessParticle,
    clamp01,
    ease_in,
    ease_io,
    ease_out,
    fade,
    frame_window,
    lerp,
    typewriter,
)
from engine import GameScene, Rect
from engine.environment import MathGridBackground
from engine.typesetting import Formula
from engine.ui import UIRenderer

LOGICAL_W   = 1920
LOGICAL_H   = 1080
FPS         = 30
DURATION    = 89.0
N_FRAMES    = int(DURATION * FPS)

# -- Timings --
T_FADE_IN    = 0
T_A1_START   = int( 0.0 * FPS)   # 0s: Binary Rain
T_A1_MAP     = int(10.0 * FPS)   # 10s: The Map of Mathematics Network
T_A2_START   = int(35.0 * FPS)   # 35s: Act 2 Transition
T_A2_FRACTAL = int(36.5 * FPS)   # 36.5s: Fractal Geometry
T_A2_GRID    = int(46.5 * FPS)   # 46.5s: Explosion & Space-Time Gravity Well
T_A2_FORMULA = int(50.5 * FPS)   # 50.5s: Deepening well
T_A3_START   = int(58.5 * FPS)   # 58.5s: Act 3 Transition
T_A3_WEB     = int(58.5 * FPS)   # 58.5s: Knowledge Web of Mathematics
T_OUT        = N_FRAMES - int(2.5 * FPS)  # 86.5s: Cinematic Fade Out
T_END        = N_FRAMES          # 89.0s

BG          = COLOR_BG_DARK
BG_GRID     = COLOR_BORDER


class ModernFrontendFinaleScene(GameScene):
    def __init__(self, **kwargs):
        kwargs.setdefault('fps', FPS)
        kwargs.setdefault('bg_color', BG)
        super().__init__(**kwargs)
        self.scene_length = N_FRAMES

    def setup(self):
        # Audio schedule (Exact sound design preserved)
        self.add_sound("drone_mystery.wav", start_frame=0, gain_db=-2.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A1_START, gain_db=-1.0)
        self.add_sound("pop_multiple.wav", start_frame=T_A1_MAP, gain_db=0.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A2_START, gain_db=-1.0)
        self.add_sound("pop_multiple.wav", start_frame=T_A2_FRACTAL, gain_db=0.0)
        self.add_sound("pop_multiple.wav", start_frame=T_A2_GRID, gain_db=0.0)
        self.add_sound("typing_data.wav", start_frame=T_A2_FORMULA, gain_db=0.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A3_START, gain_db=-1.0)
        self.add_sound("pop_multiple.wav", start_frame=T_A3_WEB, gain_db=0.0)

        self.scene_length = N_FRAMES
        self.ui = UIRenderer(self, use_gl=True)

        # Background grid spanning physical buffer dimensions
        self.bg = MathGridBackground(
            width=self.pixel_w, height=self.pixel_h,
            bg_color=BG, line_color=BG_GRID,
            cell_size=60, major_every=4,
            minor_opacity=0.08, major_opacity=0.20,
            scale=self.scale, vignette=False, spotlight=False
        )

        # Studio Typography Fonts (unscaled logical sizes per Master Scaling Matrix)
        self.font_map = self.get_font("Inter_24pt-Bold.ttf", 40)

        # LaTeX Titles (72pt unscaled logical, hero color, amsmath preamble)
        setup = r"\usepackage{amsmath}\usepackage{amssymb}\usepackage{xcolor}"
        self.f_fractal_title = Formula(
            r"\textbf{Fractal Geometry}",
            font_size=72,
            color=COLOR_TEXT_HERO,
            setup=setup,
        )
        self.f_tensor_title = Formula(
            r"\textbf{Tensor Calculus}",
            font_size=72,
            color=COLOR_TEXT_HERO,
            setup=setup,
        )

        # ── Act 1: Binary Rain ──
        self.binary_fonts = {
            3.0: (self.get_font("FiraCode-Medium.ttf", 14), 16.0 * self.scale),
            2.0: (self.get_font("FiraCode-Medium.ttf", 20), 22.0 * self.scale),
            1.0: (self.get_font("FiraCode-Medium.ttf", 28), 30.0 * self.scale),
        }
        rng_streams = random.Random(42)
        self.streams = []
        for idx in range(140):
            z = rng_streams.choice([1.0, 2.0, 3.0])
            self.streams.append(StatelessBinaryStream(
                x0=rng_streams.uniform(20 * self.scale, self.pixel_w - 20 * self.scale),
                y0=rng_streams.uniform(-self.pixel_h, self.pixel_h),
                z=z,
                scale=self.scale,
                seed=idx,
                rng=rng_streams,
            ))
        self.streams.sort(key=lambda s: s.z, reverse=True)

        # ── Act 1: Map of Mathematics Network ──
        # Nodes defined in physical coordinates relative to screen center
        self.map_nodes = [
            ("Arithmetic", (self.pixel_cx - 1200 * self.scale, self.pixel_cy)),
            ("Algebra", (self.pixel_cx - 500 * self.scale, self.pixel_cy - 240 * self.scale)),
            ("Geometry", (self.pixel_cx - 500 * self.scale, self.pixel_cy + 240 * self.scale)),
            ("Calculus", (self.pixel_cx + 200 * self.scale, self.pixel_cy - 140 * self.scale)),
            ("Logic", (self.pixel_cx + 200 * self.scale, self.pixel_cy + 140 * self.scale)),
            ("Discrete Math", (self.pixel_cx + 900 * self.scale, self.pixel_cy - 240 * self.scale)),
            ("Topology", (self.pixel_cx + 900 * self.scale, self.pixel_cy + 240 * self.scale)),
            ("Statistics", (self.pixel_cx + 1600 * self.scale, self.pixel_cy - 90 * self.scale)),
            ("Applied Math", (self.pixel_cx + 2300 * self.scale, self.pixel_cy)),
        ]
        self.map_edges = [
            (0, 1), (0, 2), (1, 3), (2, 4), (1, 8), (2, 8),
            (3, 5), (4, 6), (3, 7), (5, 8), (6, 8)
        ]

        # ── Act 2: Deterministic Recursive Tree Burst Particles ──
        rng_burst = random.Random(1337)
        self.particles = [
            StatelessParticle(T_A2_GRID, self.pixel_cx, self.pixel_cy, COLOR_CYAN_GLOW, scale=self.scale, rng=rng_burst)
            for _ in range(160)
        ]

        # ── Act 2: Space-Time Grid ──
        self.grid_cols = 40
        self.grid_rows = 40
        self.grid_size = int(840 * self.scale)

        # ── Act 3: 3D Mathematical Web of Knowledge ──
        formula_size = 28
        self.web_formulas = [
            Formula(r"E = m c^2", font_size=formula_size, color=COLOR_ALERT),
            Formula(r"e^{i\pi} + 1 = 0", font_size=formula_size, color=COLOR_CYAN_GLOW),
            Formula(r"a^2 + b^2 = c^2", font_size=formula_size, color=COLOR_NEON_BLUE),
            Formula(r"F = m a", font_size=formula_size, color=COLOR_ACCENT_GOLD),
            Formula(r"\nabla \times \mathbf{B}", font_size=formula_size, color=COLOR_VIOLET_DEPTH),
            Formula(r"\sum x_i", font_size=formula_size, color=COLOR_CYAN_GLOW),
            Formula(r"\Delta x \Delta p \ge h", font_size=formula_size, color=COLOR_VIOLET_DEPTH),
            Formula(r"\int e^x dx", font_size=formula_size, color=COLOR_ACCENT_EMERALD),
            Formula(r"A \subset B", font_size=formula_size, color=COLOR_ACCENT_EMERALD),
            Formula(r"\partial_t \Psi", font_size=formula_size, color=COLOR_WARNING),
            Formula(r"V - E + F = 2", font_size=formula_size, color=COLOR_TEXT_HERO),
            Formula(r"\mathbb{R}^n", font_size=formula_size, color=COLOR_TEXT_HERO),
        ]
        for form in self.web_formulas:
            form._auto_res_scale = False
            form.centered = True
            form.x = 0
            form.y = 0

        # Precompute Fibonacci base sphere coordinates and geodesic topology
        self.web_sphere_radius = 380.0  # Canonical 1080p logical radius (grand, centered scale)
        N_web = len(self.web_formulas)
        golden_ratio = (1.0 + math.sqrt(5.0)) / 2.0
        self.web_base_pts = []
        for i in range(N_web):
            y_norm = (1.0 - (float(i) + 0.5) / float(N_web) * 2.0) * 0.88
            r_ring = math.sqrt(max(0.0, 1.0 - y_norm * y_norm))
            theta = 2.0 * math.pi * i / golden_ratio
            x = math.cos(theta) * r_ring * self.web_sphere_radius
            z = math.sin(theta) * r_ring * self.web_sphere_radius
            y = y_norm * self.web_sphere_radius
            self.web_base_pts.append((x, y, z))

        # Geodesic constellation edges: connect each node to its 2 nearest surface neighbors
        self.web_edges = set()
        for i in range(N_web):
            dists = []
            for j in range(N_web):
                if i != j:
                    d = math.dist(self.web_base_pts[i], self.web_base_pts[j])
                    dists.append((d, j))
            dists.sort()
            for d, j in dists[:2]:
                self.web_edges.add((min(i, j), max(i, j)))
        self.web_edges = sorted(list(self.web_edges))

        # Precompute armillary sphere coordinate rings (meridians and parallels)
        self.armillary_rings = []
        # Parallels
        for lat_deg in [-32, 0, 32]:
            lat = math.radians(lat_deg)
            y = self.web_sphere_radius * math.sin(lat)
            r_lat = self.web_sphere_radius * math.cos(lat)
            ring = []
            for a in range(72):
                ang = a / 72.0 * math.pi * 2.0
                ring.append((math.cos(ang) * r_lat, y, math.sin(ang) * r_lat))
            self.armillary_rings.append(ring)
        # Meridians
        for long_deg in [0, 60, 120]:
            ry = math.radians(long_deg)
            ring = []
            for a in range(72):
                ang = a / 72.0 * math.pi * 2.0
                x0 = math.cos(ang) * self.web_sphere_radius
                y0 = math.sin(ang) * self.web_sphere_radius
                x = x0 * math.cos(ry)
                z = x0 * math.sin(ry)
                ring.append((x, y0, z))
            self.armillary_rings.append(ring)

    def draw(self, frame):
        surface = self.screen
        surface.fill(BG)

        # 1. Background Grid
        self.bg.draw(surface, frame)

        # ── 1.5 Binary Rain (0s -> 10s) ──
        if frame < T_A1_MAP:
            a_rain = fade(frame, 0, 30, T_A1_MAP - 60, 60)
            if a_rain > 0:
                consolidate_t = (
                    ease_in(frame_window(frame, T_A1_START + 6 * FPS, 4 * FPS))
                    if frame > T_A1_START + 5 * FPS
                    else 0.0
                )
                for s in self.streams:
                    s.draw(
                        surface,
                        self.binary_fonts,
                        frame,
                        alpha_norm=a_rain,
                        slow_start_frame=T_A1_START + 5 * FPS,
                        slow_end_frame=T_A1_START + 9 * FPS,
                        consolidate_t=consolidate_t,
                        cx=self.pixel_cx,
                        cy=self.pixel_cy,
                        wrap_h=self.pixel_h,
                        emerald_rgb=COLOR_ACCENT_EMERALD,
                        hero_rgb=COLOR_TEXT_HERO,
                    )

        # ── 1.6 The Map of Mathematics Network (10s -> 35s) ──
        map_alpha = fade(frame, T_A1_MAP + 5, 20, T_A2_START, 1 * FPS)
        if map_alpha > 0.001:
            # Arithmetic dot & label appear first at frame 308 -> 325
            arith_intro = ease_out(frame_window(frame, T_A1_MAP + 8, 17))

            # Continuous camera pan: leads lines so Applied Math is framed on-screen when lines arrive,
            # and keeps gliding towards the left even after connections are made (just like all previous dots)
            t_wave_start = T_A1_MAP + 25  # Frame 325
            t_wave_end = T_A2_START - 20   # Frame 1030
            u_cam = clamp01((frame - t_wave_start) / float(t_wave_end - t_wave_start))
            pan_prog = ease_io(u_cam ** 0.60)
            camera_x = lerp(1200.0 * self.scale, -2200.0 * self.scale, pan_prog)

            # Continuous line progression at a graceful, measured speed across the network
            if frame < t_wave_start:
                draw_prog = 0.0
            else:
                line_raw = clamp01((frame - t_wave_start) / 520.0)
                draw_prog = line_raw * 1.15

            # 1. Connecting Edges (Continuous propagation from Arithmetic outwards)
            for u, v in self.map_edges:
                nx1, ny1 = self.map_nodes[u][1]
                nx2, ny2 = self.map_nodes[v][1]

                rel_x1 = ((nx1 - self.pixel_cx) / self.scale + 1200) / 3500.0
                rel_x2 = ((nx2 - self.pixel_cx) / self.scale + 1200) / 3500.0

                if draw_prog <= rel_x1:
                    edge_prog = 0.0
                elif draw_prog >= rel_x2:
                    edge_prog = 1.0
                else:
                    edge_prog = (draw_prog - rel_x1) / max(0.01, rel_x2 - rel_x1)

                if edge_prog > 0:
                    p1 = (float(nx1 + camera_x), float(ny1))
                    p2 = (float(nx2 + camera_x), float(ny2))
                    curr_p2 = (
                        p1[0] + (p2[0] - p1[0]) * edge_prog,
                        p1[1] + (p2[1] - p1[1]) * edge_prog
                    )
                    # 4-tier Luminous Edge Synthesis (Aura + Core)
                    surface.draw_line(
                        (*COLOR_BRAND_PRIMARY, int(map_alpha * 55)),
                        p1, curr_p2,
                        width=max(3, int(round(7.0 * self.scale)))
                    )
                    surface.draw_line(
                        (*COLOR_CYAN_GLOW, int(map_alpha * 190)),
                        p1, curr_p2,
                        width=max(2, int(round(3.2 * self.scale)))
                    )

            # 2. Nodes & Subject Name Badges (First Arithmetic, then rest as wave reaches them)
            for i, (name, (nx, ny)) in enumerate(self.map_nodes):
                rel_x = ((nx - self.pixel_cx) / self.scale + 1200) / 3500.0

                if i == 0:
                    node_prog = arith_intro
                else:
                    node_prog = ease_out(clamp01((draw_prog - rel_x + 0.02) * 8.0))

                if node_prog > 0:
                    px = int(round(nx + camera_x))
                    py = int(round(ny))

                    # Pop animation for dot
                    r_pop = (18.0 + math.sin(node_prog * math.pi) * 6.0) * self.scale

                    # Luminous Vector Node (Bloom -> Base -> Rim -> Pip)
                    surface.draw_circle(
                        (*COLOR_CYAN_GLOW, int(map_alpha * node_prog * 50)),
                        (px, py), int(round(r_pop * 1.5))
                    )
                    surface.draw_circle(
                        (*COLOR_BG_CARD, int(map_alpha * node_prog * 240)),
                        (px, py), int(round(r_pop))
                    )
                    surface.draw_circle(
                        (*COLOR_CYAN_GLOW, int(map_alpha * node_prog * 220)),
                        (px, py), int(round(r_pop)),
                        width=max(1.5, int(round(2.4 * self.scale)))
                    )
                    surface.draw_circle(
                        (*COLOR_TEXT_HERO, int(map_alpha * node_prog * 255)),
                        (px, py), max(2, int(round(5.0 * self.scale)))
                    )

                    # Node Label Card Pill (Prominent, High-Legibility, Clean Spacing)
                    lbl_alpha = map_alpha * node_prog
                    lbl_tw, lbl_th = self.font_map.text_size(name)
                    lbl_pw = lbl_tw + int(round(36.0 * self.scale))
                    lbl_ph = lbl_th + int(round(18.0 * self.scale))

                    # Clean, calibrated gap between dot rim and subject box
                    lbl_gap = int(round(20.0 * self.scale))
                    lbl_y = int(round(py + 18.0 * self.scale + lbl_gap))
                    lbl_rect = Rect(int(round(px - lbl_pw * 0.5)), lbl_y, int(lbl_pw), int(lbl_ph))

                    self.draw_card(
                        target=surface,
                        rect=lbl_rect,
                        bg_color=(*COLOR_BG_SURFACE, 240),
                        border_color=(*COLOR_BORDER_HOT, 220),
                        border_radius=float(lbl_ph * 0.5),
                        border_width=max(1.0, 2.0 * self.scale),
                        alpha=lbl_alpha,
                        logical=False
                    )
                    self.font_map.draw_to_canvas(
                        surface.canvas,
                        name,
                        (px, lbl_y + lbl_ph * 0.5),
                        color=(*COLOR_TEXT_HERO, int(255 * lbl_alpha)),
                        anchor="center",
                        alpha=lbl_alpha
                    )

        # ── 2. Act 2: Headings & Visuals ──
        # Fractal Geometry (36.5s -> 46.5s)
        if T_A2_FRACTAL <= frame < T_A2_GRID:
            a_frac = fade(frame, T_A2_FRACTAL, 1 * FPS, T_A2_GRID - 1 * FPS, 1 * FPS)
            if a_frac > 0:
                self.f_fractal_title.x = int(self.CX - self.f_fractal_title.get_width() // 2)
                self.f_fractal_title.y = 65
                self.f_fractal_title.opacity = int(a_frac * 255)
                self.f_fractal_title.write(surface, frame, T_A2_FRACTAL, int(1.0 * FPS))

        # Tensor Calculus (46.5s -> 58.5s)
        elif T_A2_GRID <= frame < T_A3_START + 1 * FPS:
            a_tens = fade(frame, T_A2_GRID, 1 * FPS, T_A3_START, 1 * FPS)
            if a_tens > 0:
                self.f_tensor_title.x = int(self.CX - self.f_tensor_title.get_width() // 2)
                self.f_tensor_title.y = 65
                self.f_tensor_title.opacity = int(a_tens * 255)
                self.f_tensor_title.write(surface, frame, T_A2_GRID, int(1.0 * FPS))

        # ── 2.5 Fractal Tree (Recursive Algorithm) ──
        tree_alpha = fade(frame, T_A2_FRACTAL + FPS // 2, int(1.5 * FPS), T_A2_GRID - 1 * FPS, 1 * FPS)
        if tree_alpha > 0:
            tree_prog = ease_io(frame_window(frame, T_A2_FRACTAL + FPS // 2, T_A2_GRID - (T_A2_FRACTAL + FPS // 2) - int(1.5 * FPS)))
            zoom = lerp(1.0, 2.5, ease_in(frame_window(frame, T_A2_GRID - 2 * FPS, 2 * FPS)))
            self.draw_recursive_fractal(surface, tree_prog, tree_alpha, zoom)

        # Burst Particles
        for p in self.particles:
            p.draw(surface, frame)

        # ── 3. Space-Time Grid (Gravity Well) ──
        grid_alpha = fade(frame, T_A2_GRID, 1 * FPS, T_A3_START, 1 * FPS)
        if grid_alpha > 0:
            gw_prog = ease_io(frame_window(frame, T_A2_GRID + 1 * FPS, 2 * FPS))
            well_depth = 240.0 * gw_prog * self.scale

            points = np.zeros((self.grid_rows, self.grid_cols, 2))
            for r in range(self.grid_rows):
                for c in range(self.grid_cols):
                    nx = (c / (self.grid_cols - 1)) - 0.5
                    ny = (r / (self.grid_rows - 1)) - 0.5

                    x3d = nx * self.grid_size
                    y3d = ny * self.grid_size

                    dist = math.hypot(nx, ny)
                    warp = math.exp(-dist * 6.5)
                    z3d = -warp * well_depth

                    # Iso projection with decreased height factor
                    iso_x = (x3d - y3d) * 0.85
                    iso_y = (x3d + y3d) * 0.30 - z3d

                    sx = self.pixel_cx + iso_x
                    sy = self.pixel_cy + iso_y + 60.0 * self.scale

                    points[r, c] = [sx, sy]

            line_w = max(1, int(1.8 * self.scale))
            for r in range(self.grid_rows):
                for c in range(self.grid_cols):
                    p1 = (float(points[r, c, 0]), float(points[r, c, 1]))
                    dist = math.hypot((c / (self.grid_cols - 1)) - 0.5, (r / (self.grid_rows - 1)) - 0.5)
                    warp = math.exp(-dist * 6.5)

                    cr = int(lerp(COLOR_VIOLET_DEPTH[0], COLOR_CYAN_GLOW[0], warp))
                    cg = int(lerp(COLOR_VIOLET_DEPTH[1], COLOR_CYAN_GLOW[1], warp))
                    cb = int(lerp(COLOR_VIOLET_DEPTH[2], COLOR_CYAN_GLOW[2], warp))
                    color = (cr, cg, cb, int(grid_alpha * 230))

                    if c < self.grid_cols - 1:
                        p2 = (float(points[r, c + 1, 0]), float(points[r, c + 1, 1]))
                        surface.draw_line(color, p1, p2, width=line_w)
                    if r < self.grid_rows - 1:
                        p2 = (float(points[r + 1, c, 0]), float(points[r + 1, c, 1]))
                        surface.draw_line(color, p1, p2, width=line_w)

            # Luminous Celestial Mass at the Center of Gravity Well
            if gw_prog > 0.05:
                cr_cx, cr_cy = float(points[self.grid_rows // 2, self.grid_cols // 2, 0]), float(points[self.grid_rows // 2, self.grid_cols // 2, 1])
                mass_alpha = grid_alpha * gw_prog
                # Gravitational glowing rings
                pulse = 1.0 + 0.08 * math.sin(frame * 0.1)
                surface.draw_circle(
                    (*COLOR_ACCENT_GOLD, int(mass_alpha * 40)),
                    (int(cr_cx), int(cr_cy)), int(45 * self.scale * pulse)
                )
                surface.draw_circle(
                    (*COLOR_CYAN_GLOW, int(mass_alpha * 70)),
                    (int(cr_cx), int(cr_cy)), int(26 * self.scale * pulse)
                )
                surface.draw_circle(
                    (*COLOR_ACCENT_GOLD, int(mass_alpha * 240)),
                    (int(cr_cx), int(cr_cy)), int(14 * self.scale)
                )
                surface.draw_circle(
                    (*COLOR_TEXT_HERO, int(mass_alpha * 255)),
                    (int(cr_cx), int(cr_cy)), int(6 * self.scale)
                )

        # ── 4. Act 3: Final Knowledge Web (58.5s -> 89.0s) ──
        web_alpha = fade(frame, T_A3_WEB, 2 * FPS, T_END, FPS)
        if web_alpha > 0.001:
            time_t = (frame - T_A3_WEB) / float(FPS)
            radius_pix = self.web_sphere_radius * self.scale
            D_pix = 1200.0 * self.scale
            sphere_cx = self.pixel_cx
            sphere_cy = self.pixel_cy

            # Dignified celestial turntable rotation: steady Y rotation with gentle 10 deg celestial tilt (centered visual weight)
            rot_y = time_t * 0.18
            rot_x = math.radians(10.0) + 0.015 * math.sin(time_t * 0.10)
            rot_z = 0.0

            cx_x, sx_x = math.cos(rot_x), math.sin(rot_x)
            cy_y, sy_y = math.cos(rot_y), math.sin(rot_y)

            def rot_3d(x, y, z):
                # Rotate X (gentle celestial tilt)
                y1 = y * cx_x - z * sx_x
                z1 = y * sx_x + z * cx_x
                # Rotate Y (smooth continuous spin)
                x2 = x * cy_y + z1 * sy_y
                z2 = -x * sy_y + z1 * cy_y
                return x2, y1, z2

            def project_pt(xr, yr, zr):
                xr_p = xr * self.scale
                yr_p = yr * self.scale
                zr_p = zr * self.scale
                scale_3d = D_pix / max(200.0 * self.scale, D_pix + zr_p)
                sx = sphere_cx + xr_p * scale_3d
                sy = sphere_cy + yr_p * scale_3d
                return sx, sy, zr_p, scale_3d

            # ── 4.1 Node 3D Coordinates & Projections ──
            projected_nodes = []
            for i, form in enumerate(self.web_formulas):
                xr, yr, zr = rot_3d(*self.web_base_pts[i])
                sx, sy, zr_p, scale_3d = project_pt(xr, yr, zr)
                # Outward surface normal facing component (nz > 0 is front hemisphere, nz < 0 is back hemisphere)
                nz = -zr / self.web_sphere_radius
                projected_nodes.append((i, sx, sy, zr_p, scale_3d, form, nz))

            # ── 4.2 Split Armillary Sphere Rings into Back & Front Hemispheres ──
            back_ring_segs = []
            front_ring_segs = []
            for ring in self.armillary_rings:
                proj_ring = []
                for pt in ring:
                    xr, yr, zr = rot_3d(*pt)
                    proj_ring.append(project_pt(xr, yr, zr))

                N_pts = len(proj_ring)
                for k in range(N_pts):
                    p1 = proj_ring[k]
                    p2 = proj_ring[(k + 1) % N_pts]
                    z_mid = (p1[2] + p2[2]) * 0.5
                    t_z = clamp01((radius_pix - z_mid) / (2.0 * radius_pix))
                    if z_mid > 0:
                        back_ring_segs.append((p1, p2, t_z))
                    else:
                        front_ring_segs.append((p1, p2, t_z))

            # ── 4.3 Split Constellation Web Edges into Back & Front Hemispheres ──
            back_edges = []
            front_edges = []
            for (idx_a, idx_b) in self.web_edges:
                _, sx1, sy1, z1, _, _, _ = projected_nodes[idx_a]
                _, sx2, sy2, z2, _, _, _ = projected_nodes[idx_b]
                z_avg = (z1 + z2) * 0.5
                t_z = clamp01((radius_pix - z_avg) / (2.0 * radius_pix))
                if z_avg > 0:
                    back_edges.append((sx1, sy1, sx2, sy2, t_z))
                else:
                    front_edges.append((sx1, sy1, sx2, sy2, t_z))

            # Separate nodes into back hemisphere and front hemisphere
            back_nodes = [node for node in projected_nodes if node[3] > 0]
            front_nodes = [node for node in projected_nodes if node[3] <= 0]
            # Furthest to nearest sorting
            back_nodes.sort(key=lambda it: it[3], reverse=True)
            front_nodes.sort(key=lambda it: it[3], reverse=True)

            # ── LAYER 1: BACK WIREFRAME RINGS & BACK WEB EDGES ──
            for (p1, p2, t_z) in back_ring_segs:
                ring_alpha = int(web_alpha * lerp(25, 70, t_z * 2.0))
                ring_col = (
                    int(lerp(COLOR_BORDER[0], COLOR_CYAN_GLOW[0], t_z)),
                    int(lerp(COLOR_BORDER[1], COLOR_CYAN_GLOW[1], t_z)),
                    int(lerp(COLOR_BORDER[2], COLOR_CYAN_GLOW[2], t_z)),
                    ring_alpha
                )
                ring_w = max(1, int(lerp(0.8, 1.2, t_z) * self.scale))
                surface.draw_line(ring_col, (p1[0], p1[1]), (p2[0], p2[1]), width=ring_w)

            for (sx1, sy1, sx2, sy2, t_z) in back_edges:
                edge_alpha = int(web_alpha * lerp(35, 90, t_z * 2.0))
                edge_w = max(1, int(lerp(0.9, 1.4, t_z) * self.scale))
                edge_col = (
                    int(lerp(COLOR_BORDER[0], COLOR_CYAN_GLOW[0], t_z)),
                    int(lerp(COLOR_BORDER[1], COLOR_CYAN_GLOW[1], t_z)),
                    int(lerp(COLOR_BORDER[2], COLOR_CYAN_GLOW[2], t_z)),
                    edge_alpha
                )
                surface.draw_line(edge_col, (sx1, sy1), (sx2, sy2), width=edge_w)

            # Helper to draw formula capsules with generous padding and 3D surface integration
            def draw_node_capsule(node, is_front):
                i, sx, sy, zr_p, scale_3d, form, nz = node
                t_z = clamp01((radius_pix - zr_p) / (2.0 * radius_pix))

                if not is_front:
                    # Receding back hemisphere: translucent, atmospheric, clearly inside the sphere
                    node_alpha = lerp(0.20, 0.50, t_z * 2.0)
                    fill_alpha = web_alpha * node_alpha * 0.55
                    border_alpha = web_alpha * node_alpha * 0.40
                    formula_alpha = web_alpha * node_alpha * 0.80
                else:
                    # Heroic foreground hemisphere: crisp, vivid, commanding
                    front_ratio = (t_z - 0.5) * 2.0
                    node_alpha = 1.0
                    fill_alpha = web_alpha * 0.95
                    border_alpha = web_alpha * lerp(0.70, 1.0, front_ratio)
                    formula_alpha = web_alpha * 1.0

                fw = form.get_width()
                fh = form.get_height()
                # Generous padding ensuring clear top-bottom breathing room
                pad_x = 22.0
                pad_y = 14.0
                cw = fw + pad_x * 2.0
                ch = max(46.0, fh + pad_y * 2.0)
                pill_radius = ch * 0.5
                rrect = skia.RRect.MakeRectXY(
                    skia.Rect.MakeXYWH(-cw * 0.5, -ch * 0.5, cw, ch),
                    pill_radius, pill_radius
                )

                border_col = form.color[:3]

                # Perspective surface foreshortening: box subtly foreshortens horizontally as it curves around the sphere
                facing = max(0.0, nz) if is_front else 0.5
                sc_x = scale_3d * self.scale * lerp(0.85, 1.0, facing)
                sc_y = scale_3d * self.scale

                surface.canvas.save()
                surface.canvas.translate(sx, sy)
                surface.canvas.scale(sc_x, sc_y)

                # Glassmorphic pill fill
                fill_paint = skia.Paint(
                    Color=skia.ColorSetARGB(int(fill_alpha * 240), *COLOR_BG_CARD),
                    Style=skia.Paint.kFill_Style,
                    AntiAlias=True
                )
                surface.canvas.drawRRect(rrect, fill_paint)

                # Soft outer aura for frontmost nodes
                if is_front and t_z > 0.65:
                    glow_ratio = (t_z - 0.65) / 0.35
                    glow_paint = skia.Paint(
                        Color=skia.ColorSetARGB(int(web_alpha * 65 * glow_ratio), *border_col),
                        Style=skia.Paint.kStroke_Style,
                        StrokeWidth=2.4,
                        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 5.0),
                        AntiAlias=True
                    )
                    surface.canvas.drawRRect(rrect, glow_paint)

                # Precision capsule border (True inset rim: guarantees uniform thickness at semicircular ends)
                eff_bw = 2.0
                half_bw = eff_bw * 0.5
                inset_rect = skia.Rect.MakeXYWH(-cw * 0.5 + half_bw, -ch * 0.5 + half_bw, cw - eff_bw, ch - eff_bw)
                inset_r = max(0.0, pill_radius - half_bw)
                stroke_rrect = skia.RRect.MakeRectXY(inset_rect, inset_r, inset_r)
                stroke_paint = skia.Paint(
                    Color=skia.ColorSetARGB(int(border_alpha * 220), *border_col),
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=eff_bw,
                    AntiAlias=True
                )
                surface.canvas.drawRRect(stroke_rrect, stroke_paint)

                # Draw formula with generous padding
                form.x = 0
                form.y = 0
                form.opacity = int(formula_alpha * 255)
                form.draw(surface)

                surface.canvas.restore()

            # ── LAYER 2: BACK FORMULA BOXES ──
            # (Rendered behind the front hemisphere wireframe lines so they sit inside/behind the sphere)
            for node in back_nodes:
                draw_node_capsule(node, is_front=False)

            # ── LAYER 3: VOLUMETRIC CELESTIAL SINGULARITY CORE GLOW ──
            aura_r = int(round(220.0 * self.scale))
            aura_paint = skia.Paint(
                Color=skia.ColorSetARGB(int(web_alpha * 40), *COLOR_VIOLET_DEPTH),
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 45.0 * self.scale),
                AntiAlias=True
            )
            surface.canvas.drawCircle(sphere_cx, sphere_cy, aura_r * 0.75, aura_paint)

            core_r = int(round(80.0 * self.scale))
            cyan_core_paint = skia.Paint(
                Color=skia.ColorSetARGB(int(web_alpha * 55), *COLOR_CYAN_GLOW),
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 24.0 * self.scale),
                AntiAlias=True
            )
            surface.canvas.drawCircle(sphere_cx, sphere_cy, core_r * 0.65, cyan_core_paint)

            # ── LAYER 4: FRONT WIREFRAME RINGS & FRONT WEB EDGES ──
            # (These lines pass IN FRONT of the back hemisphere boxes, physically locking the boxes into 3D sphere volume)
            for (p1, p2, t_z) in front_ring_segs:
                ring_alpha = int(web_alpha * lerp(60, 140, (t_z - 0.5) * 2.0))
                ring_col = (
                    int(lerp(COLOR_BORDER[0], COLOR_CYAN_GLOW[0], t_z)),
                    int(lerp(COLOR_BORDER[1], COLOR_CYAN_GLOW[1], t_z)),
                    int(lerp(COLOR_BORDER[2], COLOR_CYAN_GLOW[2], t_z)),
                    ring_alpha
                )
                ring_w = max(1, int(lerp(1.1, 1.8, t_z) * self.scale))
                surface.draw_line(ring_col, (p1[0], p1[1]), (p2[0], p2[1]), width=ring_w)

            for (sx1, sy1, sx2, sy2, t_z) in front_edges:
                edge_alpha = int(web_alpha * lerp(110, 210, (t_z - 0.5) * 2.0))
                edge_w = max(1, int(lerp(1.3, 2.4, t_z) * self.scale))
                edge_col = (
                    int(lerp(COLOR_BORDER[0], COLOR_CYAN_GLOW[0], t_z)),
                    int(lerp(COLOR_BORDER[1], COLOR_CYAN_GLOW[1], t_z)),
                    int(lerp(COLOR_BORDER[2], COLOR_CYAN_GLOW[2], t_z)),
                    edge_alpha
                )
                surface.draw_line(edge_col, (sx1, sy1), (sx2, sy2), width=edge_w)

                # Vibrant foreground photonic aura
                glow_ratio = (t_z - 0.5) / 0.5
                aura_alpha = int(web_alpha * 75 * (glow_ratio * glow_ratio))
                surface.draw_line(
                    (*COLOR_CYAN_GLOW, aura_alpha),
                    (sx1, sy1), (sx2, sy2),
                    width=max(2, int(4.0 * self.scale))
                )

            # ── LAYER 5: FRONT FORMULA BOXES ──
            # (Foreground formulas ride proudly on the front surface of the sphere)
            for node in front_nodes:
                draw_node_capsule(node, is_front=True)

        # ── Dialogue HUD (Act 1: Binary Rain) ──
        if T_A1_START + 30 <= frame < T_A1_MAP - 30:
            text = "These digital ones and zeroes show how applied mathematics translates our physical world into technology."
            a_hud = fade(frame, T_A1_START + 30, 30, T_A1_MAP - 60, 30)
            revealed = typewriter(frame, T_A1_START + 30, len(text), cps=26)
            if a_hud > 0.001:
                self.ui.draw_dialogue_hud(
                    text=text,
                    speaker="NARRATOR",
                    revealed_chars=revealed,
                    frame=frame,
                    scale=self.scale,
                    pos=None,
                    box_w=1400,
                    name_w=250,
                    bg_color=(*COLOR_BG_SURFACE, 230),
                    border_color=(*COLOR_BORDER_HOT, 220),
                    name_bg_color=(*COLOR_BG_DARK, 255),
                    name_color=COLOR_CYAN_GLOW,
                    alpha=a_hud
                )

        # ── Smooth Fade In at Opening ──
        if frame < 25:
            a_in = 1.0 - (frame / 25.0)
            surface.draw_rect(Rect(0, 0, self.pixel_w, self.pixel_h), color=(0, 0, 0, int(a_in * 255)))

        # ── Smooth Cinematic Fade to Black at Ending ──
        end_fade = fade(frame, T_OUT, int(2.5 * FPS))
        if end_fade > 0.001:
            surface.draw_rect(Rect(0, 0, self.pixel_w, self.pixel_h), color=(0, 0, 0, int(end_fade * 255)))

    def draw_recursive_fractal(self, surface, progress, alpha, zoom):
        max_depth = 6
        current_max_depth = int(progress * max_depth) + 1
        frac_prog = (progress * max_depth) % 1.0

        def draw_branch(x, y, angle, length, depth):
            if depth > max_depth: return

            current_len = length
            if depth == current_max_depth:
                current_len = length * frac_prog
            elif depth > current_max_depth:
                return

            ex = x + math.cos(angle) * current_len
            ey = y - math.sin(angle) * current_len

            # Gradient from Cyan Glow to Neon Blue to Violet Depth
            t_depth = depth / max_depth
            if t_depth < 0.5:
                cr = int(lerp(COLOR_CYAN_GLOW[0], COLOR_NEON_BLUE[0], t_depth * 2.0))
                cg = int(lerp(COLOR_CYAN_GLOW[1], COLOR_NEON_BLUE[1], t_depth * 2.0))
                cb = int(lerp(COLOR_CYAN_GLOW[2], COLOR_NEON_BLUE[2], t_depth * 2.0))
            else:
                cr = int(lerp(COLOR_NEON_BLUE[0], COLOR_VIOLET_DEPTH[0], (t_depth - 0.5) * 2.0))
                cg = int(lerp(COLOR_NEON_BLUE[1], COLOR_VIOLET_DEPTH[1], (t_depth - 0.5) * 2.0))
                cb = int(lerp(COLOR_NEON_BLUE[2], COLOR_VIOLET_DEPTH[2], (t_depth - 0.5) * 2.0))
            color = (cr, cg, cb, int(alpha * 255))

            thickness = max(1, int((max_depth - depth + 1) * 1.1 * self.scale * zoom))
            surface.draw_line(color, (float(x), float(y)), (float(ex), float(ey)), width=thickness)

            # Terminal glowing bud at tips
            if depth == current_max_depth or depth == max_depth:
                surface.draw_circle(
                    (*COLOR_CYAN_GLOW, int(alpha * 220)),
                    (int(ex), int(ey)),
                    max(2, int(3.5 * self.scale * zoom))
                )

            next_len = length * 0.72

            if depth < current_max_depth:
                draw_branch(ex, ey, angle + math.pi / 4.5, next_len, depth + 1)
                draw_branch(ex, ey, angle, next_len * 0.95, depth + 1)
                draw_branch(ex, ey, angle - math.pi / 4.5, next_len, depth + 1)

        # Majestic tree growing upwards from bottom center
        root_x = float(self.pixel_cx)
        root_y = float(self.pixel_cy) + 240.0 * self.scale
        trunk_len = 125.0 * self.scale * zoom
        draw_branch(root_x, root_y, math.pi / 2, trunk_len, 1)


if __name__ == "__main__":
    ModernFrontendFinaleScene.run()
