"""Gridnum All of Maths — Scene 4: Euclidean Shapes & 3D Geometric Projections."""

import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

from clients.gridnum._brand.palette import (
    COLOR_BG_DARK,
    COLOR_BG_SURFACE,
    COLOR_BORDER,
    COLOR_BORDER_HOT,
    COLOR_CYAN_GLOW,
    COLOR_NEON_BLUE,
    COLOR_TEXT_HERO,
    COLOR_TEXT_PRIMARY,
)
from clients.gridnum.videos.all_of_maths._common import (
    StatelessParticle,
    ease_io,
    ease_out,
    frame_window,
    lerp,
    typewriter,
)
from engine import GameScene
from engine.assets import AssetRenderer
from engine.camera import Camera3D
from engine.environment import MathGridBackground
from engine.geometry import AngleArc
from engine.geometry.three_d import Cuboid3D, Sphere3D
from engine.geometry.two_d import Circle2D, Rect2D, RightTriangle2D
from engine.graphs import Axes
from engine.typesetting import Formula
from engine.ui import UIRenderer

LOGICAL_W = 1920
LOGICAL_H = 1080
FPS = 30
DURATION = 110.0
N_FRAMES = int(DURATION * FPS)

# -- Timings --
T_FADE_IN = 0
T_A1_VOID = int(2.0 * FPS)
T_A1_SNAP = int(10.0 * FPS)
T_A1_DRAW = int(12.0 * FPS)
T_A2_TILT = int(26.0 * FPS)
T_A3_DISSOLVE = int(46.0 * FPS)
T_A4_ZOOM = int(66.0 * FPS)
T_A5_ANIMATE = int(86.0 * FPS)
T_END = N_FRAMES

BG = COLOR_BG_DARK
BG_GRID = COLOR_BORDER


class GeometryEuclidScene(GameScene):

    def setup(self):
        self.add_sound("drone_mystery.wav", start_frame=0, gain_db=-2.0)
        self.add_sound("pop_multiple.wav", start_frame=T_A1_VOID, gain_db=0.0)
        self.add_sound("pop_multiple.wav", start_frame=T_A1_SNAP, gain_db=0.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A1_DRAW, gain_db=-1.0)
        self.add_sound("pop_multiple.wav", start_frame=T_A2_TILT, gain_db=0.0)
        self.add_sound("pop_multiple.wav", start_frame=T_A3_DISSOLVE, gain_db=0.0)
        self.add_sound("pop_multiple.wav", start_frame=T_A4_ZOOM, gain_db=0.0)
        self.add_sound("pop_multiple.wav", start_frame=T_A5_ANIMATE, gain_db=0.0)


        self.scene_length = N_FRAMES

        self.ui = UIRenderer(self, use_gl=True)

        self.assets = AssetRenderer(self)

        

        self.dialogue_lines = {

            0: "We must map abstract equations onto a spatial canvas to measure the physical universe.",

            1: "Geometry is the study of two-dimensional shapes that allows us to calculate surface areas.",

            2: "Geometry extends into three dimensions, which allows us to compute the volume of objects.",

            3: "Coordinate Geometry places shapes onto a numbered grid so that any equation can be drawn.",

            4: "Trigonometry focuses exclusively on the strict ratios between the angles and sides of right triangles.",

            5: "By knowing just one angle and one side length, we can mathematically extract vast unknown distances.",

        }



        # Setup Anim 1 objects (2D Grid, Rectangle, Circle)
        self.grid_2d = MathGridBackground(
            width=self.pixel_w,
            height=self.pixel_h,
            bg_color=BG,
            line_color=BG_GRID,
            cell_size=60,
            major_every=4,
            minor_opacity=0.08,
            major_opacity=0.20,
            scale=self.scale,
            vignette=False,
            spotlight=False
        )
        self.grid_2d.matrix_transform = (1.0, 1.0, 0.0, 1.0) # Start sheared like end of scene 3

        

        # Anim 1 Shapes (2D)
        self.rect2d = Rect2D(width=600, height=400, color=COLOR_CYAN_GLOW, stroke_width=8, easing="linear")
        self.circ2d = Circle2D(radius=200, color=COLOR_CYAN_GLOW, stroke_width=8, easing="linear")
        self.rect2d.x, self.rect2d.y = self.CX - 300, self.CY - 20
        self.circ2d.x, self.circ2d.y = self.CX + 400, self.CY - 20

        # Anim 2 Shapes (3D)
        self.cam3d = Camera3D(
            fov=60, screen_w=self.pixel_w, screen_h=self.pixel_h, near=1, far=10000
        )
        self.cam3d.set_pos(0, -600, 600)
        self.cam3d.set_look_at(0, 0, 0)

        self.cube3d = Cuboid3D(width=300, height=300, depth=300, edge_color=COLOR_CYAN_GLOW, color=COLOR_NEON_BLUE, cam=self.cam3d, stroke_width=8)
        self.cube3d.set_pos3d(-300, 40, 0)

        self.sphere3d = Sphere3D(radius=150, lat_div=20, lon_div=28, edge_color=COLOR_CYAN_GLOW, color=COLOR_NEON_BLUE, cam=self.cam3d, stroke_width=1.5)
        self.sphere3d.set_pos3d(400, 40, 0)

        # Anim 3 (Deterministic Dissolve to Algebra)
        rng_dissolve = random.Random(404)
        cx_c, cy_c = self.camera.transform(-300, -25)
        cx_s, cy_s = self.camera.transform(400, -25)
        self.dissolve_particles = [
            StatelessParticle(
                T_A3_DISSOLVE,
                cx_c if i < 200 else cx_s,
                cy_c if i < 200 else cy_s,
                COLOR_CYAN_GLOW if i % 2 == 0 else COLOR_NEON_BLUE,
                scale=self.scale,
                rng=rng_dissolve,
            )
            for i in range(400)
        ]

        self.axes = Axes(
            x_min=-3.2, x_max=3.2, y_min=-2.4, y_max=2.4,
            x_step=1, y_step=1, # Ensure ticks are visible
            width=800, height=600,
            tick_font_size=24
        )

        self.f_circle = Formula(r"$x^2 + y^2 = r^2$", font_size=56, color=COLOR_TEXT_HERO)
        self.circ_mag2d = Circle2D(
            radius=250,
            color=COLOR_CYAN_GLOW,
            show_radius=True,
            radius_name="$r$",
            radius_angle=55.0,
            radius_label_offset=(55.0, 15.0),
            stroke_width=8
        )
        self.circ_mag2d.x, self.circ_mag2d.y = 0, 0

        # Anim 4 & 5 (Trig)
        self.arc = AngleArc(radius=120, color=COLOR_CYAN_GLOW, stroke=4)
        # GameScene 4 Trigonometry Heading
        self.f_trig = Formula(r"\textbf{Trigonometry}", font_size=80, color=COLOR_TEXT_HERO, setup=r"\usepackage{amsmath}")

        # Right Triangle
        self.tri_2d = RightTriangle2D(
            base=600,
            height=520,
            show_right_angle=True,
            right_angle_size=80,
            show_theta=True,
            theta_radius=180,
            theta_label=r"$\theta$",
            stroke_width=8,
            show_vertices=False
        )
        # Ratio Texts
        self.f_sin = Formula(r"$\sin(\theta) = \frac{p \vphantom{bp}}{h \vphantom{bp}}$", font_size=46, color=COLOR_TEXT_HERO)
        self.f_cos = Formula(r"$\cos(\theta) = \frac{b \vphantom{bp}}{h \vphantom{bp}}$", font_size=46, color=COLOR_TEXT_HERO)
        self.f_tan = Formula(r"$\tan(\theta) = \frac{p \vphantom{bp}}{b \vphantom{bp}}$", font_size=46, color=COLOR_TEXT_HERO)

        # Top Headings
        setup = r"\usepackage{xcolor}"
        self.f_lin_alg = Formula(r"\textbf{Linear Algebra}", font_size=80, color=COLOR_TEXT_HERO, setup=setup)
        self.f_geo = Formula(r"\textbf{Geometry}", font_size=80, color=COLOR_TEXT_HERO, setup=setup)
        self.f_coord = Formula(r"\textbf{Coordinate Geometry}", font_size=80, color=COLOR_TEXT_HERO, setup=setup)

        # Animation 1 abstract equation (Opening formula)
        self.f_eq = Formula(
            r"$T(arrow(v)) = A arrow(v)$",
            font_size=96,
            color=COLOR_TEXT_PRIMARY
        )

        

    def _sync_frame_state(self, frame):
        self._synced_frame = frame
        # Update 3D rotations for Anim 2
        if T_A2_TILT <= frame < T_A4_ZOOM:
            rx = (frame - T_A2_TILT) * 1.5
            ry = (frame - T_A2_TILT) * 2.0

            self.cube3d.set_rotation(rx, ry, 0)
            self.sphere3d.set_rotation(0, ry, 0)
        elif frame < T_A2_TILT:
            self.cube3d.set_rotation(0, 0, 0)
            self.sphere3d.set_rotation(0, 0, 0)

    def update(self, frame):
        self._sync_frame_state(frame)

    def draw(self, frame):
        if getattr(self, "_synced_frame", None) != frame:
            self._sync_frame_state(frame)

        # Background

        self.screen.fill(BG)



        class _MyCam:
            def __init__(self, zoom, x, y, cx, cy, screen_w=1920, screen_h=1080):
                self.zoom = zoom
                self.x = x
                self.y = y
                self.cx = cx
                self.cy = cy
                self.screen_w = screen_w
                self.screen_h = screen_h
                self.base_zoom = zoom

            def transform(self, px, py):
                return self.cx + (px - self.x) * self.zoom, self.cy + (py - self.y) * self.zoom

            def scale(self, val):
                return val * self.zoom

        my_cam = _MyCam(self.scale, self.CX, self.CY, self.pixel_cx, self.pixel_cy, self.pixel_w, self.pixel_h)



        

        # ── LAYER 1: The Grid & Void Math ──

        # Warp from abstract dimensions before snapping

        if frame < T_A1_SNAP + 30:

            warp_t = frame / FPS

            m00 = 1.0 + 0.3 * math.sin(warp_t * 1.5)

            m01 = 1.0 + 0.4 * math.cos(warp_t * 1.2)

            m11 = 1.0 + 0.2 * math.sin(warp_t * 2.0)

            

            t_snap = ease_io(frame_window(frame, T_A1_SNAP, 30))

            

            cur_m00 = lerp(m00, 1.0, t_snap)

            cur_m01 = lerp(m01, 0.0, t_snap)

            cur_m11 = lerp(m11, 1.0, t_snap)

            

            self.grid_2d.matrix_transform = (cur_m00, cur_m01, 0.0, cur_m11)

            

            # Draw grid FIRST so it doesn't overwrite the matrix and vector field

            self.grid_2d.draw(self.screen, frame)

            

            # Abstract equation pulling from the void

            a_void = 1.0 - t_snap

            if a_void > 0:

                prog = frame_window(frame, 0, 60) # writes out over 2 seconds

                

                # The equation floats in the void
                self.f_eq.x = self.CX - self.f_eq.get_width() // 2

                # Float on Y axis
                self.f_eq.y = self.CY - self.f_eq.get_height() // 2 - 30

                self.f_eq.opacity = int(255 * min(1.0, a_void * 1.5))
                self.f_eq.write(self.screen, frame, start_frame=0, duration_frames=60)

                # Draw the heading floating out
                self.f_lin_alg.x = self.CX - self.f_lin_alg.get_width() // 2
                self.f_lin_alg.y = 65
                self.f_lin_alg.opacity = int(255 * a_void)
                self.f_lin_alg.draw(self.screen)

                

        else:

            self.grid_2d.matrix_transform = (1.0, 0.0, 0.0, 1.0)

            self.grid_2d.draw(self.screen, frame)

        

        # ── LAYER 2: Anim 1 Shapes ──
        if T_A1_DRAW <= frame < T_A2_TILT:
            t_draw_rect = ease_io(frame_window(frame, T_A1_DRAW, 60))
            t_draw_circ = ease_io(frame_window(frame, T_A1_DRAW + 30, 60))

            a_fade = 1.0 - ease_io(frame_window(frame, 740, 30)) if frame >= 740 else 1.0
            eff_alpha = int(255 * a_fade)
            if eff_alpha > 0:
                self.screen.save_layer_alpha(alpha=eff_alpha)
                if t_draw_rect > 0.001:
                    self.rect2d.progress = t_draw_rect
                    self.rect2d.x, self.rect2d.y = self.CX - 300, self.CY - 20
                    self.rect2d.draw(self.screen, camera=my_cam)

                if t_draw_circ > 0.001:
                    self.circ2d.progress = t_draw_circ
                    self.circ2d.x, self.circ2d.y = self.CX + 400, self.CY - 20
                    self.circ2d.draw(self.screen, camera=my_cam)
                self.screen.restore()

        # ── LAYER 3: Anim 2 (3D Projection) ──
        if T_A2_TILT <= frame < T_A3_DISSOLVE + 30:
            a_dissolve = 1.0 - ease_out(frame_window(frame, T_A3_DISSOLVE, 15)) if frame >= T_A3_DISSOLVE else 1.0

            self.cube3d.progress = 1.0
            self.sphere3d.progress = 1.0
            self.cube3d.opacity = int(255 * a_dissolve)
            self.sphere3d.opacity = int(255 * a_dissolve)

            if self.cube3d.opacity > 0:
                self.cube3d.draw(self.screen)
            if self.sphere3d.opacity > 0:
                self.sphere3d.draw(self.screen)

        # ── LAYER 4: Anim 3 (Dissolve & Algebra) ──
        if frame >= T_A3_DISSOLVE:
            for p in self.dissolve_particles:
                p.draw(self.screen, frame)
            
            a_alg = 1.0 - ease_io(frame_window(frame, T_A4_ZOOM, 30))
            if a_alg > 0.01:
                self.screen.save_layer_alpha(alpha=int(255 * a_alg))
                t_draw_axes = ease_out(frame_window(frame, T_A3_DISSOLVE + 30, 90))
                t_draw_circ = ease_out(frame_window(frame, T_A3_DISSOLVE + 120, 150))
                t_slide     = ease_io(frame_window(frame, T_A3_DISSOLVE + 270, 90))
                
                slide_x = -340 * t_slide
                offset_y = 70
                
                if t_draw_axes > 0.01:
                    # Draw Axes
                    self.axes.progress = t_draw_axes
                    self.axes.x, self.axes.y = self.CX + slide_x, self.CY + offset_y
                    self.axes.draw(self.screen, camera=my_cam)
                    
                if t_draw_circ > 0.01:
                    # Draw Magenta Circle
                    self.circ_mag2d.progress = t_draw_circ
                    self.circ_mag2d.x, self.circ_mag2d.y = self.CX + slide_x, self.CY + offset_y
                    pulse = 0.8 + 0.2 * math.sin(frame * 0.15)
                    self.circ_mag2d.opacity = int(255 * pulse)
                    self.circ_mag2d.draw(self.screen, camera=my_cam)

                if t_slide > 0.01:
                    # Draw formula slowly on the right (aligned with x-axis)
                    self.f_circle.x = self.CX + 200
                    mapped_cy = self.CY + int(offset_y)
                    self.f_circle.y = mapped_cy - 51
                    self.f_circle.write(self.screen, frame, start_frame=T_A3_DISSOLVE + 330, duration_frames=120)
                self.screen.restore()

        # ── LAYER 5: Anim 4 & 5 (Trigonometry) ──
        if frame >= T_A4_ZOOM:
            t_zoom = ease_io(frame_window(frame, T_A4_ZOOM, 120))
            if t_zoom > 0.01:
                self.screen.save_layer_alpha(alpha=int(255 * t_zoom))
                # Trigonometry Heading
                self.f_trig.x = self.CX - self.f_trig.get_width() // 2
                self.f_trig.y = 65
                self.f_trig.write(self.screen, frame, T_A4_ZOOM, 45)
                
                # Draw Triangle
                if frame >= T_A5_ANIMATE:
                    t_slide5 = ease_io(frame_window(frame, T_A5_ANIMATE, 60))
                    self.tri_2d.x = self.CX + 50 - 350 * t_slide5
                    
                    # Dynamically set side labels after sliding
                    if frame >= T_A5_ANIMATE + 60:
                        if not self.tri_2d.side_names:
                            self.tri_2d.side_names = (r"p", r"b", r"h")
                            self.tri_2d._init_labels()
                    else:
                        self.tri_2d.side_names = None
                        self.tri_2d._formulas.pop('side_0', None)
                        self.tri_2d._formulas.pop('side_1', None)
                        self.tri_2d._formulas.pop('side_2', None)
                else:
                    self.tri_2d.x = self.CX + 50
                    self.tri_2d.side_names = None
                    self.tri_2d._formulas.pop('side_0', None)
                    self.tri_2d._formulas.pop('side_1', None)
                    self.tri_2d._formulas.pop('side_2', None)
                    
                slide_y5 = int(55 * t_slide5) if frame >= T_A5_ANIMATE else 0
                self.tri_2d.y = self.CY - 20 + slide_y5
                self.tri_2d.progress = t_zoom
                self.tri_2d.draw(self.screen, camera=my_cam)
                    
                # Anim 5 Text
                if frame >= T_A5_ANIMATE:
                    f_x = self.CX + 280
                    f_gap = 48
                    center_stack_y = 575

                    # Cosine centered in 3-ratio stack (matching right angle triangle level)
                    self.f_cos.x = f_x
                    self.f_cos.y = center_stack_y - self.f_cos.get_height() // 2

                    # Sine above Cosine
                    self.f_sin.x = f_x
                    self.f_sin.y = self.f_cos.y - f_gap - self.f_sin.get_height()

                    # Tangent below Cosine
                    self.f_tan.x = f_x
                    self.f_tan.y = self.f_cos.y + self.f_cos.get_height() + f_gap

                    self.f_sin.write(self.screen, frame, start_frame=T_A5_ANIMATE + 60, duration_frames=30)
                    self.f_cos.write(self.screen, frame, start_frame=T_A5_ANIMATE + 90, duration_frames=30)
                    self.f_tan.write(self.screen, frame, start_frame=T_A5_ANIMATE + 120, duration_frames=30)
                self.screen.restore()



        # ── OVERLAYS: Headings ──

        if frame >= T_A1_SNAP and frame < T_A3_DISSOLVE + 30:

            a_geo = 1.0

            if frame < T_A1_SNAP + 30:

                a_geo = ease_io(frame_window(frame, T_A1_SNAP, 30))

            elif frame >= T_A3_DISSOLVE:

                a_geo = 1.0 - ease_io(frame_window(frame, T_A3_DISSOLVE, 30))

                

            if a_geo > 0.01:

                self.f_geo.x = self.CX - self.f_geo.get_width() // 2

                self.f_geo.y = 65

                self.f_geo.opacity = int(255 * a_geo)

                self.f_geo.write(self.screen, frame, T_A1_SNAP, 45)



        if frame >= T_A3_DISSOLVE + 30 and frame < T_A4_ZOOM + 45:

            a_coord = 1.0

            if frame < T_A3_DISSOLVE + 60:

                a_coord = ease_io(frame_window(frame, T_A3_DISSOLVE + 30, 30))

            elif frame >= T_A4_ZOOM:

                a_coord = 1.0 - ease_io(frame_window(frame, T_A4_ZOOM, 45))

                

            if a_coord > 0.01:

                self.f_coord.x = self.CX - self.f_coord.get_width() // 2

                self.f_coord.y = 65

                self.f_coord.opacity = int(255 * a_coord)

                self.f_coord.write(self.screen, frame, T_A3_DISSOLVE + 30, 45)



        self._draw_dialogue(frame)



    def _draw_dialogue(self, frame):

        segments = [

            (0, T_A1_SNAP, 0, 0, True),

            (T_A1_SNAP, T_A2_TILT, T_A1_DRAW, 1, True),

            (T_A2_TILT + 15, T_A3_DISSOLVE, T_A2_TILT + 15, 2, True),

            # HUD removed for Anim 3 (T_A3_DISSOLVE to T_A4_ZOOM)

            (T_A4_ZOOM + 15, T_A5_ANIMATE, T_A4_ZOOM + 15, 4, True),

            # HUD removed for Anim 5 (T_A5_ANIMATE to T_END)

        ]



        text, start_f, end_f, ts, idx, do_fade = "", 0, 0, 0, 0, True

        for s_start, s_end, s_ts, s_idx, s_fade in segments:

            if s_start <= frame < s_end:

                text, start_f, end_f, ts, idx, do_fade = self.dialogue_lines[s_idx], s_start, s_end, s_ts, s_idx, s_fade

                break

                

        if not text or frame < ts: return

        

        revealed = typewriter(frame, ts, len(text), cps=40)

        

        a_hud = 1.0

        if do_fade and frame > end_f - 30:

            a_hud = max(0.0, (end_f - frame) / 30.0)

            

        if a_hud > 0:
            self.ui.draw_dialogue_hud(
                text=text, 
                revealed_chars=revealed, 
                frame=frame, 
                scale=self.scale, 
                pos=(260, 870), 
                box_w=1400, 
                name_w=250,
                bg_color=(*COLOR_BG_SURFACE, 230),
                border_color=(*COLOR_BORDER_HOT, 220),
                name_bg_color=(*COLOR_BG_DARK, 255),
                name_color=COLOR_CYAN_GLOW,
                alpha=a_hud
            )



if __name__ == "__main__":
    GeometryEuclidScene.run()

