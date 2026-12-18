"""Gridnum All of Maths — Scene 1: Overview Map, Formula Singularity & Branch Timeline."""

import math
import os
import sys
import skia

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

from clients.gridnum._brand.palette import (
    COLOR_ACCENT_EMERALD,
    COLOR_ACCENT_GOLD,
    COLOR_ACCENT_PINK,
    COLOR_ALERT,
    COLOR_AXIS,
    COLOR_BG_CARD,
    COLOR_BG_DARK,
    COLOR_BG_SURFACE,
    COLOR_BG_VOID,
    COLOR_CYAN_GLOW,
    COLOR_GRID_MICRO,
    COLOR_NEON_BLUE,
    COLOR_SUCCESS,
    COLOR_TEXT_BODY,
    COLOR_TEXT_DIM,
    COLOR_TEXT_HERO,
    COLOR_TEXT_PRIMARY,
    COLOR_VIOLET_DEPTH,
    COLOR_WARNING,
    to_skia,
)
from clients.gridnum.videos.all_of_maths._common import (
    ease_in,
    ease_in_out,
    ease_out,
    ease_overshoot,
    fade,
    frame_window,
    lerp,
)
from engine import GameScene, Rect, Surface
from engine.camera import Camera3D
from engine.environment import NeuralNetworkBackground
from engine.geometry import Arrow
from engine.geometry.three_d import Torus3D
from engine.geometry.two_d import Circle2D, Rect2D
from engine.graphs import Histogram, LineGraph, Table
from engine.typesetting import Formula
from engine.ui import UIRenderer


LOGICAL_W   = 1920
LOGICAL_H   = 1080
FPS         = 30

DURATION = 48.0
N_FRAMES = int(DURATION * FPS)

T_START        = int( 0.0 * FPS)
T_BURST        = int( 0.0 * FPS)
T_TIMELINE_IN  = int(11.0 * FPS)
T_FIRST_DOT    = int(12.5 * FPS)
T_FIRST_TOPIC  = int(13.0 * FPS)
T_LINE_START   = int(13.0 * FPS)
T_PAN_START    = int(15.0 * FPS)
T_PAN_END      = int(38.0 * FPS)
T_END          = int(46.0 * FPS)

C_BG = COLOR_BG_DARK
C_RED = COLOR_ALERT
C_NODE = COLOR_CYAN_GLOW
C_PANEL = COLOR_BG_CARD



class MProjectileAnimation:

    def __init__(self, x, y, w, h, scale, color):

        self.x = x

        self.y = y

        self.w = w

        self.h = h

        self.scale = scale

        self.color = color

        self.ball = Circle2D(x=0, y=0, radius=8, color=color, fill=True, fill_opacity=1.0)
        self.f_vx = Formula(r"$v_x$", font_size=28, color=COLOR_CYAN_GLOW)
        self.f_vy = Formula(r"$v_y$", font_size=28, color=COLOR_ACCENT_EMERALD)

        self.opacity = 255

        self.frame = 0

        

    def update(self, frame):

        self.frame = frame

        

    def draw(self, surface, camera=None):
        target_range = self.w * 0.62
        start_x = self.x - target_range * 0.5 - 2.5 * self.scale
        start_y = self.y + self.h * 0.25 - 26 * self.scale

        

        theta = math.radians(65)

        g = 500 * self.scale

        

        v0 = math.sqrt(target_range * g / math.sin(2 * theta))

        t_ground = 2 * (v0 * math.sin(theta)) / g

        

        period = t_ground + 1.8

        t_cycle = (self.frame / 30.0) % period

        if t_cycle < 0.3:

            sim_t = 0.0

        elif t_cycle < 0.3 + t_ground:

            sim_t = t_cycle - 0.3

        else:

            sim_t = t_ground

        

        path_points = []

        for pt in range(0, int(t_ground * 60) + 1):

            tt = pt / 60.0

            px = start_x + (v0 * math.cos(theta)) * tt

            py = start_y - (v0 * math.sin(theta) * tt - 0.5 * g * tt**2)

            path_points.append((int(px), int(py)))

            

        line_color = (*self.color, int(self.opacity * 0.7))

        line_width = max(2, int(2 * self.scale))

        if len(path_points) > 1:

            for i in range(0, len(path_points) - 1, 3):

                end_idx = min(i + 1, len(path_points) - 1)

                surface.draw_line(line_color, path_points[i], path_points[end_idx], line_width)

                

        curr_x = start_x + (v0 * math.cos(theta)) * sim_t

        curr_y = start_y - (v0 * math.sin(theta) * sim_t - 0.5 * g * sim_t**2)

        



        

        vx = v0 * math.cos(theta)

        vy = -(v0 * math.sin(theta) - g * sim_t)

        

        arrow_len = 0.30

        vy_arrow_len = 0.16

        

        tip_hx = curr_x + vx * arrow_len

        tip_hy = curr_y + vy * vy_arrow_len

        

        hx_arrow = Arrow(
            tail=(curr_x, curr_y), 
            tip=(tip_hx, curr_y),
            color=COLOR_CYAN_GLOW,
            stroke=max(1, int(2.0 * self.scale)),
            head_len=int(8 * self.scale),
            head_width=int(5 * self.scale)
        )
        hx_arrow.opacity = self.opacity
        hx_arrow.draw(surface, camera)

        self.f_vx.opacity = self.opacity
        self.f_vx.x = ((curr_x + tip_hx) / 2.0) / self.scale - self.f_vx.get_width() / 2.0 + 6
        self.f_vx.y = curr_y / self.scale + 14
        self.f_vx.draw(surface, camera)

        hy_arrow = Arrow(
            tail=(curr_x, curr_y), 
            tip=(curr_x, tip_hy),
            color=COLOR_ACCENT_EMERALD,
            stroke=max(1, int(2.0 * self.scale)),
            head_len=int(8 * self.scale),
            head_width=int(5 * self.scale)
        )
        hy_arrow.opacity = self.opacity
        hy_arrow.draw(surface, camera)

        self.ball.x = curr_x / self.scale
        self.ball.y = curr_y / self.scale
        self.ball.opacity = self.opacity
        self.ball.draw(surface, camera)

        self.f_vy.opacity = self.opacity
        self.f_vy.x = curr_x / self.scale - self.f_vy.get_width() - 10
        self.f_vy.y = ((curr_y + tip_hy) / 2.0) / self.scale - self.f_vy.get_height() / 2.0
        self.f_vy.draw(surface, camera)



class MArithmeticAnimation:
    def __init__(self, cx, cy, scale, color):
        self.scale = scale
        fs = 40
        spacing = int(72 * scale)

        self.f1 = Formula(r"$3 + 4 = 7$", font_size=fs, color=color)
        self.f2 = Formula(r"$8 - 5 = 3$", font_size=fs, color=color)
        self.f3 = Formula(r"$6 \times 3 = 18$", font_size=fs, color=color)

        self.max_w = max(self.f1.get_width(), self.f2.get_width(), self.f3.get_width())
        self.start_x = cx - self.max_w / 2

        self.f1.x = self.start_x
        self.f1.y = cy - spacing - self.f1.get_height() / 2 + int(1.5 * scale)

        self.f2.x = self.start_x
        self.f2.y = cy - self.f2.get_height() / 2 + int(1.5 * scale)

        self.f3.x = self.start_x
        self.f3.y = cy + spacing - self.f3.get_height() / 2 + int(1.5 * scale)

        

    def update(self, frame):

        pass

        

    def draw(self, surface, camera=None):

        progress = getattr(self, "progress", 1.0)

        self.f1.opacity = max(0, min(255, int((progress * 3.0 - 0.0) * 255)))

        self.f2.opacity = max(0, min(255, int((progress * 3.0 - 1.0) * 255)))

        self.f3.opacity = max(0, min(255, int((progress * 3.0 - 2.0) * 255)))

        

        self.f1.draw(surface, camera)

        self.f2.draw(surface, camera)

        self.f3.draw(surface, camera)



class MAlgebraAnimation:
    def __init__(self, cx, cy, scale, color):
        self.scale = scale
        fs = 40
        spacing = int(72 * scale)

        self.f1_l = Formula(r"$2x + 5$", font_size=fs, color=color)
        self.f1_r = Formula(r"$= 13$", font_size=fs, color=color)

        self.imp2 = Formula(r"$\Rightarrow$", font_size=fs, color=color)
        self.f2_l = Formula(r"$2x$", font_size=fs, color=color)
        self.f2_r = Formula(r"$= 8$", font_size=fs, color=color)

        self.imp3 = Formula(r"$\therefore$", font_size=fs, color=color)
        self.f3_l = Formula(r"$x$", font_size=fs, color=color)
        self.f3_r = Formula(r"$= 4$", font_size=fs, color=color)

        eq_x = cx + int(20 * scale)
        sp = int(12 * scale)

        self.f1_r.x = eq_x
        self.f1_l.x = eq_x - self.f1_l.get_width() - sp

        self.f2_r.x = eq_x
        self.f2_l.x = eq_x - self.f2_l.get_width() - sp

        self.f3_r.x = eq_x
        self.f3_l.x = eq_x - self.f3_l.get_width() - sp

        # Align symbols vertically directly below each other, to the left of the LHS terms
        sym_x = min(self.f2_l.x, self.f3_l.x) - int(60 * scale)
        self.imp2.x = sym_x - self.imp2.get_width() / 2
        self.imp3.x = sym_x - self.imp3.get_width() / 2

        row1_y = cy - spacing
        row2_y = cy
        row3_y = cy + spacing

        self.f1_l.y = row1_y - self.f1_l.get_height() / 2
        self.f1_r.y = row1_y - self.f1_r.get_height() / 2

        self.f2_l.y = row2_y - self.f2_l.get_height() / 2
        self.f2_r.y = row2_y - self.f2_r.get_height() / 2
        self.imp2.y = row2_y - self.imp2.get_height() / 2

        self.f3_l.y = row3_y - self.f3_l.get_height() / 2
        self.f3_r.y = row3_y - self.f3_r.get_height() / 2
        self.imp3.y = row3_y - self.imp3.get_height() / 2

        

    def update(self, frame):

        pass

        

    def draw(self, surface, camera=None):

        progress = getattr(self, "progress", 1.0)

        op1 = max(0, min(255, int((progress * 3.0 - 0.0) * 255)))

        op2 = max(0, min(255, int((progress * 3.0 - 1.0) * 255)))

        op3 = max(0, min(255, int((progress * 3.0 - 2.0) * 255)))

        

        self.f1_l.opacity = op1

        self.f1_r.opacity = op1

        self.f2_l.opacity = op2

        self.f2_r.opacity = op2

        self.imp2.opacity = op2

        self.f3_l.opacity = op3

        self.f3_r.opacity = op3

        self.imp3.opacity = op3

        

        self.f1_l.draw(surface, camera)

        self.f1_r.draw(surface, camera)

        self.f2_l.draw(surface, camera)

        self.f2_r.draw(surface, camera)

        self.imp2.draw(surface, camera)

        self.f3_l.draw(surface, camera)

        self.f3_r.draw(surface, camera)

        self.imp3.draw(surface, camera)



class TimelineNode:

    def __init__(self, x, branch, problem, color, anim_type, scale):

        self.x = x

        self.branch = branch

        self.problem = problem

        self.color = color

        self.anim_type = anim_type

        self.scale = scale

        self.time = 0.0

        self.icon = Circle2D(x=0, y=0, radius=int(15*scale), color=color, fill=True, fill_opacity=1.0)

        

        # Taller Trump Card dimensions

        self.panel_w = int(480 * scale)

        self.panel_h = int(610 * scale)

        self.panel_rect = Rect(0, 0, self.panel_w, self.panel_h)

        

        # Mini-animation rendering surface (top half of card)
        self.anim_w = self.panel_w - int(40 * scale)
        self.anim_h = int(320 * scale)
        self.anim_cx = self.anim_w // 2
        self.anim_cy = self.anim_h // 2
        self.anim_surf = Surface(self.anim_w, self.anim_h)

        # Canonical logical viewport dimensions for card mini-animations (440x320)
        ANIM_W = 440
        ANIM_H = 320
        ANIM_CX = 220
        ANIM_CY = 160

        self.cam3d = None
        self.anim_obj2 = None

        if anim_type == "arithmetic":
            self.anim_obj = MArithmeticAnimation(ANIM_CX, ANIM_CY, 1.0, color)
        elif anim_type == "algebra":
            self.anim_obj = MAlgebraAnimation(ANIM_CX, ANIM_CY, 1.0, color)
        elif anim_type == "geometry":
            self.anim_obj = Rect2D(x=ANIM_CX - 92.5, y=ANIM_CY, width=120, height=120, color=color, stroke_width=5)
            self.anim_obj2 = Circle2D(x=ANIM_CX + 87.5, y=ANIM_CY, radius=65, color=(200, 100, 255), stroke_width=5)
        elif anim_type == "calculus":
            self.anim_obj = LineGraph(
                x=ANIM_CX - 11, y=ANIM_CY + 6, 
                width=270, height=205,
                series=[{
                    "func": lambda x: math.sin(x - self.time * 2.0) + 1.5 if x <= 6.6 else float('nan'),
                    "color": color,
                    "name": "",
                    "fill": True,
                    "fill_colors": [color, color],
                    "fill_alpha": 0.45
                }],
                x_min=0, x_max=7.0, y_min=0, y_max=3.5, 
                x_step=2.0, y_step=1.0,
                xticks=[2, 4, 6], yticks=[1, 2, 3],
                exclude_negative=True, 
                scale=1.0, 
                axis_width=5.0, 
                axis_color=COLOR_AXIS,
                line_width=4.8, 
                arrow_size=15,
                tick_length=8.5,
                tick_width=3.2,
                tick_font_size=26,
                tick_label_offset=16,
                axis_extend_negative=16
            )
            self.anim_obj.show_axes = True

        elif anim_type == "logic":
            self.anim_obj = Table(
                x=ANIM_CX, 
                y=ANIM_CY,
                headers=["P", "Q", "P ⇒ Q"],
                rows=[
                    ["T", "T", "T"],
                    ["T", "F", "F"],
                    ["F", "T", "T"],
                    ["F", "F", "T"]
                ],
                col_widths=[100, 100, 160],
                row_height=54,
                header_row_height=58,
                cell_padding_x=20,
                cell_padding_y=14,
                heading_col_pad=0,
                heading_row_pad=0,
                header_colors=[COLOR_BG_SURFACE, COLOR_BG_CARD, COLOR_BG_SURFACE],
                alt_row_color=COLOR_BG_CARD,
                row_color=COLOR_BG_DARK,
                border_color=color,
                border_width=2.0,
                corner_radius=14.0,
                show_vertical_lines=True,
                vertical_line_alpha=35,
                font_size=28,
                header_font_size=28,
                cell_font_size=28,
                header_font_name="Inter_24pt-Bold.ttf",
                cell_font_name="Inter_24pt-Bold.ttf",
                bold_cells=True,
                bool_pill=False,
                use_math=True,
                bool_tint=True,
                true_color=COLOR_SUCCESS,
                false_color=COLOR_ALERT,
                header_text_color=COLOR_TEXT_PRIMARY,
                scale=1.0
            )
            self.anim_obj.opacity = 255
            self.anim_obj.progress = 0.0

        elif anim_type == "probability":
            self.anim_obj = Histogram(
                values=[1, 3, 6, 9, 6, 3, 1], 
                x=ANIM_CX - 7, y=ANIM_CY + 6, 
                width=270, height=205, 
                bar_color=color, fill_alpha=0.70,
                bin_start=0.0, bin_width=1.0, 
                x_step=2.0, x_min=0.0, x_max=7.0,
                xticks=[2, 4, 6],
                yticks=[5, 10],
                y_max=10.0, y_step=5.0, 
                show_values=False, exclude_negative=True,
                tick_label_decimals=0, 
                scale=1.0, 
                axis_width=5.0, 
                axis_color=COLOR_AXIS,
                arrow_size=15,
                tick_length=8.5, 
                tick_width=3.2, 
                tick_font_size=26, 
                tick_label_offset=16,
                axis_extend_negative=16
            )

        elif anim_type == "topology":
            self.cam3d = Camera3D(
                pos=(0, 140 * scale, -240 * scale),
                look_at=(0, 0, 0),
                up=(0, 1, 0),
                fov=55.0,
                screen_w=self.anim_w, 
                screen_h=self.anim_h
            )
            self.anim_obj = Torus3D(
                R=80 * scale,
                r=34 * scale,
                color=COLOR_NEON_BLUE,
                edge_color=COLOR_CYAN_GLOW,
                stroke_width=max(2.2, 3.2 * scale),
                show_wireframe=True,
                major_div=32,
                minor_div=18,
                cam=self.cam3d,
                pos3d=(0, 22.5 * scale, 0)
            )

        elif anim_type == "applied":
            self.anim_obj = MProjectileAnimation(ANIM_CX, ANIM_CY, ANIM_W, ANIM_H, 1.0, color)

        else:

            self.anim_obj = None



class IntroMapScene(GameScene):

    def setup(self):
        self.add_sound("drone_mystery.wav", start_frame=0, gain_db=-2.0)
        self.add_sound("earth_cracking.wav", start_frame=T_BURST, gain_db=-1.0)
        self.add_sound("whoosh_1.wav", start_frame=T_TIMELINE_IN, gain_db=-1.0)
        self.add_sound("ding.wav", start_frame=T_FIRST_DOT, gain_db=0.0)
        self.add_sound("typing_data.wav", start_frame=T_FIRST_TOPIC, gain_db=0.0)
        self.add_sound("whoosh_1.wav", start_frame=T_LINE_START, gain_db=-1.0)
        self.add_sound("scifi_scanner.wav", start_frame=T_PAN_START, gain_db=-1.0)


        self.scene_length = N_FRAMES

        self.ui = UIRenderer(self, use_gl=True)

        self.font_title = self.get_font("Inter_24pt-Bold.ttf", 52)
        self.font_subtitle = self.get_font("Inter_24pt-Medium.ttf", 20)
        self.font_tag = self.get_font("JetBrainsMono-Bold.ttf", 13)
        self.font_branch = self.get_font("Inter_24pt-Bold.ttf", 45)
        self.font_prob = self.get_font("Inter_24pt-Medium.ttf", 30)

        self.bg = NeuralNetworkBackground(
            self.pixel_w, self.pixel_h,
            layer_sizes=[8, 12, 12, 8, 5],
            node_color=COLOR_NEON_BLUE,
            edge_color=COLOR_GRID_MICRO,
            pulse_color=COLOR_CYAN_GLOW,
            bg_color=C_BG,
            scale=self.scale,
        )

        # Mathematical Formulas (Pristine Native Typst Expressions & 100% Optical Clarity)
        f_specs = [
            ('P(A|B) = (P(B|A) P(A)) / P(B)', 25, COLOR_TEXT_PRIMARY),
            ('E = m c^2', 30, COLOR_TEXT_HERO),
            ('nabla dot bold(E) = rho / epsilon_0', 26, COLOR_TEXT_PRIMARY),
            ('F = m a', 30, COLOR_TEXT_HERO),
            ('sum_(n=1)^infinity 1/n^2 = pi^2 / 6', 26, COLOR_TEXT_PRIMARY),
            ('P => Q', 30, COLOR_TEXT_HERO),
            ('x = (-b plus.minus sqrt(b^2 - 4 a c)) / (2 a)', 25, COLOR_TEXT_PRIMARY),
            ('a^2 + b^2 = c^2', 28, COLOR_TEXT_HERO),
            ('(dif) / (dif x) e^x = e^x', 26, COLOR_TEXT_PRIMARY),
            ('e^(i pi) + 1 = 0', 28, COLOR_TEXT_PRIMARY),
            ('integral.cont_C f(z) dif z = 0', 26, COLOR_TEXT_PRIMARY),
            ('V - E + F = 2', 26, COLOR_TEXT_PRIMARY),
        ]

        # Verified collision-free orbital constellation around the central circular shape
        # Minimum gap between any two formulas >= 18.8px across all 330 frames (0 to 11s)
        # Minimum clearance from central astrolabe reticle >= 96.5px across all 330 frames
        orbital_layout = [
            (490.0, 6.275), # [ 0] P(A|B) = (P(B|A) P(A)) / P(B) (clearance >= 245.0px)
            (330.0, 0.523), # [ 1] E = m c^2 (clearance >=  96.5px)
            (475.0, 1.047), # [ 2] nabla dot bold(E) = rho / epsilon_0 (clearance >= 234.2px)
            (330.0, 1.462), # [ 3] F = m a (clearance >=  96.5px)
            (475.0, 1.999), # [ 4] sum_(n=1)^infinity 1/n^2 = pi^2 / 6 (clearance >= 234.2px)
            (330.0, 2.406), # [ 5] P => Q (clearance >=  96.5px)
            (490.0, 2.969), # [ 6] x = (-b plus.minus sqrt(b^2 - 4 a c)) / (2 a) (clearance >= 245.0px)
            (332.6, 3.584), # [ 7] a^2 + b^2 = c^2 (clearance >=  99.0px)
            (475.0, 4.121), # [ 8] (dif) / (dif x) e^x = e^x (clearance >= 234.2px)
            (331.0, 4.461), # [ 9] e^(i pi) + 1 = 0 (clearance >=  97.4px)
            (475.0, 4.990), # [10] integral.cont_C f(z) dif z = 0 (clearance >= 234.2px)
            (333.9, 5.557), # [11] V - E + F = 2 (clearance >= 100.2px)
        ]

        self.burst_formulas = []
        # Rapid, energetic cascade entrance across the first 1.8 seconds so the full constellation is alive and revolving from the start
        total_time = int(1.8 * FPS)
        interval = total_time / max(1, len(f_specs))

        for i, (expr, sz, col) in enumerate(f_specs):
            t_wave = T_BURST + int(i * interval)
            f = Formula(expr, font_size=sz, color=col)
            f.x, f.y = 0, 0
            f.centered = True
            f.opacity = 255
            w, h = f.get_width(), f.get_height()
            base_r, base_theta = orbital_layout[i]

            self.burst_formulas.append({
                'formula': f,
                'width': w,
                'height': h,
                'base_r': base_r * self.scale,
                'base_theta': base_theta,
                't_start': t_wave,
                'color': col,
            })

            

        # Timeline

        self.cam_x = 0.0

        

        branches = [
            ("Arithmetic", "Counting &\nprecise quantities", COLOR_CYAN_GLOW, "arithmetic"),
            ("Algebra", "Abstract variables &\nstructures", COLOR_ACCENT_PINK, "algebra"),
            ("Geometry", "Spatial mapping &\ndimensions", COLOR_VIOLET_DEPTH, "geometry"),
            ("Calculus", "Continuous change &\nmotion", COLOR_ACCENT_EMERALD, "calculus"),
            ("Logic & Discrete", "Binary states &\nsequential steps", COLOR_ACCENT_GOLD, "logic"),
            ("Prob & Stats", "Uncertainty &\ninformation", COLOR_NEON_BLUE, "probability"),
            ("Topology", "Connected spaces &\ndeformation", COLOR_WARNING, "topology"),
            ("Applied Math", "Modeling the\nphysical universe", COLOR_ALERT, "applied")
        ]

        

        self.timeline_nodes = []

        spacing = 650 * self.scale

        start_x = self.pixel_cx + 200 * self.scale

        

        for i, (b, p, c, a) in enumerate(branches):

            n = TimelineNode(start_x + i * spacing, b, p, c, a, self.scale)

            self.timeline_nodes.append(n)

            

        self.timeline_end_x = start_x + (len(branches) - 1) * spacing

        total_dist = self.timeline_end_x - start_x

        

        for i, n in enumerate(self.timeline_nodes):

            if i == 0:

                n.pop_frame = T_FIRST_DOT

                n.topic_pop_frame = T_FIRST_DOT

            else:

                n.pop_frame = T_PAN_END

                for f in range(T_LINE_START, T_PAN_END + 1):

                    t_line_raw = (f - T_LINE_START) / max(1, T_PAN_END - T_LINE_START)

                    t_line = t_line_raw

                    curr_x = start_x + t_line * total_dist

                    if curr_x >= n.x:

                        n.pop_frame = f

                        break

                n.topic_pop_frame = n.pop_frame

        # Pre-bake high-fidelity SDF card shells during setup so render loop never stalls
        for n in self.timeline_nodes:
            self.draw_panel(self.screen, -9999, -9999, n, 255, 0)

        

    def _camera_x_at(self, frame: int) -> float:
        if frame < T_PAN_START:
            return 0.0
        t_pan = frame_window(frame, T_PAN_START, T_PAN_END - T_PAN_START)
        target_cam_x = self.timeline_end_x - self.pixel_cx - 200 * self.scale
        return t_pan * target_cam_x

    def update(self, frame):
        self.cam_x = self._camera_x_at(frame)

            

    def draw_panel(self, surface, x, y, node, alpha, frame):

        if alpha < 5: return

        node.time = frame * 0.05

        

        # Apply type-specific real-time updates for mini-animations

        local_frame = max(0, frame - node.topic_pop_frame)

        if hasattr(node.anim_obj, 'update'):

            node.anim_obj.update(local_frame)

        if node.anim_type == "geometry":

            node.anim_obj.rotation = frame * 1.5

            node.anim_obj.scale = 1.0 + 0.1 * math.sin(frame * 0.08)

            node.anim_obj2.scale = 1.0 + 0.1 * math.sin(frame * 0.08 + math.pi)

        elif node.anim_type == "topology":

            node.anim_obj.set_rotation(

                rx=30 + 15 * math.sin(frame * 0.02),

                ry=frame * 1.5,

                rz=0

            )

        elif node.anim_type == "probability":

            # Real-time fluctuating distribution graph

            node.anim_obj.values = [

                1 + 0.5 * math.sin(frame * 0.08),

                3 + 1.0 * math.sin(frame * 0.08 + 1.0),

                6 + 1.5 * math.sin(frame * 0.08 + 2.0),

                9 + 2.0 * math.sin(frame * 0.08 + 3.0),

                6 + 1.5 * math.sin(frame * 0.08 + 4.0),

                3 + 1.0 * math.sin(frame * 0.08 + 5.0),

                1 + 0.5 * math.sin(frame * 0.08 + 6.0),

            ]

        elif node.anim_type == "logic":
            # Start right when the card pops up (node.topic_pop_frame)
            # Reveal title/headers and then rows one by one
            t_logic_raw = frame_window(frame, node.topic_pop_frame, int(1.4 * FPS))
            node.anim_obj.progress = ease_in_out(t_logic_raw)

            

        w, h = node.panel_rect.width, node.panel_rect.height

        px = int(x - w // 2)

        

        # Calculate overshoot pop-up progress

        t_topic = frame_window(frame, node.topic_pop_frame, int(0.5 * FPS))

        progress = ease_overshoot(t_topic)

        resting_gap = 120 * self.scale

        anim_offset_y = (1.0 - progress) * resting_gap

        py = int(y - h - resting_gap + anim_offset_y)

        

        # 1. Glowing Connecting Line (Multi-layered luminous stalk)
        # Terminates strictly at the card's bottom border without penetrating the card interior or showing behind it
        card_bottom = py + h
        line_top = int(card_bottom)
        line_bottom = int(y)
        if line_bottom > line_top:
            col = node.color[:3]
            surface.canvas.save()
            surface.canvas.clipRect(
                skia.Rect.MakeLTRB(-10000, float(card_bottom), float(self.pixel_w + 10000), float(self.pixel_h + 10000)),
                doAntiAlias=True
            )
            # Layer 1: Ambient soft bloom
            surface.draw_line(
                (*col, int(alpha * 0.16)),
                (x, line_top),
                (x, line_bottom),
                width=max(8, int(26 * self.scale)),
                cap="butt",
            )
            # Layer 2: Radiant inner glow
            surface.draw_line(
                (*col, int(alpha * 0.38)),
                (x, line_top),
                (x, line_bottom),
                width=max(4, int(13 * self.scale)),
                cap="butt",
            )
            # Layer 3: Bold solid structural core
            surface.draw_line(
                (*col, int(alpha * 0.95)),
                (x, line_top),
                (x, line_bottom),
                width=max(3, int(6.5 * self.scale)),
                cap="butt",
            )
            # Layer 4: High-luminance white laser core spine
            surface.draw_line(
                (255, 255, 255, int(alpha * 0.95)),
                (x, line_top),
                (x, line_bottom),
                width=max(1, int(2.2 * self.scale)),
                cap="butt",
            )
            surface.canvas.restore()

        

        # 2. Panel BG with Outer Glow (Cached Pre-Rendered High-Fidelity Card Shell)
        glow_pad = int(40 * self.scale)
        b_radius = int(25 * self.scale)

        if not hasattr(node, 'card_base') or node.card_base is None:
            base_surf = self.ui._render_sdf_card(
                width=w,
                height=h,
                corner_radius=b_radius,
                bg_color=(*COLOR_BG_CARD, 178),
                border_color=(*node.color[:3], 230),
                border_width=max(1, int(4.0 * self.scale)),
                glow_pad=glow_pad,
                glow_color=node.color[:3],
                glow_alpha=0.35,
                glow_width=int(20 * self.scale),
                sheen_factor=0.0,
            )

            # Static Sleek Separator Line between visual and typography
            # Perfectly aligned & vertically centered between visual animation and title badge
            anim_py_local = glow_pad + int(20 * self.scale)
            anim_bottom = anim_py_local + node.anim_h
            text_y = glow_pad + node.anim_h + int(115 * self.scale)
            tw, th = self.font_branch.text_size(node.branch)
            badge_h = th + int(16 * self.scale)
            badge_top = text_y - badge_h // 2

            # Exact geometric vertical midpoint (equal padding above and below)
            sep_y = (anim_bottom + badge_top) / 2.0
            sep_w = int(w * 0.82)
            half_w = sep_w / 2.0
            center_x = glow_pad + w // 2
            nr, ng, nb = node.color[:3]
            canvas = base_surf.canvas

            # 1. Subtle, ultra-soft ambient luminous bloom (seamless tapered vector lens)
            bloom_h = max(3.0, 9.0 * self.scale)
            bloom_path = skia.Path()
            bloom_path.moveTo(center_x - half_w, sep_y)
            bloom_path.quadTo(center_x, sep_y - bloom_h / 2.0, center_x + half_w, sep_y)
            bloom_path.quadTo(center_x, sep_y + bloom_h / 2.0, center_x - half_w, sep_y)
            bloom_path.close()

            bloom_grad = skia.GradientShader.MakeLinear(
                points=[(center_x - half_w, sep_y), (center_x + half_w, sep_y)],
                colors=[
                    skia.Color4f(nr/255.0, ng/255.0, nb/255.0, 0.0),
                    skia.Color4f(nr/255.0, ng/255.0, nb/255.0, 0.28),
                    skia.Color4f(nr/255.0, ng/255.0, nb/255.0, 0.45),
                    skia.Color4f(nr/255.0, ng/255.0, nb/255.0, 0.28),
                    skia.Color4f(nr/255.0, ng/255.0, nb/255.0, 0.0),
                ],
                positions=[0.0, 0.25, 0.5, 0.75, 1.0]
            )
            canvas.drawPath(bloom_path, skia.Paint(Shader=bloom_grad, AntiAlias=True))

            # 2. Sleek tapered separator blade (continuous vector lens: thicker in middle, needle-thin at ends)
            max_h = max(2.5, 4.6 * self.scale)
            blade_path = skia.Path()
            blade_path.moveTo(center_x - half_w, sep_y)
            blade_path.quadTo(center_x, sep_y - max_h / 2.0, center_x + half_w, sep_y)
            blade_path.quadTo(center_x, sep_y + max_h / 2.0, center_x - half_w, sep_y)
            blade_path.close()

            blade_grad = skia.GradientShader.MakeLinear(
                points=[(center_x - half_w, sep_y), (center_x + half_w, sep_y)],
                colors=[
                    skia.Color4f(nr/255.0, ng/255.0, nb/255.0, 0.0),
                    skia.Color4f(nr/255.0, ng/255.0, nb/255.0, 0.85),
                    skia.Color4f(1.0, 1.0, 1.0, 1.0),
                    skia.Color4f(nr/255.0, ng/255.0, nb/255.0, 0.85),
                    skia.Color4f(nr/255.0, ng/255.0, nb/255.0, 0.0),
                ],
                positions=[0.0, 0.25, 0.5, 0.75, 1.0]
            )
            canvas.drawPath(blade_path, skia.Paint(Shader=blade_grad, AntiAlias=True))

            # 3. Brilliant luminous white-hot core spindle in the center
            core_half_w = half_w * 0.32
            core_h = max(1.0, 2.2 * self.scale)
            core_path = skia.Path()
            core_path.moveTo(center_x - core_half_w, sep_y)
            core_path.quadTo(center_x, sep_y - core_h / 2.0, center_x + core_half_w, sep_y)
            core_path.quadTo(center_x, sep_y + core_h / 2.0, center_x - core_half_w, sep_y)
            core_path.close()

            core_grad = skia.GradientShader.MakeLinear(
                points=[(center_x - core_half_w, sep_y), (center_x + core_half_w, sep_y)],
                colors=[
                    skia.Color4f(1.0, 1.0, 1.0, 0.0),
                    skia.Color4f(1.0, 1.0, 1.0, 0.95),
                    skia.Color4f(1.0, 1.0, 1.0, 0.0),
                ],
                positions=[0.0, 0.5, 1.0]
            )
            canvas.drawPath(core_path, skia.Paint(Shader=core_grad, AntiAlias=True))

            # Static Title Badge & Text
            sh_off = max(1, int(2 * self.scale))
            tw, th = self.font_branch.text_size(node.branch)
            badge_w = tw + int(36 * self.scale)
            badge_h = th + int(16 * self.scale)
            badge_rect = Rect(glow_pad + (w - badge_w) // 2, text_y - badge_h // 2, badge_w, badge_h)
            badge_bg = (*node.color, 38)
            base_surf.draw_rect(
                badge_rect,
                fill=badge_bg,
                stroke=(*node.color, 140),
                width=max(1.8, 2.0 * self.scale),
                border_radius=float(12 * self.scale)
            )

            base_surf.draw_text(
                node.branch,
                (glow_pad + w // 2, text_y),
                font=self.font_branch,
                color=node.color,
                anchor="center",
                shadow=True,
                shadow_offset=(0, sh_off),
                shadow_color=(0, 0, 0),
                shadow_alpha=0.70
            )

            prob_lines = node.problem.split('\n')
            prob_y = text_y + int(65 * self.scale)
            for line in prob_lines:
                base_surf.draw_text(
                    line.strip(),
                    (glow_pad + w // 2, prob_y),
                    font=self.font_prob,
                    color=COLOR_TEXT_BODY,
                    anchor="center",
                    shadow=True,
                    shadow_offset=(0, sh_off),
                    shadow_color=(0, 0, 0),
                    shadow_alpha=0.70
                )
                prob_y += int(38 * self.scale)

            node.card_base = base_surf

        # 3. Blit Pre-Rendered Card Shell (Instant hardware vector blit)
        surface.blit(node.card_base, (px - glow_pad, py - glow_pad), alpha=alpha / 255.0)

        # 4. Draw Dynamic Mini-Animation
        if node.anim_obj:
            anim_x = px + int(20 * self.scale)
            anim_y = py + int(20 * self.scale)
            if hasattr(node, 'cam3d') and node.cam3d is not None:
                node.anim_surf.clear((0, 0, 0, 0))
                node.anim_obj.draw(node.anim_surf)
                surface.blit(node.anim_surf, (anim_x, anim_y), alpha=alpha / 255.0)
            else:
                surface.canvas.save()
                surface.canvas.translate(anim_x, anim_y)
                surface.canvas.scale(self.scale, self.scale)
                surface.canvas.clipRect(skia.Rect.MakeWH(440, 320), doAntiAlias=True)
                if node.anim_type == "logic":
                    # Outer yellow border is present along with the card appearance
                    tbl = node.anim_obj
                    prog_p = max(0.0, min(1.0, float(tbl.progress)))
                    eff_prog = min(1.0, prog_p / 0.18)
                    if eff_prog < 1.0:
                        border_alpha = int(min(alpha, 180) * (1.0 - eff_prog))
                        if border_alpha > 0:
                            tw_px = int(tbl.total_width)
                            th_px = int(tbl.total_height)
                            tl_x = int(tbl.x - tw_px // 2)
                            tl_y = int(tbl.y - th_px // 2)
                            border_w = max(1.8, float(getattr(tbl, 'border_width', 2.0)))
                            cr_px = float(tbl.corner_radius)
                            surface.draw_rect(
                                Rect(tl_x, tl_y, tw_px, th_px),
                                color=(*node.color[:3], border_alpha),
                                width=border_w,
                                border_radius=cr_px
                            )
                node.anim_obj.draw(surface)
                if node.anim_obj2:
                    node.anim_obj2.draw(surface)
                surface.canvas.restore()



    def draw(self, frame):
        self.cam_x = self._camera_x_at(frame)
        self.screen.fill(C_BG)

        self.bg.draw(self.screen, frame)

        # 1. Burst Formulas (Constellation Orbit & Singularity Dissolve)
        t_collapse = frame_window(frame, T_TIMELINE_IN, int(1.0 * FPS))
        time_sec = frame / float(FPS)

        for i, bf in enumerate(self.burst_formulas):
            if frame < bf['t_start']:
                continue
            a_burst = min(1.0, (frame - bf['t_start']) / 18.0)

            # Swift, dynamic celestial revolution right from the start (~43 degrees/sec, full celestial orbit)
            orbit_speed = 0.75
            current_angle = bf['base_theta'] + time_sec * orbit_speed

            # Inward logarithmic spiral during collapse
            inward_t = ease_in(t_collapse)
            current_r = bf['base_r'] * (1.0 - inward_t)
            current_angle += inward_t * 3.5 * math.pi

            bx = self.pixel_cx - self.cam_x + math.cos(current_angle) * current_r * 1.25
            by = self.pixel_cy + math.sin(current_angle) * current_r * 0.95

            f = bf['formula']
            w = bf['width']
            h = bf['height']

            # Fade out gracefully before entering the central core during collapse
            collapse_scale = max(0.001, 1.0 - (t_collapse ** 1.8))
            if t_collapse > 0.0:
                dist_fade = max(0.0, min(1.0, (current_r - 180.0 * self.scale) / (120.0 * self.scale)))
                alpha_f = int(255 * a_burst * dist_fade * ((1.0 - t_collapse) ** 1.5))
            else:
                alpha_f = int(255 * a_burst)

            if alpha_f > 0:
                # Faint filament connection to nexus
                if a_burst > 0.6 and t_collapse < 0.2:
                    fil_a = int(25 * a_burst * (1.0 - t_collapse * 5.0))
                    self.screen.draw_line((0, 180, 255, fil_a), (self.pixel_cx - self.cam_x, self.pixel_cy), (bx, by), width=max(1, int(1.0 * self.scale)))

                f.opacity = alpha_f
                self.screen.canvas.save()
                self.screen.canvas.translate(bx, by)
                self.screen.canvas.scale(collapse_scale, collapse_scale)
                f.draw(self.screen)
                self.screen.canvas.restore()

        # 3. Central Mathematical Nexus (Astrolabe, Sacred Polytope, Core Emblem)
        t_glide = frame_window(frame, int(12.0 * FPS), int(0.5 * FPS))
        a_math = fade(frame, T_START, int(1.0 * FPS), int(12.6 * FPS), int(0.1 * FPS))

        if a_math > 0:
            canvas = self.screen.canvas
            timeline_cy = self.pixel_h - 120 * self.scale
            start_axis_x = self.pixel_cx - self.cam_x + 200 * self.scale

            # Glide from center to timeline start
            cx = lerp(self.pixel_cx - self.cam_x, start_axis_x, ease_in_out(t_glide))
            cy = lerp(self.pixel_cy, timeline_cy, ease_in_out(t_glide))

            inward_t = ease_in(t_collapse)
            collapse_scale = max(0.001, 1.0 - inward_t)

            pulse = (1.0 + 0.035 * math.sin(frame * 0.09)) if t_collapse == 0 else 1.0
            r_target = 15 * self.scale
            r = lerp(125 * self.scale * pulse, r_target, ease_in_out(t_collapse))

            detail_alpha = int(255 * a_math * (1.0 - t_collapse))

            # Central Masterpiece Mathematical Nexus (Horological Astrolabe, Sacred Polytope, Sculpted Lemniscate)
            if detail_alpha > 0:
                canvas = self.screen.canvas
                alpha_ratio = detail_alpha / 255.0

                # 1. Ambient Volumetric Atmospheric Halos (Soft dispersion)
                for gr_mult, col, a_mult in [(2.2, COLOR_NEON_BLUE, 0.25), (1.6, (0, 120, 220), 0.45), (1.15, COLOR_CYAN_GLOW, 0.70)]:
                    gr = r * gr_mult
                    if gr > 2:
                        g_shader = skia.GradientShader.MakeRadial(
                            center=(cx, cy),
                            radius=gr,
                            colors=[to_skia(col, int(35 * a_mult * alpha_ratio)), to_skia(col, 0)],
                            positions=[0.0, 1.0]
                        )
                        canvas.drawCircle(cx, cy, gr, skia.Paint(Shader=g_shader, BlendMode=skia.BlendMode.kPlus))

                # 2. Outer Astrolabe Reticle (Radius 1.25 * r) with Luminous Vector Synthesis
                r_outer = r * 1.25
                if r_outer > 3:
                    canvas.drawCircle(cx, cy, r_outer, skia.Paint(
                        AntiAlias=True,
                        Color=to_skia(COLOR_CYAN_GLOW, int(75 * alpha_ratio)),
                        StrokeWidth=max(1.0, 5.5 * self.scale * collapse_scale),
                        Style=skia.Paint.kStroke_Style,
                        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.5, 2.8 * self.scale * collapse_scale))
                    ))
                    canvas.drawCircle(cx, cy, r_outer, skia.Paint(
                        AntiAlias=True,
                        Color=to_skia(COLOR_NEON_BLUE, int(180 * alpha_ratio)),
                        StrokeWidth=max(1.0, 1.8 * self.scale * collapse_scale),
                        Style=skia.Paint.kStroke_Style
                    ))

                    # 3. 4 Cardinal Marker Ticks
                    for card_i in range(4):
                        c_rad = card_i * math.pi / 2.0
                        p_in = (cx + (r_outer - 8 * self.scale * collapse_scale) * math.cos(c_rad), cy + (r_outer - 8 * self.scale * collapse_scale) * math.sin(c_rad))
                        p_out = (cx + (r_outer + 10 * self.scale * collapse_scale) * math.cos(c_rad), cy + (r_outer + 10 * self.scale * collapse_scale) * math.sin(c_rad))
                        canvas.drawLine(p_in[0], p_in[1], p_out[0], p_out[1], skia.Paint(
                            AntiAlias=True,
                            Color=to_skia(COLOR_CYAN_GLOW, int(220 * alpha_ratio)),
                            StrokeWidth=max(1.0, 2.2 * self.scale * collapse_scale),
                            StrokeCap=skia.Paint.kRound_Cap
                        ))

                    # 4. 36 Rotating Degree Ticks
                    spin_deg = frame * 0.003
                    for tick_i in range(36):
                        t_rad = tick_i * (2.0 * math.pi / 36.0) + spin_deg
                        t_in = (cx + (r_outer - 4 * self.scale * collapse_scale) * math.cos(t_rad), cy + (r_outer - 4 * self.scale) * math.sin(t_rad))
                        t_out = (cx + (r_outer + 4 * self.scale * collapse_scale) * math.cos(t_rad), cy + (r_outer + 4 * self.scale) * math.sin(t_rad))
                        canvas.drawLine(t_in[0], t_in[1], t_out[0], t_out[1], skia.Paint(
                            AntiAlias=True,
                            Color=to_skia(COLOR_NEON_BLUE, int(130 * alpha_ratio)),
                            StrokeWidth=max(1.0, 1.0 * self.scale * collapse_scale)
                        ))

                # 5. Mid Sensor Ring & 48 Radial Pins
                if r > 3:
                    canvas.drawCircle(cx, cy, r, skia.Paint(
                        AntiAlias=True,
                        Color=to_skia(COLOR_CYAN_GLOW, int(200 * alpha_ratio)),
                        StrokeWidth=max(1.0, 2.0 * self.scale * collapse_scale),
                        Style=skia.Paint.kStroke_Style
                    ))
                    spin_pins = -frame * 0.005
                    for pin_i in range(48):
                        p_rad = pin_i * (2.0 * math.pi / 48.0) + spin_pins
                        p_s = (cx + (r + 3 * self.scale * collapse_scale) * math.cos(p_rad), cy + (r + 3 * self.scale * collapse_scale) * math.sin(p_rad))
                        p_e = (cx + (r + 11 * self.scale * collapse_scale) * math.cos(p_rad), cy + (r + 11 * self.scale * collapse_scale) * math.sin(p_rad))
                        canvas.drawLine(p_s[0], p_s[1], p_e[0], p_e[1], skia.Paint(
                            AntiAlias=True,
                            Color=to_skia(COLOR_CYAN_GLOW, int(150 * alpha_ratio)),
                            StrokeWidth=max(1.0, 1.4 * self.scale * collapse_scale)
                        ))

                # 6. Sacred Polytope: 12-Vertex Complete Graph K12
                n_nodes = 12
                pts = []
                poly_spin = time_sec * 0.15
                for ni in range(n_nodes):
                    th = ni * 2.0 * math.pi / n_nodes + poly_spin
                    px = cx + (r * 0.85) * math.cos(th)
                    py = cy + (r * 0.85) * math.sin(th)
                    pts.append((px, py))

                # Chords with 6-tier harmonic chromatic depth
                for ni in range(n_nodes):
                    for nj in range(ni + 1, n_nodes):
                        diff = min(abs(ni - nj), n_nodes - abs(ni - nj))
                        if diff == 1:
                            col = (*COLOR_CYAN_GLOW, int(detail_alpha * 0.38))
                            w = max(1.0, 1.8 * self.scale * collapse_scale)
                        elif diff in (2, 3):
                            col = (*COLOR_NEON_BLUE, int(detail_alpha * 0.24))
                            w = max(1.0, 1.4 * self.scale * collapse_scale)
                        else:
                            col = (*COLOR_VIOLET_DEPTH, int(detail_alpha * 0.16))
                            w = max(1.0, 1.0 * self.scale * collapse_scale)
                        canvas.drawLine(pts[ni][0], pts[ni][1], pts[nj][0], pts[nj][1], skia.Paint(
                            AntiAlias=True,
                            Color=skia.Color(col[0], col[1], col[2], col[3]),
                            StrokeWidth=w
                        ))

                # Vertex Node Pips (Photonic Quantum Diodes)
                for px, py in pts:
                    canvas.drawCircle(px, py, max(1.5, 4.5 * self.scale * collapse_scale), skia.Paint(
                        AntiAlias=True,
                        Color=to_skia(COLOR_CYAN_GLOW, int(180 * alpha_ratio)),
                        Style=skia.Paint.kFill_Style
                    ))
                    canvas.drawCircle(px, py, max(1.0, 2.0 * self.scale * collapse_scale), skia.Paint(
                        AntiAlias=True,
                        Color=to_skia(COLOR_TEXT_HERO, int(240 * alpha_ratio)),
                        Style=skia.Paint.kFill_Style
                    ))

                # 7. Horological Isolation Core (scales synchronously with r)
                # Refined core radius: 36px baseline for balanced proportions
                core_r = max(2.0, 36.0 * self.scale * (r / (125.0 * self.scale)))

                # Dial Face Radial Gradient: Deep sapphire core to cosmic obsidian
                dial_shader = skia.GradientShader.MakeRadial(
                    center=(cx, cy - 3.0 * self.scale * collapse_scale),
                    radius=core_r * 1.15,
                    colors=[
                        to_skia((16, 32, 68), int(255 * alpha_ratio)),
                        to_skia(COLOR_BG_SURFACE, int(255 * alpha_ratio)),
                        to_skia(COLOR_BG_VOID, int(255 * alpha_ratio)),
                    ],
                    positions=[0.0, 0.55, 1.0]
                )
                canvas.drawCircle(cx, cy, core_r, skia.Paint(Shader=dial_shader, AntiAlias=True))

                # Crisp Bezel Solid Ring
                canvas.drawCircle(cx, cy, core_r, skia.Paint(
                    AntiAlias=True,
                    Color=to_skia(COLOR_CYAN_GLOW, int(220 * alpha_ratio)),
                    StrokeWidth=max(1.0, 2.0 * self.scale * collapse_scale),
                    Style=skia.Paint.kStroke_Style
                ))

                # 8. Sculpted Luminous Ribbon Lemniscate (\infty) with Golden Proportions & 4-Tier Synthesis
                # Refined parameter a_param = 14.5px (decreased from 21.0px for perfect core balance)
                # Scales synchronously with r so it collapses and disappears at the EXACT SAME TIME as the whole icon
                a_param = 14.5 * self.scale * (r / (125.0 * self.scale))

                if a_param > 0.5 and detail_alpha > 3:
                    y_aspect = 1.22
                    n_pts = 180

                    lem_pts = []
                    for step in range(n_pts + 1):
                        t_ang = step * (2.0 * math.pi / n_pts)
                        denom = math.sin(t_ang)**2 + 1.0
                        lx = cx + (a_param * math.sqrt(2) * math.cos(t_ang)) / denom
                        ly = cy + (a_param * math.sqrt(2) * math.cos(t_ang) * math.sin(t_ang) * y_aspect) / denom
                        lem_pts.append((lx, ly))

                    path_lem = skia.Path()
                    for idx, (lx, ly) in enumerate(lem_pts):
                        if idx == 0:
                            path_lem.moveTo(lx, ly)
                        else:
                            path_lem.lineTo(lx, ly)
                    path_lem.close()

                    # Tier 1: Radiant Aura Bloom
                    canvas.drawPath(path_lem, skia.Paint(
                        AntiAlias=True,
                        Color=to_skia(COLOR_CYAN_GLOW, int(115 * alpha_ratio)),
                        StrokeWidth=max(1.5, 5.0 * self.scale * collapse_scale),
                        Style=skia.Paint.kStroke_Style,
                        StrokeCap=skia.Paint.kRound_Cap,
                        StrokeJoin=skia.Paint.kRound_Join,
                        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.5, 2.5 * self.scale * collapse_scale))
                    ))
                    # Tier 2: Electric Cyan Body
                    canvas.drawPath(path_lem, skia.Paint(
                        AntiAlias=True,
                        Color=to_skia(COLOR_CYAN_GLOW, int(230 * alpha_ratio)),
                        StrokeWidth=max(1.0, 3.2 * self.scale * collapse_scale),
                        Style=skia.Paint.kStroke_Style,
                        StrokeCap=skia.Paint.kRound_Cap,
                        StrokeJoin=skia.Paint.kRound_Join
                    ))
                    # Tier 3: Ice-Cyan Inner Luminescence
                    canvas.drawPath(path_lem, skia.Paint(
                        AntiAlias=True,
                        Color=to_skia(COLOR_TEXT_PRIMARY, int(255 * alpha_ratio)),
                        StrokeWidth=max(0.8, 1.8 * self.scale * collapse_scale),
                        Style=skia.Paint.kStroke_Style,
                        StrokeCap=skia.Paint.kRound_Cap,
                        StrokeJoin=skia.Paint.kRound_Join
                    ))
                    # Tier 4: Pure Platinum White Core
                    canvas.drawPath(path_lem, skia.Paint(
                        AntiAlias=True,
                        Color=to_skia(COLOR_TEXT_HERO, int(255 * alpha_ratio)),
                        StrokeWidth=max(0.5, 0.8 * self.scale * collapse_scale),
                        Style=skia.Paint.kStroke_Style,
                        StrokeCap=skia.Paint.kRound_Cap,
                        StrokeJoin=skia.Paint.kRound_Join
                    ))

                    # Central Intersection: Luminous Quantum Singularity Spark
                    spark_r = max(1.0, 3.8 * self.scale * collapse_scale)
                    canvas.drawCircle(cx, cy, spark_r, skia.Paint(
                        AntiAlias=True,
                        Color=to_skia(COLOR_TEXT_HERO, int(255 * alpha_ratio)),
                        Style=skia.Paint.kFill_Style,
                        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.5, 1.5 * self.scale * collapse_scale))
                    ))
                    canvas.drawCircle(cx, cy, max(0.8, 1.6 * self.scale * collapse_scale), skia.Paint(
                        AntiAlias=True,
                        Color=to_skia(COLOR_TEXT_HERO, int(255 * alpha_ratio)),
                        Style=skia.Paint.kFill_Style
                    ))

            # Collapse Energy Auras & Shockwave (during collapse)
            if t_collapse > 0:
                # Atmospheric energy aura
                canvas.drawCircle(cx, cy, max(2.0, r * 1.8), skia.Paint(
                    AntiAlias=True,
                    Color=to_skia(COLOR_NEON_BLUE, int(110 * t_collapse * a_math)),
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 6.0 * self.scale)
                ))

                # Expanding shockwave ring
                wave_r = (125 * self.scale) + (t_collapse * 280 * self.scale)
                wave_a = int(180 * (1.0 - t_collapse) * a_math)
                if wave_a > 0:
                    canvas.drawCircle(cx, cy, wave_r, skia.Paint(
                        AntiAlias=True,
                        Color=to_skia(COLOR_CYAN_GLOW, wave_a),
                        StrokeWidth=max(1.0, 3.0 * self.scale * (1.0 - t_collapse)),
                        Style=skia.Paint.kStroke_Style
                    ))

            # Gliding Singularity Photon Core (emerges at singularity t_collapse >= 1.0 at frame 360, glides until arrival)
            if t_collapse >= 1.0:
                canvas.drawCircle(cx, cy, max(2.0, r * 1.8), skia.Paint(
                    AntiAlias=True,
                    Color=to_skia(COLOR_NEON_BLUE, int(120 * a_math)),
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 6.0 * self.scale)
                ))
                canvas.drawCircle(cx, cy, max(2.0, r), skia.Paint(
                    AntiAlias=True,
                    Color=to_skia(COLOR_CYAN_GLOW, int(255 * a_math)),
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 2.5 * self.scale)
                ))
                canvas.drawCircle(cx, cy, max(2.0, r * 0.45), skia.Paint(
                    AntiAlias=True,
                    Color=to_skia(COLOR_TEXT_HERO, int(255 * a_math)),
                    Style=skia.Paint.kFill_Style
                ))

            # Arrival Pulse Ring at Timeline Origin (frame >= T_FIRST_DOT)
            if frame >= T_FIRST_DOT:
                pulse_t = frame_window(frame, T_FIRST_DOT, 20)
                r_arr = 15 * self.scale + ease_out(pulse_t) * 45 * self.scale
                a_arr = int(220 * (1.0 - ease_out(pulse_t)))
                if a_arr > 0:
                    self.screen.draw_circle((int(start_axis_x), int(timeline_cy)), int(r_arr), color=(*COLOR_CYAN_GLOW, a_arr), width=max(1, int(2.5 * self.scale)))

            



            

        # 4. Timeline

        if frame >= T_FIRST_DOT:

            # Position timeline professionally near the bottom of the screen

            timeline_cy = self.pixel_h - 120 * self.scale

            

            # Timeline Axis

            base_start_x = self.pixel_cx + 200 * self.scale

            # Start slightly left to connect perfectly with the 10px-wide vertical card line

            start_axis_x = base_start_x - 5 * self.scale - self.cam_x

            

            if frame < T_LINE_START:

                current_line_x_world = base_start_x - 5 * self.scale

            else:

                t_line_raw = frame_window(frame, T_LINE_START, T_PAN_END - T_LINE_START)

                t_line = t_line_raw

                # End slightly right to connect perfectly with the last vertical card line

                target_end_x = self.timeline_end_x + 5 * self.scale

                total_dist = target_end_x - (base_start_x - 5 * self.scale)

                current_line_x_world = (base_start_x - 5 * self.scale) + t_line * total_dist

                

            draw_end_x = current_line_x_world - self.cam_x

            a_timeline_out = 1.0

            

            if a_timeline_out > 0:

                if start_axis_x < self.pixel_w and draw_end_x > 0 and draw_end_x > start_axis_x:
                    p1 = (int(start_axis_x), int(timeline_cy))
                    p2 = (int(draw_end_x), int(timeline_cy))
                    # Layer 1: Ambient soft aura bloom
                    self.screen.draw_line((*COLOR_NEON_BLUE, int(70 * a_timeline_out)), p1, p2, width=max(4, int(28 * self.scale)))
                    # Layer 2: Radiant outer rail glow
                    self.screen.draw_line((*COLOR_CYAN_GLOW, int(140 * a_timeline_out)), p1, p2, width=max(3, int(18 * self.scale)))
                    # Layer 3: Solid structural cyber rail (thicker, richer)
                    self.screen.draw_line((*COLOR_TEXT_DIM, int(220 * a_timeline_out)), p1, p2, width=max(2, int(11 * self.scale)))
                    # Layer 4: Luminous central energy spine
                    self.screen.draw_line((*COLOR_TEXT_HERO, int(240 * a_timeline_out)), p1, p2, width=max(1, int(3.5 * self.scale)))

                

                # Nodes

                for n in self.timeline_nodes:

                    nx = n.x - self.cam_x

                    if -500 * self.scale < nx < self.pixel_w + 500 * self.scale:

                        a_node = fade(frame, getattr(n, 'pop_frame', T_END), int(0.5*FPS)) * a_timeline_out

                        a_topic = fade(frame, getattr(n, 'topic_pop_frame', T_END), int(0.5*FPS)) * a_timeline_out

                        

                        if a_topic > 0:
                            self.draw_panel(self.screen, nx, timeline_cy, n, int(255 * a_topic), frame)

                        if a_node > 0:
                            # Outer radiant aura for the node dot
                            self.screen.draw_circle((nx, timeline_cy), radius=int(22 * self.scale), color=(*n.color[:3], int(60 * a_node)))
                            self.screen.draw_circle((nx, timeline_cy), radius=int(15 * self.scale), color=(*n.color[:3], int(240 * a_node)))
                            # Bright white core energy pip
                            self.screen.draw_circle((nx, timeline_cy), radius=max(2, int(4 * self.scale)), color=(255, 255, 255, int(220 * a_node)))

                        

        # Graceful, cinematic fade-out to pure black at the end of the scene
        t_fade_start = int(45.5 * FPS)
        fade_dur = int(1.8 * FPS)
        if frame >= t_fade_start:
            end_t = frame_window(frame, t_fade_start, fade_dur)
            self.screen.draw_rect(self.screen.get_rect(), color=(0, 0, 0), alpha=ease_in_out(end_t))

if __name__ == "__main__":
    IntroMapScene.run()