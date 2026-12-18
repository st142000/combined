"""Gridnum All of Maths — Scene 5: Calculus, Tangents, Speed & Integration."""

import math
import os
import sys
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
    COLOR_CYAN_GLOW,
    COLOR_NEON_BLUE,
    COLOR_TEXT_DIM,
    COLOR_TEXT_HERO,
    COLOR_TEXT_MUTED,
    COLOR_WARNING,
)
from clients.gridnum.videos.all_of_maths._common import (
    clamp01,
    ease_in,
    ease_io,
    ease_out,
    fade,
    frame_window,
    lerp,
)
from engine import GameScene
from engine.assets import AssetRenderer
from engine.environment import MathGridBackground
from engine.geometry.two_d import Circle2D, Rect2D, RightTriangle2D
from engine.graphs import LineGraph, RiemannArea
from engine.typesetting import Formula
from engine.ui import UIRenderer

LOGICAL_W = 1920
LOGICAL_H = 1080
FPS = 30
DURATION = 160.0
N_FRAMES = int(DURATION * FPS)

# -- Timings --
T_FADE_IN = 0
T_A1_START = int(2.0 * FPS)
T_A1_5_START = int(35.0 * FPS)
T_A1_7_START = int(45.0 * FPS)
T_A2_START = int(55.0 * FPS)
T_A3_START = int(75.0 * FPS)
T_A3_5_START = int(90.0 * FPS)
T_A4_START = int(110.0 * FPS)
T_A5_START = int(140.0 * FPS)
T_END = int(160.0 * FPS)

BG = COLOR_BG_DARK
BG_GRID = COLOR_BORDER
C_CURVE = COLOR_CYAN_GLOW
C_TANGENT = COLOR_ACCENT_GOLD
C_POINT = COLOR_TEXT_HERO


def calc_func(x: float) -> float:
    """Evaluate position function for tangent/integral visualization."""
    return 0.15 * (x ** 2) + 0.5 * math.sin(x * 1.2) + 0.5


def speed_func(x: float) -> float:
    """Evaluate instantaneous rate of change for velocity visualization."""
    return 0.3 * x + 0.6 * math.cos(x * 1.2) + 1.5


class CalculusChangeScene(GameScene):

    def setup(self):
        self.add_sound("drone_mystery.wav", start_frame=0, gain_db=-2.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A1_START, gain_db=-1.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A1_5_START, gain_db=-1.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A1_7_START, gain_db=-1.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A2_START, gain_db=-1.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A3_START, gain_db=-1.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A3_5_START, gain_db=-1.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A4_START, gain_db=-1.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A5_START, gain_db=-1.0)


        self.scene_length = N_FRAMES

        self.ui = UIRenderer(self, use_gl=True)

        self.assets = AssetRenderer(self)

        

        # Grid
        self.grid = MathGridBackground(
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



        # Dialogues removed



        # Anim 1: Static Shapes
        self.geo_tri = RightTriangle2D(
            base=360,
            height=300,
            color=COLOR_ACCENT_EMERALD,
            show_right_angle=True,
            right_angle_size=45, # Keeping right_angle_size physical for now if it doesn't scale natively
            stroke_width=5
        )
        self.geo_circ = Circle2D(radius=180, color=COLOR_ALERT, stroke_width=5)
        self.geo_rect = Rect2D(width=300, height=300, color=COLOR_NEON_BLUE, stroke_width=5)
        setup = r"\usepackage{xcolor}"
        self.f_geo = Formula(r"\textbf{Trigonometry}", font_size=80, color=COLOR_TEXT_HERO, setup=setup)

        

        # Anim 1: Line Graph

        self.graph = LineGraph(

            x=0, y=20,

            width=800, height=600,

            series=[{

                "func": calc_func,

                "color": C_CURVE,

                "name": "Main Curve",

                "fill": False

            }],

            x_min=0, x_max=4, y_min=0, y_max=4,

            xticks=[0, 1, 2, 3, 4],

            yticks=[0, 1, 2, 3, 4],

            show_formula=False,

            x_label="Time", y_label="Distance", show_labels=True, exclude_negative=True,

            label_font_size=46,

            tick_font_size=34,

            label_offset=(40, 45),

            axis_extend_negative=16

        )



        self.graph_speed = LineGraph(

            x=0, y=20,

            width=800, height=600,

            series=[{

                "func": speed_func,

                "color": C_CURVE,

                "name": "Speed Curve",

                "fill": False

            }],

            x_min=0, x_max=4, y_min=0, y_max=4,

            xticks=[0, 1, 2, 3, 4],

            yticks=[0, 1, 2, 3, 4],

            show_formula=False,

            x_label="Time", y_label="Speed", show_labels=True, exclude_negative=True,

            label_font_size=46,

            tick_font_size=34,

            label_offset=(40, 45),

            axis_extend_negative=16

        )



        # Headings
        self.f_calc = Formula(r"\textbf{Calculus}", font_size=80, color=COLOR_TEXT_HERO, setup=setup)
        self.f_diff_title = Formula(r"\textbf{Differentiation}", font_size=80, color=COLOR_TEXT_HERO, setup=setup)
        self.f_int_title = Formula(r"\textbf{Integration}", font_size=80, color=COLOR_TEXT_HERO, setup=setup)

        # Anim 2: Points and Formula
        self.pt_base = Circle2D(radius=4.0, color=C_POINT, stroke_width=2.0)
        self.pt_sec = Circle2D(radius=4.0, color=COLOR_ACCENT_EMERALD, stroke_width=2.0)
        self.f_deriv = Formula(r"$\frac{dx}{dt}$", font_size=56, color=C_TANGENT)
        self.f_dt = Formula(r"$dt$", font_size=44, color=COLOR_ACCENT_GOLD)
        self.f_dx = Formula(r"$dx$", font_size=44, color=COLOR_ACCENT_EMERALD)

        # Anim 4: Integration Telemetry Card & Formulas




        # Anim 4: Riemann Sums
        self.riemann = RiemannArea(
            func=speed_func,
            a=0, b=4,
            n=4, evaluation='left',
            x=0, y=20,
            width=800, height=600,
            x_min=0, x_max=4, y_min=0, y_max=4,
            color=COLOR_CYAN_GLOW,
            fill_opacity=150,
            outline_color=COLOR_TEXT_HERO,
            outline_width=2,
            show_x_axis=False, show_y_axis=False, show_tick_labels=False
        )



    def update(self, frame):

        pass



    def draw(self, frame):

        self.screen.fill(BG)



        # ----------------------------------------------------

        # Camera Math (Anim 2 - Zoom into curve apex)

        # ----------------------------------------------------

        # The point we want to center on initially is x = -1.5

        # It moves to x = 3.5 during Anim 3

        t_move_cam = ease_io(frame_window(frame, T_A3_START, 150))
        base_x_cam = lerp(0.5, 3.5, t_move_cam)

        # In Anim 2, keep the camera centered on the differential demonstration area (x ~ 1.22, y ~ 1.11).
        # Once the limit finishes and dx/dt formula appears, gently settle onto the tangent point (0.50).
        if frame < T_A3_START:
            t_settle = ease_io(frame_window(frame, T_A2_START + 380, 70))
            target_x = lerp(1.22, 0.5, t_settle)
            target_y = lerp((calc_func(0.5) + calc_func(2.0)) / 2.0, calc_func(0.5), t_settle)
        else:
            target_x = base_x_cam
            target_y = calc_func(base_x_cam)

        gx, gy = self.graph.coords_to_world(target_x, target_y)

        # Zoom in for Anim 2, stay zoomed for Anim 3, zoom out for Anim 4
        t_zoom_in = ease_io(frame_window(frame, T_A2_START + 30, 90))
        t_zoom_out = ease_io(frame_window(frame, T_A4_START, 60))

        zoom_level = 1.0 + 0.85 * t_zoom_in - 0.85 * t_zoom_out
        self.camera.zoom_factor = zoom_level
        self.camera.x = lerp(0, gx, t_zoom_in) - lerp(0, gx, t_zoom_out)
        self.camera.y = lerp(0, gy, t_zoom_in) - lerp(0, gy, t_zoom_out)

        is_zoomed = (t_zoom_in > 0.05 and t_zoom_out < 0.95)
        self.graph.show_labels = not is_zoomed
        self.graph.yticks = [0, 1] if is_zoomed else [0, 1, 2, 3, 4]



        # ----------------------------------------------------

        # LAYER 1: Background and Grid

        # ----------------------------------------------------

        self.grid.draw(self.screen, frame)



        # ----------------------------------------------------

        # ANIM 1: Geometry to Calculus Transition

        # ----------------------------------------------------

        # Collapse starts at frame 270, ends at 360

        t_collapse = ease_in(frame_window(frame, T_A1_START + 270, 90))

        a_shapes = 1.0 - fade(frame, T_A1_START + 270, 90)

        

        if a_shapes > 0:

            # Staggered drawing

            t_draw_tri = ease_out(frame_window(frame, T_A1_START + 30, 60))

            t_draw_circ = ease_out(frame_window(frame, T_A1_START + 60, 60))

            t_draw_rect = ease_out(frame_window(frame, T_A1_START + 90, 60))

            t_draw_head = ease_out(frame_window(frame, 0, 30))

            

            t_motion = ease_io(frame_window(frame, T_A1_START + 150, 120))
            if a_shapes > 0.01:
                self.screen.save_layer_alpha(alpha=int(255 * a_shapes))
                if t_draw_tri > 0:
                    self.geo_tri.base = 360 * (1.0 - t_collapse)
                    self.geo_tri.height = 300 * (1.0 - t_collapse)
                    self.geo_tri.progress = t_draw_tri
                    t_jitter_x = math.sin(frame * 0.5) * 50 * t_motion
                    t_jitter_y = math.cos(frame * 0.4) * 50 * t_motion
                    self.geo_tri.x = -400 + 400 * t_collapse + t_jitter_x
                    self.geo_tri.y = 100 - 100 * t_collapse + t_jitter_y
                    self.geo_tri.draw(self.screen, camera=self.camera)

                if t_draw_circ > 0:
                    self.geo_circ.radius = 180 * (1.0 - t_collapse)
                    self.geo_circ.progress = t_draw_circ
                    c_jitter_x = math.cos(frame * 0.6) * 50 * t_motion
                    c_jitter_y = math.sin(frame * 0.3) * 50 * t_motion
                    self.geo_circ.x = 400 - 400 * t_collapse + c_jitter_x
                    self.geo_circ.y = 200 - 200 * t_collapse + c_jitter_y
                    self.geo_circ.draw(self.screen, camera=self.camera)
                
                if t_draw_rect > 0:
                    self.geo_rect.width = 300 * (1.0 - t_collapse)
                    self.geo_rect.height = 300 * (1.0 - t_collapse)
                    self.geo_rect.progress = t_draw_rect
                    r_jx = math.sin(frame * 0.7) * 50 * t_motion
                    r_jy = math.cos(frame * 0.8) * 50 * t_motion
                    self.geo_rect.x = r_jx
                    self.geo_rect.y = -200 + 200 * t_collapse + r_jy + self.geo_rect.height / 2.0
                    if self.geo_rect.width > 0:
                        self.geo_rect.draw(self.screen, camera=self.camera)
                
                if t_draw_head > 0:
                    self.f_geo.x = self.CX - self.f_geo.get_width() // 2
                    self.f_geo.y = 65
                    self.f_geo.opacity = int(255 * t_draw_head)
                    self.f_geo.draw(self.screen)
                self.screen.restore()



        # ----------------------------------------------------

        # ANIM 1: The Graph (Draws AFTER collapse)

        # ----------------------------------------------------

        T_GRAPH_START = T_A1_START + 360

        clip_top = 180
        fade_len = 50
        self.screen.canvas.save()
        if is_zoomed:
            clip_rect = skia.Rect.MakeLTRB(0, float(clip_top * self.scale), float(self.pixel_w), float(self.pixel_h))
            self.screen.canvas.clipRect(clip_rect)

        if frame >= T_GRAPH_START:

            if frame < T_A4_START:

                a_graph = fade(frame, T_GRAPH_START, 120, T_A4_START - 30, 30)

                if a_graph > 0:

                    self.graph.opacity = int(255 * a_graph)

                    self.graph.progress = ease_out(frame_window(frame, T_GRAPH_START, 120))

                    self.graph.draw(self.screen, camera=self.camera)

            else:
                # ----------------------------------------------------
                # ANIM 4 & 5: Riemann Area Integration (Rendered underneath axes and curve)
                # ----------------------------------------------------
                if frame >= T_A4_START + 60:
                    t_grow = ease_out(frame_window(frame, T_A4_START + 60, 30))
                    self.riemann.height_progress = t_grow
                    t_n8 = ease_io(frame_window(frame, T_A4_START + 150, 20))
                    t_n16 = ease_io(frame_window(frame, T_A4_START + 300, 20))
                    t_n32 = ease_io(frame_window(frame, T_A4_START + 450, 20))
                    t_n64 = ease_io(frame_window(frame, T_A4_START + 600, 20))
                    t_inf = ease_io(frame_window(frame, T_A5_START, 75))

                    n_val = 4.0
                    n_val += 4.0 * t_n8
                    n_val += 8.0 * t_n16
                    n_val += 16.0 * t_n32
                    n_val += 32.0 * t_n64

                    if t_inf > 0:
                        n_val += 64.0 * min(1.0, t_inf * 1.5)

                    self.riemann.n = n_val

                    # Smoothly dissolve pillar outlines and transition into exact continuous area
                    if t_inf > 0:
                        self.riemann.outline_opacity = int(255 * clamp01(1.0 - t_inf * 1.5))
                        self.riemann.continuous_progress = ease_io(clamp01(t_inf * 1.15))
                    else:
                        self.riemann.outline_opacity = 255
                        self.riemann.continuous_progress = 0.0

                    self.riemann.outline_color = COLOR_TEXT_HERO
                    self.riemann.fill_opacity = int(140 + 50 * t_inf)

                    if t_grow > 0:
                        self.riemann.opacity = int(255 * min(1.0, t_grow * 1.5))
                        self.riemann.draw(self.screen, camera=self.camera)

                a_speed = fade(frame, T_A4_START, 30)
                if a_speed > 0:
                    self.graph_speed.opacity = int(255 * a_speed)
                    self.graph_speed.progress = 1.0
                    self.graph_speed.draw(self.screen, camera=self.camera)


            if T_A2_START <= frame < T_A3_5_START + 30:

                a_deriv = fade(frame, T_A2_START + 120, 30, T_A3_5_START, 30)

                if a_deriv > 0:

                    # Point moves in Anim 3

                    t_move = ease_io(frame_window(frame, T_A3_START, 150))

                    

                    base_x = lerp(0.5, 3.5, t_move)

                    base_y = calc_func(base_x)

                    

                    # Secant distance h shrinks to 0

                    t_limit = ease_io(frame_window(frame, T_A2_START + 180, 240))

                    h = lerp(1.5, 0.001, t_limit)

                    

                    sec_x = base_x + h

                    sec_y = calc_func(sec_x)

                    

                    p1_x, p1_y = self.graph.coords_to_world(base_x, base_y)

                    p2_x, p2_y = self.graph.coords_to_world(sec_x, sec_y)

                    

                    # Draw Line

                    slope = (sec_y - base_y) / h

                    # calculate end points for the tangent line extending outwards

                    lx1, ly1 = self.graph.coords_to_world(base_x - 5, base_y - 5 * slope)

                    lx2, ly2 = self.graph.coords_to_world(base_x + 5, base_y + 5 * slope)

                    

                    c_lx1, c_ly1 = self.camera.transform(lx1, ly1)

                    c_lx2, c_ly2 = self.camera.transform(lx2, ly2)

                    c_p1_x, c_p1_y = self.camera.transform(p1_x, p1_y)

                    c_p2_x, c_p2_y = self.camera.transform(p2_x, p2_y)

                    

                    color = C_TANGENT if h <= 0.05 else COLOR_WARNING

                    t_draw_line = ease_out(frame_window(frame, T_A2_START + 120, 60))

                    c_lx1_draw = lerp(c_p1_x, c_lx1, t_draw_line)

                    c_ly1_draw = lerp(c_p1_y, c_ly1, t_draw_line)

                    c_lx2_draw = lerp(c_p1_x, c_lx2, t_draw_line)
                    c_ly2_draw = lerp(c_p1_y, c_ly2, t_draw_line)

                    self.screen.draw_line((*color, int(255 * a_deriv)), (c_lx1_draw, c_ly1_draw), (c_lx2_draw, c_ly2_draw), max(2, int(3 * self.camera.zoom)))

                    # Draw dx/dt triangle when secant is visible
                    if h > 0.05:
                        c_p3_x, c_p3_y = self.camera.transform(p2_x, p1_y)
                        t_dt = ease_out(frame_window(frame, T_A2_START + 120, 30))
                        t_dx = ease_out(frame_window(frame, T_A2_START + 150, 30))
                        text_alpha = clamp01(1.0 - ease_in(t_limit * 1.0))
                        line_alpha = int(255 * a_deriv * text_alpha)
                        
                        line_th = max(2, int(4 * self.camera.zoom))
                        dt_target_x = c_p3_x + line_th / 2.0
                        dt_ex = lerp(c_p1_x, dt_target_x, t_dt)
                        # dt line (horizontal): spans to the outer corner with flat butt cap
                        self.screen.draw_line((*COLOR_ACCENT_GOLD, line_alpha), (c_p1_x, c_p1_y), (dt_ex, c_p3_y), line_th, cap="butt")
                        
                        # dx line (vertical): sits directly on top of the horizontal line's upper edge
                        # and rises vertically with flat butt cap, flush on the right, zero protrusion below dt
                        dx_start_y = c_p3_y - line_th / 2.0
                        dx_ey = lerp(dx_start_y, c_p2_y, t_dx)
                        self.screen.draw_line((*COLOR_ACCENT_EMERALD, line_alpha), (c_p3_x, dx_start_y), (c_p3_x, dx_ey), line_th, cap="butt")

                        # dt text
                        self.f_dt.x = int((c_p1_x + dt_ex) / (2.0 * self.scale) - self.f_dt.get_width() / 2.0)
                        self.f_dt.y = int(c_p3_y / self.scale + 10 * self.camera.zoom_factor)
                        self.f_dt.opacity = int(255 * a_deriv * t_dt * text_alpha)
                        if t_dt > 0 and text_alpha > 0: self.f_dt.write(self.screen, frame, T_A2_START + 60, 45)
                        
                        # dx text
                        self.f_dx.x = int(c_p3_x / self.scale + 10 * self.camera.zoom_factor)
                        self.f_dx.y = int((c_p3_y + dx_ey) / (2.0 * self.scale) - self.f_dx.get_height() / 2.0)
                        self.f_dx.opacity = int(255 * a_deriv * t_dx * text_alpha)
                        if t_dx > 0 and text_alpha > 0: self.f_dx.write(self.screen, frame, T_A2_START + 90, 45)

                    # Draw points
                    self.pt_base.x, self.pt_base.y = p1_x, p1_y
                    self.pt_base.radius = 4.0
                    self.pt_base.stroke_width = 2.0
                    self.pt_base.opacity = int(255 * a_deriv)
                    self.pt_base.draw(self.screen, camera=self.camera)

                    if h > 0.05:
                        self.pt_sec.x, self.pt_sec.y = p2_x, p2_y
                        self.pt_sec.radius = 4.0
                        self.pt_sec.stroke_width = 2.0
                        self.pt_sec.opacity = int(255 * a_deriv)
                        self.pt_sec.draw(self.screen, camera=self.camera)

                        

                    # ----------------------------------------------------

                    # ANIM 3: Vector Arrow

                    # ----------------------------------------------------

                    if frame >= T_A3_START:

                        a_vec = fade(frame, T_A3_START, 10, T_A3_5_START, 30)

                        if a_vec > 0:

                            # True derivative

                            deriv = 0.3 * base_x + 0.6 * math.cos(base_x * 1.2)

                            

                            # Calculate the tangent vector in mathematical coordinates (1 unit in x)

                            arrow_len_math_x = 0.8

                            end_math_x = base_x + arrow_len_math_x

                            end_math_y = base_y + arrow_len_math_x * deriv

                            

                            # Map to graph pixel coordinates

                            end_x, end_y = self.graph.coords_to_world(end_math_x, end_math_y)

                            

                            # Normalize visual length

                            px_vx = end_x - p1_x

                            px_vy = end_y - p1_y

                            length = math.hypot(px_vx, px_vy)

                            target_length = 150

                            

                            if length != 0:

                                px_vx = (px_vx / length) * target_length

                                px_vy = (px_vy / length) * target_length

                                

                            end_x = p1_x + px_vx

                            end_y = p1_y + px_vy

                            c_end_x, c_end_y = self.camera.transform(end_x, end_y)

                            

                            self.draw_arrow(
                                c_p1_x, c_p1_y,
                                c_end_x, c_end_y,
                                color=COLOR_CYAN_GLOW,
                                alpha=int(255 * a_vec),
                                thickness=max(2, int(4 * self.camera.zoom)),
                                arrowhead_size=15 * self.camera.zoom,
                                logical=False,
                            )

        self.screen.canvas.restore()

        # Smooth gradient fade scrim for the top edge of the zoomed viewport
        if is_zoomed and fade_len > 0:
            fade_p = skia.Paint()
            c_bg = skia.Color4f(COLOR_BG_DARK[0] / 255.0, COLOR_BG_DARK[1] / 255.0, COLOR_BG_DARK[2] / 255.0, 1.0)
            c_trans = skia.Color4f(COLOR_BG_DARK[0] / 255.0, COLOR_BG_DARK[1] / 255.0, COLOR_BG_DARK[2] / 255.0, 0.0)
            p1 = skia.Point(0, float(clip_top * self.scale))
            p2 = skia.Point(0, float((clip_top + fade_len) * self.scale))
            fade_p.setShader(skia.GradientShader.MakeLinear([p1, p2], [c_bg, c_trans]))
            self.screen.canvas.drawRect(skia.Rect.MakeLTRB(0, 0, float(self.pixel_w), float((clip_top + fade_len) * self.scale)), fade_p)

        # Anim 2: dy/dx Formula

        if T_A2_START + 400 <= frame < T_A3_5_START + 30:

            a_dy = fade(frame, T_A2_START + 400, 30, T_A3_5_START, 30)

            if a_dy > 0:

                # Get the screen position of the apex since camera is active

                t_move = ease_io(frame_window(frame, T_A3_START, 150))

                base_x = lerp(0.5, 3.5, t_move)

                base_y = calc_func(base_x)

                p1_x, p1_y = self.graph.coords_to_world(base_x, base_y)

                sp_x, sp_y = self.camera.transform(p1_x, p1_y)

                

                # Interpolate from starting offset to end offset

                x_off = lerp(48, 48, t_move)

                y_off = lerp(207, 225, t_move)

                

                self.f_deriv.x = int(sp_x / self.scale - self.f_deriv.get_width() + x_off)

                self.f_deriv.y = int(sp_y / self.scale - self.f_deriv.get_height() + y_off)

                self.f_deriv.opacity = int(255 * a_dy)

                self.f_deriv.write(self.screen, frame, T_A2_START + 400, 30)



        # ----------------------------------------------------

        # OVERLAYS & FORMULAS (Un-zoomed)

        # ----------------------------------------------------



        

        # ----------------------------------------------------

        # ANIM 1.5: Core Questions Overlay

        # ----------------------------------------------------

        if T_A1_5_START <= frame < T_A2_START:

            a_overlay = fade(frame, T_A1_5_START, 30, T_A2_START - 30, 30)
            if a_overlay > 0:
                self.screen.draw_rect(self.screen.get_rect(), color=(0, 0, 0), alpha=210 * a_overlay / 255.0)

                box_w = 950
                box_x = (LOGICAL_W - box_w) // 2
                box_y1 = 310
                box_y2 = 590

                if frame < T_A1_7_START:

                    # First Question (Normal)

                    self.ui.draw_dynamic_box(

                        text="How fast is something changing\nat any given moment?",

                        frame=frame,

                        start_frame=T_A1_5_START + 30,

                        end_frame=T_A2_START - 30,

                        pos=(box_x, box_y1),

                        box_w=box_w, box_h=200,

                        pad_x=40, pad_y=30,
                        font_name="Inter_24pt-Bold.ttf",
                        font_size=46,
                        scale=self.scale,
                        color=COLOR_ACCENT_GOLD,     # Premium Gold
                        bg_color=COLOR_BG_CARD,
                        bg_alpha=238,
                        anim_sec=1.0,
                        slide_direction="up",
                        word_wrap=True
                    )

                    # Second Question (Normal)
                    self.ui.draw_dynamic_box(
                        text="How much total change has\naccumulated over a period of time?",
                        frame=frame,
                        start_frame=T_A1_5_START + 120,
                        end_frame=T_A2_START - 30,
                        pos=(box_x, box_y2),
                        box_w=box_w, box_h=200,
                        pad_x=40, pad_y=30,
                        font_name="Inter_24pt-Bold.ttf",
                        font_size=46,
                        scale=self.scale,
                        color=C_CURVE,
                        bg_color=COLOR_BG_CARD,
                        bg_alpha=238,
                        anim_sec=1.0,
                        slide_direction="up",
                        word_wrap=True
                    )
                else:
                    # First Question (Highlighted)
                    self.ui.draw_dynamic_box(
                        text="How fast is something changing\nat any given moment?",
                        frame=frame,
                        start_frame=0,
                        end_frame=T_A2_START - 30,
                        pos=(box_x, box_y1),
                        box_w=box_w, box_h=200,
                        pad_x=40, pad_y=30,
                        font_name="Inter_24pt-Bold.ttf",
                        font_size=46,
                        scale=self.scale,
                        color=COLOR_ACCENT_GOLD,     # Premium Gold
                        bg_color=COLOR_BG_CARD,
                        bg_alpha=238,
                        anim_sec=0.0,
                        slide_direction="up",
                        word_wrap=True,
                        glow_intensity=200
                    )

                    # Second Question (Dimmed)
                    self.ui.draw_dynamic_box(
                        text="How much total change has\naccumulated over a period of time?",
                        frame=frame,
                        start_frame=0,
                        end_frame=T_A2_START - 30,
                        pos=(box_x, box_y2),
                        box_w=box_w, box_h=200,
                        pad_x=40, pad_y=30,
                        font_name="Inter_24pt-Bold.ttf",
                        font_size=46,
                        scale=self.scale,
                        color=COLOR_TEXT_MUTED,
                        bg_color=COLOR_BG_SURFACE,
                        bg_alpha=238,
                        text_color=COLOR_TEXT_DIM,
                        anim_sec=0.0,
                        slide_direction="up",
                        word_wrap=True
                    )

        # ----------------------------------------------------
        # ANIM 3.5: Core Questions Overlay 2 (Highlight 2nd)
        # ----------------------------------------------------
        if T_A3_5_START <= frame < T_A4_START:
            a_overlay = fade(frame, T_A3_5_START, 30, T_A4_START - 30, 30)
            if a_overlay > 0:
                self.screen.draw_rect(self.screen.get_rect(), color=(0, 0, 0), alpha=210 * a_overlay / 255.0)

                box_w = 950
                box_x = (LOGICAL_W - box_w) // 2
                box_y1 = 310
                box_y2 = 590

                # First Question (Dimmed)
                self.ui.draw_dynamic_box(
                    text="How fast is something changing\nat any given moment?",
                    frame=frame,
                    start_frame=0, # Appears immediately with overlay
                    end_frame=T_A4_START - 30,
                    pos=(box_x, box_y1),
                    box_w=box_w, box_h=200,
                    pad_x=40, pad_y=30,
                    font_name="Inter_24pt-Bold.ttf",
                    font_size=46,
                    scale=self.scale,
                    color=COLOR_TEXT_MUTED,     # Dimmed Gold
                    bg_color=COLOR_BG_SURFACE,
                    bg_alpha=238,
                    text_color=COLOR_TEXT_DIM,
                    anim_sec=0.0,
                    slide_direction="up",
                    word_wrap=True
                )

                # Second Question (Highlighted)
                self.ui.draw_dynamic_box(
                    text="How much total change has\naccumulated over a period of time?",
                    frame=frame,
                    start_frame=T_A3_5_START + 30,
                    end_frame=T_A4_START - 30,
                    pos=(box_x, box_y2),
                    box_w=box_w, box_h=200,
                    pad_x=40, pad_y=30,
                    font_name="Inter_24pt-Bold.ttf",
                    font_size=46,
                    scale=self.scale,
                    color=C_CURVE,            # Bright highlight
                    bg_color=COLOR_BG_CARD,
                    bg_alpha=238,
                    anim_sec=1.0,
                    slide_direction="up",
                    word_wrap=True,
                    glow_intensity=150
                )


        

        # Headings for Calculus, Differentiation and Integration

        if T_GRAPH_START <= frame < T_A2_START:

            a_head_calc = fade(frame, T_GRAPH_START, 30, T_A2_START - 30, 30)

            if a_head_calc > 0:

                self.f_calc.x = self.CX - self.f_calc.get_width() // 2

                self.f_calc.y = 65

                self.f_calc.opacity = int(255 * a_head_calc)

                self.f_calc.write(self.screen, frame, T_GRAPH_START, 45)

                

        if T_A2_START - 30 <= frame < T_A4_START:

            a_head_diff = fade(frame, T_A2_START - 30, 30, T_A4_START - 30, 30)

            if a_head_diff > 0:

                self.f_diff_title.x = self.CX - self.f_diff_title.get_width() // 2

                self.f_diff_title.y = 65

                self.f_diff_title.opacity = int(255 * a_head_diff)

                self.f_diff_title.write(self.screen, frame, T_A2_START - 30, 45)

                

        if frame >= T_A4_START - 30:

            a_head_int = fade(frame, T_A4_START - 30, 30)

            if a_head_int > 0:

                self.f_int_title.x = self.CX - self.f_int_title.get_width() // 2

                self.f_int_title.y = 65

                self.f_int_title.opacity = int(255 * a_head_int)

                self.f_int_title.write(self.screen, frame, T_A4_START - 30, 45)






if __name__ == "__main__":
    CalculusChangeScene.run()

