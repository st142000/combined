"""Gridnum All of Maths — Scene 3: Algebra, Systems & Linear Transformations."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

from clients.gridnum._brand.palette import (
    COLOR_BG_CARD,
    COLOR_BG_DARK,
    COLOR_BG_SURFACE,
    COLOR_BORDER,
    COLOR_BORDER_HOT,
    COLOR_CYAN_GLOW,
    COLOR_NEON_BLUE,
    COLOR_TEXT_DIM,
    COLOR_TEXT_HERO,
    COLOR_TEXT_PRIMARY,
    COLOR_VIOLET_DEPTH,
)
from clients.gridnum.videos.all_of_maths._common import (
    draw_room_bg,
    ease_io,
    ease_out,
    fade,
    frame_window,
    lerp,
    typewriter,
)
from engine import GameScene, ORIGIN, Rect
from engine.assets import AssetRenderer
from engine.characters import CharacterPresets, Expression, PuppetCharacter
from engine.environment import MathGridBackground
from engine.geometry import VectorField
from engine.graphs import LineGraph
from engine.typesetting import Formula
from engine.ui import UIRenderer


class _GraphCam:
    def __init__(self, cx, cy, zoom):
        self.cx = cx
        self.cy = cy
        self.zoom = zoom
        self.base_zoom = zoom
        self.screen_w = int(round(cx * 2))
        self.screen_h = int(round(cy * 2))

    def transform(self, x, y):
        return self.cx + x * self.zoom, self.cy + y * self.zoom


class _FieldCam:
    def __init__(self, cx, cy, sx, zoom):
        self.zoom = zoom
        self.base_zoom = zoom
        self.cx = cx
        self.cy = cy
        self.sx = sx
        self.screen_w = int(round(cx * 2))
        self.screen_h = int(round(cy * 2))

    def transform(self, x, y):
        return self.cx + (x - self.sx) * self.zoom, self.cy + y * self.zoom


LOGICAL_W = 1920
LOGICAL_H = 1080
FPS = 30
DURATION = 90.0
N_FRAMES = int(DURATION * FPS)

# -- Timings --
T_FADE_IN = 0
T_A1_FORMULA_IN = int(2.0 * FPS)
T_A1_MORPH = int(14.0 * FPS)
T_THINKING_START = int(16.0 * FPS)
T_A2_BOX = int(19.0 * FPS)
T_A2_MORPH = int(26.0 * FPS)
T_THINKING_END = T_A2_MORPH
T_A3_START = int(38.0 * FPS)
T_A3_GRAPH_LINEAR = int(43.0 * FPS)
T_A3_GRAPH_QUAD = int(49.0 * FPS)
T_A4_START = int(55.0 * FPS)
T_A4_MATRIX_IN = int(58.0 * FPS)
T_A4_VECTOR_FIELD = int(63.0 * FPS)
T_A4_TRANSFORM = int(68.0 * FPS)
T_A4_TRANSFORM_END = int(78.0 * FPS)
T_END = N_FRAMES

BG = COLOR_BG_DARK
BG_GRID = COLOR_BORDER
C_BUBBLE_LIGHT = COLOR_TEXT_PRIMARY
C_BUBBLE_BORDER = COLOR_TEXT_DIM
C_BUBBLE_TEXT = COLOR_BG_DARK


class AlgebraSystemsScene(GameScene):

    def setup(self):
        self.add_sound("drone_mystery.wav", start_frame=0, gain_db=-2.0)
        self.add_sound("typing_data.wav", start_frame=T_A1_FORMULA_IN, gain_db=0.0)
        self.add_sound("scifi_scanner.wav", start_frame=T_A1_MORPH, gain_db=-1.0)
        self.add_sound("whoosh_1.wav", start_frame=T_THINKING_START, gain_db=-1.0)
        self.add_sound("scifi_scanner.wav", start_frame=T_A2_MORPH, gain_db=-1.0)
        self.add_sound("pop_multiple.wav", start_frame=T_A2_BOX, gain_db=0.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A3_START, gain_db=-1.0)
        self.add_sound("cluster_points.wav", start_frame=T_A3_GRAPH_LINEAR, gain_db=0.0)
        self.add_sound("cluster_points.wav", start_frame=T_A3_GRAPH_QUAD, gain_db=0.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A4_START, gain_db=-1.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A4_MATRIX_IN, gain_db=-1.0)
        self.add_sound("pop_multiple.wav", start_frame=T_A4_VECTOR_FIELD, gain_db=0.0)
        self.add_sound("pop_multiple.wav", start_frame=T_A4_TRANSFORM, gain_db=0.0)


        self.scene_length = N_FRAMES

        self.ui = UIRenderer(self)

        self.assets = AssetRenderer(self)

        

        self.dialogue_lines = {

            1: "Arithmetic and Number Theory rely on calculating known quantities.",

            2: "Algebra is arithmetic with unknowns, using symbols for missing information.",

            3: "Equations allow us to work backward from a known result to extract the exact missing value.",

            4: "When systems contain multiple overlapping variables, simple equations become insufficient.",

            5: "Expanding into higher dimensions, we enter Linear Algebra.",

            6: "Using matrices and vectors, we can solve massive systems and model transformations.",

        }

        

        # Backgrounds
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

        

        # Heading (Anim 3 & 4)
        setup = r"\usepackage{xcolor}"
        self.f_alg = Formula(r"\textbf{Algebra}", font_size=80, color=COLOR_TEXT_HERO, setup=setup)
        self.f_lin_alg = Formula(r"\textbf{Linear Algebra}", font_size=80, color=COLOR_TEXT_HERO, setup=setup)

        # Graphs (Anim 3)
        self.graph = LineGraph(
            x=0, y=55,
            width=800, height=660,
            series=[
                {"func": lambda x: 2*x, "color": COLOR_CYAN_GLOW, "name": "Linear", "fill": False, "fill_alpha": 40, "formula": r"y = 2x", "formula_size": 38},
                {"func": lambda x: x**2, "color": COLOR_VIOLET_DEPTH, "name": "Quadratic", "fill": False, "fill_colors": [COLOR_VIOLET_DEPTH, COLOR_NEON_BLUE], "fill_alpha": 80, "formula": r"y = x^2", "formula_size": 38}
            ],
            x_min=-5, x_max=5, y_min=-15, y_max=30,
            xticks=[-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5], yticks=[ -15, -10, -5, 0, 5, 10, 15, 20, 25, 30],
            show_formula=True,
            formula_size=38
        )



        # Classroom setup

        char_scale = 500

        floor_y = ORIGIN[1] + 350

        self.engineer = PuppetCharacter(scale_factor=char_scale, config=CharacterPresets.software_engineer())

        self.engineer.x = ORIGIN[0] - 650

        self.engineer.y = floor_y

        self.engineer_base_y = floor_y

        self.engineer.set_expression(Expression.THINKING)

        self.engineer.direction = "right"



        # Blackboard coordinates (Scaled properly for physical screen space)
        self.logical_bx = int(self.W * 0.35)
        self.logical_by = int(self.H * 0.08)
        self.logical_bw = int(self.W * 0.58)
        self.logical_bh = int(self.H * 0.58)
        self.logical_board_cx = self.logical_bx + self.logical_bw // 2
        self.logical_board_cy = self.logical_by + self.logical_bh // 2
        self.bx = int(round(self.logical_bx * self.scale))
        self.by = int(round(self.logical_by * self.scale))
        self.bw = int(round(self.logical_bw * self.scale))
        self.bh = int(round(self.logical_bh * self.scale))
        self.board_cx = self.bx + self.bw // 2
        self.board_cy = self.by + self.bh // 2

        # Load Formulas (Clean Native Typst Math)
        self.f_1 = Formula(r"45 times 60 = 2700", font_size=68, color=COLOR_TEXT_PRIMARY)
        self.f_2 = Formula(r'45 times #text(fill: rgb("#00E5FF"))[$x$] = 2700', font_size=68, color=COLOR_TEXT_PRIMARY)
        self.f_3 = Formula(r'display(#text(fill: rgb("#00E5FF"))[$x$] = 2700 / 45)', font_size=68, color=COLOR_TEXT_PRIMARY)

        # Precompute formula board positions (in clean canonical logical coordinates)
        self.logical_formula_cx = self.logical_board_cx
        self.logical_formula_cy = self.logical_board_cy - 50
        self.f_1.x = self.logical_formula_cx - self.f_1.get_width() // 2
        self.f_1.y = self.logical_formula_cy - self.f_1.get_height() // 2
        self.f_2.x = self.logical_formula_cx - self.f_2.get_width() // 2
        self.f_2.y = self.logical_formula_cy - self.f_2.get_height() // 2
        self.f_3.x = self.logical_formula_cx - self.f_3.get_width() // 2
        self.f_3.y = self.logical_formula_cy - self.f_3.get_height() // 2

        self.f_alg.x = self.CX - self.f_alg.get_width() // 2
        self.f_alg.y = 65
        self.f_lin_alg.x = self.CX - self.f_lin_alg.get_width() // 2
        self.f_lin_alg.y = 65

        # Precompute Glowing Bounding Box around x in f_2 and f_3 (in physical screen coordinates)
        f2_bounds = self.f_2.get_bounds_of_color("#00E5FF")
        f3_bounds = self.f_3.get_bounds_of_color("#00E5FF")

        if f2_bounds:
            screen_x2_cx = (self.f_2.x + f2_bounds[0] + f2_bounds[2] / 2.0) * self.scale
            screen_x2_cy = (self.f_2.y + f2_bounds[1] + f2_bounds[3] / 2.0) * self.scale
            bw2 = (f2_bounds[2] + 24.0) * self.scale
            bh2 = (f2_bounds[3] + 20.0) * self.scale
        else:
            screen_x2_cx = float(self.board_cx)
            screen_x2_cy = float(self.board_cy - 50 * self.scale)
            bw2 = 50 * self.scale
            bh2 = 50 * self.scale
        self.x2_x = screen_x2_cx
        self.x2_y = screen_x2_cy
        self.rect_box2 = Rect(0, 0, int(round(bw2)), int(round(bh2)))
        self.rect_box2.center = (int(round(screen_x2_cx)), int(round(screen_x2_cy)))

        if f3_bounds:
            screen_x3_cx = (self.f_3.x + f3_bounds[0] + f3_bounds[2] / 2.0) * self.scale
            screen_x3_cy = (self.f_3.y + f3_bounds[1] + f3_bounds[3] / 2.0) * self.scale
            bw3 = (f3_bounds[2] + 24.0) * self.scale
            bh3 = (f3_bounds[3] + 20.0) * self.scale
        else:
            screen_x3_cx = float(self.board_cx - 150 * self.scale)
            screen_x3_cy = float(self.board_cy - 50 * self.scale)
            bw3 = 50 * self.scale
            bh3 = 50 * self.scale
        self.x3_x = screen_x3_cx
        self.x3_y = screen_x3_cy
        self.rect_box3 = Rect(0, 0, int(round(bw3)), int(round(bh3)))
        self.rect_box3.center = (int(round(screen_x3_cx)), int(round(screen_x3_cy)))

        self.gcam = _GraphCam(self.pixel_cx, self.pixel_cy, self.scale)

        # Animation 4 matrix (Clean Native Typst mat with square brackets)
        self.f_matrix = Formula(r'mat(delim: "[", 1, 1; 0, 1)', font_size=56, color=COLOR_TEXT_HERO)

        # Animation 4 vector field
        self.v_field = VectorField(
            func=lambda x, y: (x/400.0, y/400.0),
            x_range=(-300, 300, 100),
            y_range=(-200, 200, 100),
            color=COLOR_NEON_BLUE,
            color_tip=COLOR_CYAN_GLOW,
            arrow_scale=1.5,
            normalize=True,
            stroke=3
        )



    def _sync_frame_state(self, frame):
        self._synced_frame = frame
        # Character expression state updated first so idle animation evaluates current frame
        if T_THINKING_START <= frame < T_THINKING_END:
            self.engineer.set_expression(Expression.THINKING)
        else:
            self.engineer.set_expression(Expression.NEUTRAL)

        # Character internal animations and breath
        dt = 1.0 / FPS
        breath = self.engineer.animate_idle(frame * dt) * 2.0
        self.engineer.y = self.engineer_base_y + breath
        self.engineer.update(dt)

    def update(self, frame):
        self._sync_frame_state(frame)

    def draw(self, frame):
        if getattr(self, "_synced_frame", None) != frame:
            self._sync_frame_state(frame)

        # Camera Math (Anim 3 transition zoom into board)
        cam_zoom = 1.0
        cam_x, cam_y = self.pixel_cx, self.pixel_cy
        t_board_zoom = ease_io(frame_window(frame, T_A3_START, 45))
        if t_board_zoom > 0:
            cam_zoom = lerp(1.0, 1.8, t_board_zoom)
            target_focus_x = self.board_cx
            target_focus_y = self.board_cy
            cam_x = int(lerp(self.pixel_cx, target_focus_x, t_board_zoom))
            cam_y = int(lerp(self.pixel_cy, target_focus_y, t_board_zoom))

        def t_pt(px, py):
            nx = self.pixel_cx + (px - cam_x) * cam_zoom
            ny = self.pixel_cy + (py - cam_y) * cam_zoom
            return nx, ny

        # LAYER 1: The Math Grid (appears fully after zoom)
        self.grid.draw(self.screen, frame)

        # LAYER 2: The Physical Classroom (fades out as we zoom)
        classroom_alpha = int(255 * (1.0 - t_board_zoom))
        if classroom_alpha > 0:
            with self.screen.save_layer_alpha(classroom_alpha):
                if cam_zoom > 1.0:
                    self.screen.canvas.save()
                    self.screen.canvas.translate(self.pixel_cx, self.pixel_cy)
                    self.screen.canvas.scale(cam_zoom, cam_zoom)
                    self.screen.canvas.translate(-cam_x, -cam_y)

                draw_room_bg(self, self.screen, self.pixel_w, self.pixel_h, warm_tint=0.0)
                self.assets.draw_blackboard(self.bx, self.by, self.bw, self.bh, alpha=255, frame_color=(70, 48, 28), board_color=(28, 52, 40), surface=self.screen, camera=False)
            
                # ----------------------Animation 1-----------------------------
                # F1 (45 * 60 = 2700)
                a_f1 = fade(frame, T_A1_FORMULA_IN, 30, T_A1_MORPH, 30)
                if a_f1 > 0:
                    self.f_1.opacity = int(255 * a_f1)
                    self.f_1.write(self.screen, frame, T_A1_FORMULA_IN, 60)
                
                # F2 (45 * x = 2700)
                a_f2 = fade(frame, T_A1_MORPH, 30, T_A2_MORPH, 30)
                if a_f2 > 0:
                    self.f_2.opacity = int(255 * a_f2)
                    self.f_2.draw(self.screen)
                
                # F3 (x = 2700 / 45)
                a_f3 = fade(frame, T_A2_MORPH, 30)
                if a_f3 > 0:
                    self.f_3.opacity = int(255 * a_f3)
                    self.f_3.draw(self.screen)

                # ----------------------Animation 2-----------------------------
                # Glowing Bounding Box around x (Static on x of F2, then appears directly on x of F3 without sliding)
                a_box2 = fade(frame, T_A2_BOX, 30, T_A2_MORPH, 30)
                if a_box2 > 0:
                    with self.screen.save_layer_alpha(int(255 * a_box2)):
                        self.screen.draw_rect(
                            self.rect_box2,
                            fill=(*COLOR_CYAN_GLOW, 50),
                            stroke=(*COLOR_CYAN_GLOW, 230),
                            width=max(1.8, 2.5 * self.scale),
                            border_radius=float(8 * self.scale)
                        )

                a_box3 = fade(frame, T_A2_MORPH, 30, T_A3_START - 30, 30)
                if a_box3 > 0:
                    with self.screen.save_layer_alpha(int(255 * a_box3)):
                        self.screen.draw_rect(
                            self.rect_box3,
                            fill=(*COLOR_CYAN_GLOW, 50),
                            stroke=(*COLOR_CYAN_GLOW, 230),
                            width=max(1.8, 2.5 * self.scale),
                            border_radius=float(8 * self.scale)
                        )

                # Engineer gaze tracking
                if a_box3 > 0 and a_box2 > 0:
                    gt = frame_window(frame, T_A2_MORPH, 30)
                    gaze_x = lerp(self.x2_x, self.x3_x, gt)
                    gaze_y = lerp(self.x2_y, self.x3_y, gt)
                    self.engineer.look_at((gaze_x, gaze_y - int(280 * self.scale)), getattr(self, 'camera', None))
                elif a_box3 > 0:
                    self.engineer.look_at((self.x3_x, self.x3_y - int(280 * self.scale)), getattr(self, 'camera', None))
                elif a_box2 > 0:
                    self.engineer.look_at((self.x2_x, self.x2_y - int(280 * self.scale)), getattr(self, 'camera', None))
                else:
                    self.engineer.look_at(None)
                
                # Draw Character
                self.engineer.draw(self.screen, getattr(self, 'camera', None))

                if cam_zoom > 1.0:
                    self.screen.canvas.restore()

        # Draw Speech Bubble AFTER classroom layer is drawn
        if T_THINKING_START <= frame <= T_THINKING_END:
            sc = self.scale
            hx, hy = self.engineer.body_parts["head"].pos
            if getattr(self, 'camera', None):
                hx, hy = self.camera.transform(int(hx), int(hy))
            bx = hx + int(160 * sc)
            by = hy - int(195 * sc)

            self.ui.draw_dynamic_speech_bubble(
                "Missing numbers?", frame,
                T_THINKING_START, T_THINKING_END,
                sc, (bx, by),
                bg_color=C_BUBBLE_LIGHT, border_color=C_BUBBLE_BORDER, text_color=C_BUBBLE_TEXT,
                font_name="Inter_24pt-Bold.ttf", font_size=34,
                tail_side="left", pad_x=34, pad_y=22, corner_radius=20
            )

        # LAYER 3: Math Space Elements (Anim 3)
        if t_board_zoom >= 1.0:
            a_anim3 = 1.0 - fade(frame, T_A4_START, 30)

            # Title (clean crossfade: Algebra exits before Linear Algebra enters)
            a_alg_title = 1.0 - frame_window(frame, T_A4_START - 20, 20)
            if a_alg_title > 0.001:
                self.f_alg.opacity = int(255 * a_alg_title)
                self.f_alg.write(self.screen, frame, T_A3_START + 60, 45)

            if frame >= T_A4_START:
                t_title_trans = fade(frame, T_A4_START, 30)
                self.f_lin_alg.opacity = int(255 * t_title_trans)
                self.f_lin_alg.write(self.screen, frame, T_A4_START, 30)

            # Graphs (Fades out when Anim 4 starts)
            if a_anim3 > 0:
                t_graph = ease_out(frame_window(frame, T_A3_GRAPH_LINEAR, 180))
                self.graph.progress = t_graph

                if a_anim3 < 1.0:
                    with self.screen.save_layer_alpha(int(255 * a_anim3)):
                        self.graph.draw(self.screen, camera=self.gcam)
                else:
                    self.graph.draw(self.screen, camera=self.gcam)

        # LAYER 4: Linear Algebra (Anim 4)
        if frame >= T_A4_START:
            # Shift logic starting at MATRIX_IN
            t_shift = ease_io(frame_window(frame, T_A4_MATRIX_IN, 60))
            shift_x_matrix = int(320 * t_shift)
            shift_x_vectors = 378 * t_shift

            # Grid Shear transform
            shear_t = ease_io(frame_window(frame, T_A4_TRANSFORM, T_A4_TRANSFORM_END - T_A4_TRANSFORM))
            m00, m01, m10, m11 = 1.0, lerp(0.0, 1.0, shear_t), 0.0, 1.0
            self.v_field.matrix_transform = (m00, m01, m10, m11)
            
            common_cy = self.CY - 20
            common_cy_px = self.pixel_cy - int(20 * self.scale)
            
            # Vector Field
            a_vectors = fade(frame, T_A4_START, 45, T_END - 30, 30)
            if a_vectors > 0:
                self.v_field.opacity = int(255 * a_vectors)
                self.v_field.draw(self.screen, camera=_FieldCam(self.pixel_cx, common_cy_px, shift_x_vectors, self.scale))

            # Matrix 
            a_matrix = fade(frame, T_A4_MATRIX_IN, 30, T_END - 30, 30)
            if a_matrix > 0:
                self.f_matrix.x = self.CX - self.f_matrix.get_width() // 2 + shift_x_matrix
                self.f_matrix.y = common_cy - self.f_matrix.get_height() // 2
                self.f_matrix.opacity = int(255 * a_matrix)
                self.f_matrix.write(self.screen, frame, T_A4_MATRIX_IN, 45)

        self._draw_dialogue(frame)

        # Fade in from black at the very start
        a_fade_in = 1.0 - fade(frame, T_FADE_IN, 30)
        if a_fade_in > 0:
            self.screen.draw_rect((0, 0, self.pixel_w, self.pixel_h), color=(0, 0, 0), alpha=a_fade_in)



    def _draw_dialogue(self, frame):

        segments = [

            (int(0.5 * FPS), T_A1_MORPH, int(0.5 * FPS), 1, True),

            (T_A1_MORPH + 30, T_A2_BOX + 15, T_A1_MORPH + 30, 2, True),

            (T_A2_BOX + 30, T_A3_START, T_A2_BOX + 30, 3, True),

            (T_A4_START + 15, T_A4_VECTOR_FIELD - 15, T_A4_START + 15, 4, True),

            (T_A4_VECTOR_FIELD + 15, T_A4_TRANSFORM + 120, T_A4_VECTOR_FIELD + 15, 5, True),

            (T_A4_TRANSFORM + 150, T_END - 30, T_A4_TRANSFORM + 150, 6, True),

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

            t_board = ease_io(frame_window(frame, T_A3_START, 45))

            

            # Room theme
            r_bg = (*COLOR_BG_CARD, 230)
            r_border = (*COLOR_BORDER, 220)
            r_name = (*COLOR_BG_DARK, 255)
            r_name_col = COLOR_TEXT_PRIMARY

            # Grid theme
            g_bg = (*COLOR_BG_SURFACE, 230)
            g_border = (*COLOR_BORDER_HOT, 220)
            g_name = (*COLOR_BG_DARK, 255)
            g_name_col = COLOR_CYAN_GLOW

            

            c_bg = (

                int(lerp(r_bg[0], g_bg[0], t_board)),

                int(lerp(r_bg[1], g_bg[1], t_board)),

                int(lerp(r_bg[2], g_bg[2], t_board)),

                int(lerp(r_bg[3], g_bg[3], t_board))

            )

            c_border = (

                int(lerp(r_border[0], g_border[0], t_board)),

                int(lerp(r_border[1], g_border[1], t_board)),

                int(lerp(r_border[2], g_border[2], t_board)),

                int(lerp(r_border[3], g_border[3], t_board))

            )

            c_name_bg = (

                int(lerp(r_name[0], g_name[0], t_board)),

                int(lerp(r_name[1], g_name[1], t_board)),

                int(lerp(r_name[2], g_name[2], t_board)),

                int(lerp(r_name[3], g_name[3], t_board))

            )

            c_name_col = (

                int(lerp(r_name_col[0], g_name_col[0], t_board)),

                int(lerp(r_name_col[1], g_name_col[1], t_board)),

                int(lerp(r_name_col[2], g_name_col[2], t_board)),

                255

            )



            self.ui.draw_dialogue_hud(

                text=text, 

                revealed_chars=revealed, 

                frame=frame, 

                scale=self.scale, 

                pos=(260, 870), 

                box_w=1400, 

                name_w=250,

                bg_color=c_bg,

                border_color=c_border,

                name_bg_color=c_name_bg,

                name_color=c_name_col,

                alpha=a_hud

            )



if __name__ == "__main__":
    AlgebraSystemsScene.run()

