"""Gridnum All of Maths — Scene 6: Mathematical Logic, Set Theory & Paradoxes."""

import math
import os
import random
import sys
import skia

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

from clients.gridnum._brand.palette import (
    COLOR_ACCENT_GOLD,
    COLOR_ALERT,
    COLOR_BG_CARD,
    COLOR_BG_DARK,
    COLOR_BG_SURFACE,
    COLOR_BORDER,
    COLOR_BORDER_HOT,
    COLOR_CYAN_GLOW,
    COLOR_NEON_BLUE,
    COLOR_SUCCESS,
    COLOR_TEXT_HERO,
    COLOR_TEXT_PRIMARY,
    COLOR_VIOLET_DEPTH,
)
from clients.gridnum.videos.all_of_maths._common import (
    StatelessParticle,
    draw_room_bg,
    ease_io,
    ease_out,
    fade,
    frame_window,
    lerp,
    typewriter,
)
from engine import GameScene, ORIGIN
from engine.assets import AssetRenderer
from engine.characters import CharacterPresets, Expression, PuppetCharacter
from engine.environment import MathGridBackground
from engine.geometry.two_d import Circle2D
from engine.graphs import Table
from engine.typesetting import Formula
from engine.ui import UIRenderer

LOGICAL_W = 1920
LOGICAL_H = 1080
FPS = 30
DURATION = 125.0
N_FRAMES = int(DURATION * FPS)

# -- Timings --
T_FADE_IN = 0
T_A1_TEXT_IN = int(1.0 * FPS)
T_A2_FORMULA_IN = int(27.0 * FPS)
T_A2_TABLE_IN = int(31.5 * FPS)
T_A2_PULSE = int(32.5 * FPS)
T_A3_SHATTER = int(49.0 * FPS)
T_A3_CIRCLES_IN = int(53.0 * FPS)
T_A4_MERGE = int(69.0 * FPS)
T_A4_UNION = int(79.0 * FPS)
T_A4_INTERSECT = int(93.0 * FPS)
T_A4_DIFF = int(107.0 * FPS)
T_END = int(120.0 * FPS)

BG = COLOR_BG_DARK
BG_GRID = COLOR_BORDER
C_TABLE = COLOR_TEXT_PRIMARY
C_TRUE = COLOR_SUCCESS
C_FALSE = COLOR_ALERT
C_CYAN = COLOR_CYAN_GLOW
C_MAGENTA = COLOR_VIOLET_DEPTH


class NodeElement:
    def __init__(self, x, y, col):

        self.x = x

        self.y = y

        self.col = col

        self.phase = random.uniform(0, math.pi*2)

        

class LogicSetsParadoxScene(GameScene):

    def setup(self):
        self.add_sound("drone_mystery.wav", start_frame=0, gain_db=-2.0)
        self.add_sound("typing_data.wav", start_frame=T_A1_TEXT_IN, gain_db=0.0)
        self.add_sound("typing_data.wav", start_frame=T_A2_FORMULA_IN, gain_db=0.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A2_TABLE_IN, gain_db=-1.0)
        self.add_sound("ding.wav", start_frame=T_A2_PULSE, gain_db=0.0)
        self.add_sound("earth_cracking.wav", start_frame=T_A3_SHATTER, gain_db=-1.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A3_CIRCLES_IN, gain_db=-1.0)
        self.add_sound("scifi_scanner.wav", start_frame=T_A4_MERGE, gain_db=-1.0)
        self.add_sound("scifi_scanner.wav", start_frame=T_A4_UNION, gain_db=-1.0)
        self.add_sound("scifi_scanner.wav", start_frame=T_A4_INTERSECT, gain_db=-1.0)
        self.add_sound("scifi_scanner.wav", start_frame=T_A4_DIFF, gain_db=-1.0)


        self.scene_length = N_FRAMES

        self.ui = UIRenderer(self)

        self.assets = AssetRenderer(self)

        # Classroom setup
        char_scale = 500
        floor_y = ORIGIN[1] + 350
        self.scientist = PuppetCharacter(scale_factor=char_scale, config=CharacterPresets.software_engineer())
        self.scientist.x = ORIGIN[0] - 650
        self.scientist.y = floor_y
        self.scientist_base_y = floor_y
        self.scientist.set_expression(Expression.NEUTRAL)
        self.scientist.direction = "right"

        # Blackboard coordinates (Scaled properly for physical screen space)
        self.logical_bx = 672
        self.logical_by = 84
        self.logical_bw = 1116
        self.logical_bh = 630
        self.logical_board_cx = self.logical_bx + self.logical_bw // 2
        self.logical_board_cy = self.logical_by + self.logical_bh // 2
        self.bx = int(round(self.logical_bx * self.scale))
        self.by = int(round(self.logical_by * self.scale))
        self.bw = int(round(self.logical_bw * self.scale))
        self.bh = int(round(self.logical_bh * self.scale))
        self.board_cx = self.bx + self.bw // 2
        self.board_cy = self.by + self.bh // 2

        # Paradox Formulas
        setup = r"\usepackage{amsmath} \usepackage{amssymb}"
        self.f_calc_title = Formula(r"\textbf{Calculus}", font_size=56, color=COLOR_ACCENT_GOLD, setup=setup)
        self.f_calc_power = Formula(r"\int f(x)\,dx \qquad \frac{d}{dx} f(x)", font_size=64, color=COLOR_TEXT_PRIMARY, setup=setup)
        self.f_paradox_title = Formula(r"\textbf{Structural Paradoxes}", font_size=46, color=COLOR_ALERT, setup=setup)
        self.f_div_zero = Formula(r"$\frac{1}{0} = ?$", font_size=56, color=COLOR_TEXT_PRIMARY, setup=setup)
        self.f_russell = Formula(r"R = {x | x in.not x}", font_size=50, color=COLOR_TEXT_PRIMARY)

        self.grid = MathGridBackground(
            width=self.pixel_w, height=self.pixel_h, bg_color=BG, line_color=BG_GRID,
            cell_size=60, major_every=4, minor_opacity=0.08, major_opacity=0.20,
            scale=self.scale, vignette=False, spotlight=False
        )

        # Titles
        self.f_logic_title = Formula(r"\textbf{Mathematical Logic}", font_size=72, color=COLOR_TEXT_HERO, setup=setup)
        self.f_set_title = Formula(r"\textbf{Set Theory}", font_size=72, color=COLOR_TEXT_HERO, setup=setup)
        self.f_implies = Formula(r"P => Q", font_size=72, color=COLOR_TEXT_PRIMARY)

        

        # Dialogues

        self.dialogue_lines = {

            1: "Mathematics had grown powerful, yet it relied heavily on human intuition.",

            2: "To prevent a collapse from paradoxes, a strict, universal rulebook was needed to formalize reasoning.",

            3: "Set Theory provided the foundation, grouping infinite concepts into precise, manageable structures.",

            4: "Operations like Union, Intersection, and Difference translate complex logic into visual regions."

        }

        

        # Truth table
        self.truth_table = Table(
            x=0, 
            y=136,
            headers=["P", "Q", "P ⇒ Q"],
            rows=[
                ["T", "T", "T"],
                ["T", "F", "F"],
                ["F", "T", "T"],
                ["F", "F", "T"]
            ],
            col_widths=[190, 190, 310],
            row_height=106,
            header_row_height=116,
            cell_padding_x=24,
            cell_padding_y=20,
            heading_col_pad=0,
            heading_row_pad=0,
            header_colors=[COLOR_BG_SURFACE, COLOR_BG_CARD, COLOR_BG_SURFACE],
            alt_row_color=COLOR_BG_CARD,
            row_color=COLOR_BG_DARK,
            border_color=COLOR_ACCENT_GOLD,
            border_width=2.5,
            corner_radius=16.0,
            show_vertical_lines=True,
            vertical_line_alpha=35,
            font_size=48,
            header_font_size=48,
            cell_font_size=48,
            header_font_name="Inter_24pt-Bold.ttf",
            cell_font_name="Inter_24pt-Bold.ttf",
            bold_cells=True,
            bool_pill=False,
            use_math=True,
            bool_tint=True,
            true_color=COLOR_SUCCESS,
            false_color=COLOR_ALERT,
            header_text_color=COLOR_TEXT_PRIMARY
        )

        # Set Theory
        self.set_a = Circle2D(radius=220, color=C_CYAN, stroke_width=8)
        self.set_b = Circle2D(radius=220, color=C_MAGENTA, stroke_width=8)

        self.f_intersect = Formula(r"A inter B", font_size=70, color=COLOR_TEXT_PRIMARY)
        self.f_union = Formula(r"A union B", font_size=70, color=COLOR_TEXT_PRIMARY)
        self.f_diff = Formula(r"A - B", font_size=70, color=COLOR_TEXT_PRIMARY)

        rng_shatter = random.Random(2026)
        sx0, sy0 = self.camera.transform(0, 136)
        self.shatter_particles = [
            StatelessParticle(
                T_A3_SHATTER,
                sx0,
                sy0,
                COLOR_CYAN_GLOW if i % 2 == 0 else COLOR_NEON_BLUE,
                scale=self.scale,
                rng=rng_shatter,
            )
            for i in range(350)
        ]

        

        # Deterministic, separate set elements with guaranteed boundary clearance (>= 40px)
        rng = random.Random(1)
        CLEARANCE = 40.0
        R = 220.0

        # Circle A nodes (Cyan)
        nodes_a_priv = []
        while len(nodes_a_priv) < 7:
            lx = rng.uniform(-180, 180)
            ly = rng.uniform(-180, 180)
            dA = math.hypot(lx, ly)
            dB = math.hypot(lx - 240, ly)
            if (R - dA >= CLEARANCE) and (dB - R >= CLEARANCE):
                if all(math.hypot(n.x - lx, n.y - ly) > 42 for n in nodes_a_priv):
                    ne = NodeElement(lx, ly, C_CYAN)
                    ne.is_overlap = False
                    nodes_a_priv.append(ne)

        nodes_a_overlap = []
        while len(nodes_a_overlap) < 4:
            lx = rng.uniform(40, 180)
            ly = rng.uniform(-140, 140)
            dA = math.hypot(lx, ly)
            dB = math.hypot(lx - 240, ly)
            if (R - dA >= CLEARANCE) and (R - dB >= CLEARANCE):
                if all(math.hypot(n.x - lx, n.y - ly) > 42 for n in nodes_a_priv + nodes_a_overlap):
                    ne = NodeElement(lx, ly, C_CYAN)
                    ne.is_overlap = True
                    nodes_a_overlap.append(ne)

        self.nodes_a = nodes_a_priv + nodes_a_overlap

        # Circle B nodes (Magenta)
        nodes_b_priv = []
        while len(nodes_b_priv) < 7:
            lx = rng.uniform(-180, 180)
            ly = rng.uniform(-180, 180)
            dB = math.hypot(lx, ly)
            dA = math.hypot(lx + 240, ly)
            if (R - dB >= CLEARANCE) and (dA - R >= CLEARANCE):
                if all(math.hypot(n.x - lx, n.y - ly) > 42 for n in nodes_b_priv):
                    ne = NodeElement(lx, ly, C_MAGENTA)
                    ne.is_overlap = False
                    nodes_b_priv.append(ne)

        world_a_overlap = [(-120 + n.x, n.y) for n in nodes_a_overlap]
        nodes_b_overlap = []
        while len(nodes_b_overlap) < 4:
            lx = rng.uniform(-180, -40)
            ly = rng.uniform(-140, 140)
            dB = math.hypot(lx, ly)
            dA = math.hypot(lx + 240, ly)
            if (R - dB >= CLEARANCE) and (R - dA >= CLEARANCE):
                if all(math.hypot(n.x - lx, n.y - ly) > 42 for n in nodes_b_priv + nodes_b_overlap):
                    w_bx = 120 + lx
                    w_by = ly
                    if all(math.hypot(w_bx - wa[0], w_by - wa[1]) > 40 for wa in world_a_overlap):
                        ne = NodeElement(lx, ly, C_MAGENTA)
                        ne.is_overlap = True
                        nodes_b_overlap.append(ne)

        self.nodes_b = nodes_b_priv + nodes_b_overlap
        self.nodes_ab = []



    def _draw_dialogue(self, frame):

        segments = [

            # (start_f, end_f, ts, idx, fade_out)

            (int(2.0 * FPS), int(11.0 * FPS), int(2.0 * FPS), 1, True),

            (int(13.0 * FPS), int(25.0 * FPS), int(13.0 * FPS), 2, True),

            (int(58.0 * FPS), int(68.0 * FPS), int(58.0 * FPS), 3, True),

            (int(80.0 * FPS), int(112.0 * FPS), int(80.0 * FPS), 4, True)

        ]



        text, start_f, end_f, idx, do_fade = "", 0, 0, 0, True

        for s_start, s_end, s_ts, s_idx, s_fade in segments:

            if s_start <= frame < s_end:

                text, start_f, end_f, ts, idx, do_fade = self.dialogue_lines[s_idx], s_start, s_end, s_ts, s_idx, s_fade

                break

                

        if not text or frame < ts: return

        

        revealed = typewriter(frame, ts, len(text), cps=40)

        

        # Fade out

        a_hud = 1.0

        if do_fade and frame > end_f - 30:

            a_hud = max(0.0, (end_f - frame) / 30.0)

            

        if a_hud > 0:

            t_board = ease_io(frame_window(frame, T_A2_FORMULA_IN - 60, 60))

            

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
                speaker="NARRATOR",
                bg_color=c_bg,
                border_color=c_border,
                name_bg_color=c_name_bg,
                name_color=c_name_col,
                alpha=a_hud
            )



    def _sync_frame_state(self, frame):
        self._synced_frame = frame
        dt = 1.0 / FPS
        breath = self.scientist.animate_idle(frame * dt) * 2.0
        self.scientist.y = self.scientist_base_y + breath

        self.scientist.set_expression(Expression.NEUTRAL)

        # Gaze towards the board only when equations are being written on the board
        if (30 <= frame < 330) or (360 <= frame < 750):
            self.scientist.look_at((self.board_cx, self.board_cy - int(100 * self.scale)), getattr(self, 'camera', None))
        else:
            self.scientist.look_at(None)

        self.scientist.update(dt)

    def update(self, frame):
        self._sync_frame_state(frame)

    def draw(self, frame):
        if getattr(self, "_synced_frame", None) != frame:
            self._sync_frame_state(frame)

        self.screen.fill(BG)
        self.grid.draw(self.screen, frame)

        # ── ANIMATION 1: The Formalization Classroom ──
        # Camera Math (Anim 2 transition zoom into board)
        cam_zoom = 1.0
        cam_x, cam_y = self.pixel_cx, self.pixel_cy
        t_board_zoom = ease_io(frame_window(frame, T_A2_FORMULA_IN - 60, 60))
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

        a_classroom = 1.0 - t_board_zoom
        if a_classroom > 0:
            self.screen.save_layer_alpha(alpha=int(255 * a_classroom))
            if cam_zoom > 1.0:
                cx, cy = t_pt(self.pixel_cx, self.pixel_cy)
                self.screen.canvas.save()
                self.screen.canvas.translate(cx, cy)
                self.screen.canvas.scale(cam_zoom, cam_zoom)
                self.screen.canvas.translate(-self.pixel_cx, -self.pixel_cy)

            draw_room_bg(self, self.screen, self.pixel_w, self.pixel_h, warm_tint=0.0)
            self.assets.draw_blackboard(self.bx, self.by, self.bw, self.bh, alpha=255, frame_color=(70, 48, 28), board_color=(28, 52, 40), surface=self.screen, camera=False)

            # Calculus on the board
            t_calc = fade(frame, 30, 30, 330, 30)
            if t_calc > 0:
                self.f_calc_title.x = self.logical_board_cx - self.f_calc_title.get_width() // 2
                self.f_calc_title.y = self.logical_by + 60
                self.f_calc_title.opacity = int(255 * t_calc)
                self.f_calc_title.write(self.screen, frame, 30, 30)

                self.f_calc_power.x = self.logical_board_cx - self.f_calc_power.get_width() // 2
                self.f_calc_power.y = self.logical_by + 240
                self.f_calc_power.opacity = int(255 * t_calc)
                self.f_calc_power.write(self.screen, frame, 60, 90)

            # Paradoxes on the board
            t_para1 = ease_out(frame_window(frame, 360, 30))
            if t_para1 > 0:
                self.f_paradox_title.x = self.logical_board_cx - self.f_paradox_title.get_width() // 2
                self.f_paradox_title.y = self.logical_by + 45
                self.f_paradox_title.opacity = int(255 * t_para1)
                self.f_paradox_title.write(self.screen, frame, 360, 30)

            t_para2 = ease_out(frame_window(frame, 390, 30))
            if t_para2 > 0:
                self.f_div_zero.x = self.logical_board_cx - self.f_div_zero.get_width() // 2
                self.f_div_zero.y = self.logical_by + 155
                self.f_div_zero.opacity = int(255 * t_para2)
                self.f_div_zero.write(self.screen, frame, 390, 90)

            t_para3 = ease_out(frame_window(frame, 480, 30))
            if t_para3 > 0:
                self.f_russell.x = self.logical_board_cx - self.f_russell.get_width() // 2
                self.f_russell.y = self.logical_by + 405
                self.f_russell.opacity = int(255 * t_para3)
                self.f_russell.write(self.screen, frame, 480, 90)

            self.scientist.draw(self.screen, getattr(self, 'camera', None))

            if cam_zoom > 1.0:
                self.screen.canvas.restore()
            self.screen.restore()

        # ── ANIMATION 2: Mathematical Logic ──
        if frame >= T_A2_FORMULA_IN and frame < T_A3_SHATTER + 30:
            a_logic = fade(frame, T_A2_FORMULA_IN + 40, 30, T_A3_SHATTER, 10)
            if a_logic > 0:
                # Main Implication
                self.f_implies.x = int(self.CX - self.f_implies.get_width() // 2)
                self.f_implies.y = 240
                self.f_implies.opacity = int(255 * a_logic)
                self.f_implies.write(self.screen, frame, T_A2_FORMULA_IN + 70, 45)

                # Truth Table
                t_table = ease_out(frame_window(frame, T_A2_TABLE_IN, 45))
                if t_table > 0:
                    self.truth_table.opacity = int(255 * a_logic * t_table)
                    t_pulse = frame_window(frame, T_A2_PULSE, 60)
                    self.truth_table.progress = ease_io(t_pulse)
                    self.truth_table.draw(self.screen, camera=self.camera)

        # ── ANIMATION 3: Shatter ──
        if frame >= T_A3_SHATTER:
            for p in self.shatter_particles:
                p.draw(self.screen, frame)

        # ── ANIMATION 3 & 4: Set Theory ──
        if frame >= T_A3_CIRCLES_IN:
            a_sets = fade(frame, T_A3_CIRCLES_IN, 30, T_END - 30, 30)
            if a_sets > 0:
                t_draw = ease_out(frame_window(frame, T_A3_CIRCLES_IN + 30, 90))

                # Positions
                base_dist = 300
                # Merge animation
                t_merge = ease_io(frame_window(frame, T_A4_MERGE, 90))
                dist = lerp(base_dist, 120, t_merge)

                CY_SET = 25
                ax, ay = -dist, CY_SET
                bx, by = dist, CY_SET

                t_union = ease_io(frame_window(frame, T_A4_UNION, 60))
                t_inter = ease_io(frame_window(frame, T_A4_INTERSECT, 60))
                t_diff  = ease_io(frame_window(frame, T_A4_DIFF, 60))

                sx_a, sy_a = self.camera.transform(ax, ay)
                sx_b, sy_b = self.camera.transform(bx, by)
                r_a = float(self.set_a.radius * self.scale)
                r_b = float(self.set_b.radius * self.scale)

                path_a = skia.Path()
                path_a.addCircle(float(sx_a), float(sy_a), r_a)
                path_b = skia.Path()
                path_b.addCircle(float(sx_b), float(sy_b), r_b)

                # Union Glow (79s -> 93s)
                union_glow = t_union * (1.0 - t_inter)
                if union_glow > 0:
                    union_path = skia.Op(path_a, path_b, skia.PathOp.kUnion_PathOp)
                    if union_path is not None:
                        paint = skia.Paint(Color=skia.Color(200, 200, 255, int(80 * a_sets * union_glow)), AntiAlias=True)
                        self.screen.canvas.drawPath(union_path, paint)

                # Intersection Glow (93s -> 107s)
                inter_glow = t_inter * (1.0 - t_diff)
                if inter_glow > 0:
                    inter_path = skia.Op(path_a, path_b, skia.PathOp.kIntersect_PathOp)
                    if inter_path is not None:
                        paint = skia.Paint(Color=skia.Color(180, 200, 255, int(150 * a_sets * inter_glow)), AntiAlias=True)
                        self.screen.canvas.drawPath(inter_path, paint)

                # Difference Glow (107s+)
                diff_glow = t_diff
                if diff_glow > 0:
                    diff_path = skia.Op(path_a, path_b, skia.PathOp.kDifference_PathOp)
                    if diff_path is not None:
                        paint = skia.Paint(Color=skia.Color(150, 255, 200, int(150 * a_sets * diff_glow)), AntiAlias=True)
                        self.screen.canvas.drawPath(diff_path, paint)

                # Draw Borders
                self.set_a.progress = t_draw
                self.set_a.x, self.set_a.y = ax, ay
                self.set_a.opacity = int(255 * a_sets)
                self.set_a.draw(self.screen, camera=self.camera)

                self.set_b.progress = t_draw
                self.set_b.x, self.set_b.y = bx, by
                self.set_b.opacity = int(255 * a_sets)
                self.set_b.draw(self.screen, camera=self.camera)

                # Draw Nodes (Keep Cyan and Magenta separate throughout entire scene)
                t_nodes = ease_out(frame_window(frame, T_A3_CIRCLES_IN + 90, 60))
                if t_nodes > 0:
                    rad_dot = max(3, int(5 * self.scale))

                    # Circle A Nodes (Cyan)
                    for n in self.nodes_a:
                        nx = ax + n.x
                        ny = ay + n.y
                        if n.is_overlap:
                            # In overlap: active in Union & Intersection; dimmed in Difference
                            op_factor = 1.0 - 0.75 * t_diff
                        else:
                            # Private A: active in Union & Difference; dimmed in Intersection
                            op_factor = 1.0 - 0.75 * t_inter * (1.0 - t_diff)
                        n_alpha = int(255 * a_sets * t_nodes * op_factor)
                        snx, sny = self.camera.transform(nx, ny)
                        self.screen.draw_circle((*n.col, n_alpha), (int(snx), int(sny)), rad_dot)

                    # Circle B Nodes (Magenta)
                    for n in self.nodes_b:
                        nx = bx + n.x
                        ny = by + n.y
                        if n.is_overlap:
                            # In overlap: active in Union & Intersection; dimmed in Difference
                            op_factor = 1.0 - 0.75 * t_diff
                        else:
                            # Private B: active in Union; dimmed in Intersection & Difference
                            op_factor = 1.0 - 0.75 * max(t_inter, t_diff)
                        n_alpha = int(255 * a_sets * t_nodes * op_factor)
                        snx, sny = self.camera.transform(nx, ny)
                        self.screen.draw_circle((*n.col, n_alpha), (int(snx), int(sny)), rad_dot)

                # Math Texts
                if t_union > 0:
                    stext_y = 220

                    if t_inter < 0.5:
                        self.f_union.opacity = int(255 * a_sets * union_glow)
                        self.f_union.x = int(self.CX - self.f_union.get_width() // 2)
                        self.f_union.y = int(stext_y)
                        self.f_union.draw(self.screen)
                    elif t_diff < 0.5:
                        self.f_intersect.opacity = int(255 * a_sets * inter_glow)
                        self.f_intersect.x = int(self.CX - self.f_intersect.get_width() // 2)
                        self.f_intersect.y = int(stext_y)
                        self.f_intersect.draw(self.screen)
                    else:
                        self.f_diff.opacity = int(255 * a_sets * diff_glow)
                        self.f_diff.x = int(self.CX - self.f_diff.get_width() // 2)
                        self.f_diff.y = int(stext_y)
                        self.f_diff.draw(self.screen)



        # GameScene Titles

        if T_A2_FORMULA_IN <= frame < T_A3_SHATTER + 30:

            a_logic_title = fade(frame, T_A2_FORMULA_IN, 30, T_A3_SHATTER, 10)

            if a_logic_title > 0:

                self.f_logic_title.x = int(self.CX - self.f_logic_title.get_width() // 2)

                self.f_logic_title.y = 65

                self.f_logic_title.opacity = int(255 * a_logic_title)

                self.f_logic_title.write(self.screen, frame, T_A2_FORMULA_IN, 30)

                

        if frame >= T_A3_CIRCLES_IN - 30:

            a_set_title = fade(frame, T_A3_CIRCLES_IN - 30, 30, T_END - 30, 30)

            if a_set_title > 0:

                self.f_set_title.x = int(self.CX - self.f_set_title.get_width() // 2)

                self.f_set_title.y = 65

                self.f_set_title.opacity = int(255 * a_set_title)

                self.f_set_title.write(self.screen, frame, T_A3_CIRCLES_IN - 30, 30)

        

        self._draw_dialogue(frame)

        

        # Fade in from black

        a_fade_in = 1.0 - fade(frame, T_FADE_IN, 30)

        if a_fade_in > 0:

            self.screen.draw_rect(self.screen.get_rect(), color=(0, 0, 0), alpha=a_fade_in)

if __name__ == "__main__":
    LogicSetsParadoxScene.run()

