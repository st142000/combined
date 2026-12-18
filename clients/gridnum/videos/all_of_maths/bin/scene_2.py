import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

from clients.gridnum._brand.palette import (
    COLOR_ACCENT_EMERALD,
    COLOR_ALERT,
    COLOR_BG_CARD,
    COLOR_BG_DARK,
    COLOR_BG_SURFACE,
    COLOR_BORDER,
    COLOR_BORDER_HOT,
    COLOR_CYAN_GLOW,
    COLOR_SUCCESS,
    COLOR_TEXT_DIM,
    COLOR_TEXT_HERO,
    COLOR_TEXT_PRIMARY,
)
from clients.gridnum.videos.all_of_maths._common import (
    draw_room_bg,
    draw_scaled_surface,
    ease_in,
    ease_io,
    ease_out,
    fade,
    frame_window,
    lerp,
    typewriter,
)
from engine import GameScene, ORIGIN, Surface
from engine.assets import AssetRenderer
from engine.characters import CharacterPresets, Expression, PuppetCharacter
from engine.environment import MathGridBackground
from engine.typesetting import Formula
from engine.ui import UIRenderer



LOGICAL_W   = 1920

LOGICAL_H   = 1080

FPS         = 30

DURATION    = 168.0

N_FRAMES    = int(DURATION * FPS)



# -- Timings --

T_A1_START  = int( 0.0 * FPS)   

T_A1_IMG1   = int( 1.0 * FPS)   # days

T_A1_IMG2   = int( 2.5 * FPS)   # livestock

T_A1_IMG3   = int( 4.0 * FPS)   # grain

T_A1_NODES  = int( 10.0 * FPS)  # images fade, numbers 1-9 appear

T_THINKING_START = int( 19.0 * FPS)

T_A2_START  = int( 25.0 * FPS)  # 0 and negatives appear

T_A3_START  = int( 50.0 * FPS)  # Bar chart 6+6+6+6

T_A4_START  = int( 70.0 * FPS)  # 3+4x2

T_A5_START  = int( 100.0 * FPS)  # Network tree (Integers)

T_A6_START  = int( 120.0 * FPS) # Prime filter shatter

T_A7_START  = int( 140.0 * FPS) # Prime merge & scan



# ── Colours ───────────────────────────────────────────────────────────────────

BG              = COLOR_BG_DARK
BG_GRID         = COLOR_BORDER
C_BUBBLE_LIGHT  = (*COLOR_TEXT_PRIMARY, 250)
C_BUBBLE_BORDER = (*COLOR_TEXT_DIM, 255)
C_BUBBLE_TEXT   = COLOR_BG_DARK



def get_formula_sub_bounds(formula, indices):
    """Calculates the bounding box (min_x, min_y, w, h) of a subset of symbols in Formula."""
    if not hasattr(formula, "_symbols") or not formula._symbols:
        return None
    flat_x = [p[0] for i in indices if i < len(formula._symbols) for sub in formula._symbols[i] for p in sub]
    flat_y = [p[1] for i in indices if i < len(formula._symbols) for sub in formula._symbols[i] for p in sub]
    if not flat_x or not flat_y:
        return None
    return (min(flat_x), min(flat_y), max(flat_x) - min(flat_x), max(flat_y) - min(flat_y))


class Node:
    def __init__(self, id, x, y, depth, is_prime=False):
        self.id = id
        self.x = x
        self.y = y
        self.depth = depth
        self.is_prime = is_prime
        self.children = []


def is_prime(n):
    if n < 2:
        return False
    for i in range(2, int(math.sqrt(n)) + 1):
        if n % i == 0:
            return False
    return True


class NumbersHistoryScene(GameScene):

    def setup(self):
        self.add_sound("drone_mystery.wav", start_frame=0, gain_db=-2.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A1_START, gain_db=-1.0)
        self.add_sound("pop_multiple.wav", start_frame=T_A1_IMG1, gain_db=0.0)
        self.add_sound("pop_multiple.wav", start_frame=T_A1_IMG2, gain_db=0.0)
        self.add_sound("pop_multiple.wav", start_frame=T_A1_IMG3, gain_db=0.0)
        self.add_sound("pop_multiple.wav", start_frame=T_A1_NODES, gain_db=0.0)
        self.add_sound("whoosh_1.wav", start_frame=T_THINKING_START, gain_db=-1.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A2_START, gain_db=-1.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A3_START, gain_db=-1.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A4_START, gain_db=-1.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A5_START, gain_db=-1.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A6_START, gain_db=-1.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A7_START, gain_db=-1.0)


        self.scene_length = N_FRAMES

        self.ui = UIRenderer(self)

        self.assets = AssetRenderer(self)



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

        

        # Character setup (Layer 2)

        char_scale = 500

        floor_y = ORIGIN[1] + 350

        self.scientist = PuppetCharacter(scale_factor=char_scale, config=CharacterPresets.software_engineer())

        self.scientist.x = (ORIGIN[0] - 650)

        self.scientist.y = floor_y

        self.scientist.set_expression(Expression.HAPPY)

        self.scientist.direction = "right"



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

        

        cur_dir = os.path.dirname(os.path.abspath(__file__))
        p = cur_dir
        graphics_dir = None
        while True:
            candidate = os.path.join(p, "graphics")
            if os.path.isdir(candidate):
                graphics_dir = candidate
                break
            parent = os.path.dirname(p)
            if parent == p:
                break
            p = parent

        def load_or_placeholder(filename, w, h):
            if graphics_dir:
                fp = os.path.join(graphics_dir, filename)
                if os.path.isfile(fp):
                    try:
                        return Surface.load(fp).scale(w, h)
                    except Exception:
                        pass
            surf = Surface(w, h)
            surf.fill((0, 0, 0, 0))
            return surf

        # Load Images
        img_size = int(320 * self.scale)
        self.img_days = load_or_placeholder("days.png", img_size, img_size)
        self.img_live = load_or_placeholder("livestock.png", img_size, img_size)
        self.img_grain = load_or_placeholder("grain.png", img_size, img_size)

        # Anim 2 Additions
        self.board_font = self.get_font("Inter_24pt-Bold.ttf", 68)

        self.img_tape = load_or_placeholder("measuring tape.png", int(300 * self.scale), int(300 * self.scale))
        self.img_weight = load_or_placeholder("weighing machine.png", int(300 * self.scale), int(300 * self.scale))

        

        # Dialogues

        self.dialogue_lines = {

            1: "Counting physical objects (days, livestock) required a new tool.",

            2: "Numbers: Abstract symbols invented to represent real-world quantities.",

            3: "The system expanded beyond basic counting to describe complex reality.",

            4: "Zero defines absolute absence. Negatives represent deficits or debt.",

            5: "Arithmetic mechanically manipulates these quantities; multiplication is just fast addition.",

            6: "Order of operations are strict rules; wrong sequences cause physical failures.",

            7: "Instead of measuring physical lengths or weights, Number Theory studies the properties of the pure numbers themselves.",

            8: "The core focus of this branch is the prime number—an integer that can only be divided by one and itself.",

            9: "This property forms the foundation of modern cryptography."

        }

        # Top Headings (Matching GameScene 4 specification)
        setup = r"\usepackage{xcolor} \usepackage{amsmath} \usepackage{amssymb}"
        self.f_arith = Formula(r"\textbf{Arithmetic}", font_size=80, color=COLOR_TEXT_HERO, setup=setup)
        self.f_num_theory = Formula(r"\textbf{Number Theory}", font_size=80, color=COLOR_TEXT_HERO, setup=setup)

        # Precompiled Mathematical Formulas
        self.tex_add = Formula(r"$\mathrm{Addition:}\quad 3 + 4 = 7$", font_size=48, setup=setup)
        self.tex_sub = Formula(r"$\mathrm{Subtraction:}\quad 8 - 5 = 3$", font_size=48, setup=setup)
        self.tex_mul = Formula(r"$\mathrm{Multiplication:}\quad 6 \times 3 = 18$", font_size=48, setup=setup)
        self.tex_mul_exp = Formula(r"$\implies \mkern-7mu \quad 6 + 6 + 6 = 18$", font_size=48, setup=setup)
        self.tex_eq = Formula(r"$3 + 4 \times 2$", font_size=115, color=(255, 255, 255), setup=setup)
        self.tex_simp = Formula(r"$3 + 8$", font_size=115, color=(255, 255, 255), setup=setup)
        self.tex_fin = Formula(r"$11$", font_size=115, color=(255, 255, 255), setup=setup)

        self.tex_title = Formula(r"$\mathrm{Prime\ Numbers:}$", font_size=54, color=COLOR_CYAN_GLOW, setup=setup)
        self.tex_l1 = Formula(r"$\text{An integer greater than } 1$", font_size=44, color=COLOR_TEXT_PRIMARY, setup=setup)
        self.tex_l2 = Formula(r"$\text{that can only be divided by } 1 \text{ and itself.}$", font_size=44, color=COLOR_TEXT_PRIMARY, setup=setup)
        self.tex_ex = Formula(r"$\text{Examples: } 2, 3, 5, 7, 11, 13\dots$", font_size=40, color=COLOR_ACCENT_EMERALD, setup=setup)

        self.tex_eq1 = Formula(r"$p \times q \rightarrow N$", font_size=76, color=COLOR_SUCCESS, setup=setup)
        self.tex_lbl1 = Formula(r"$\mathrm{Easy\ to\ compute}$", font_size=44, color=COLOR_SUCCESS, setup=setup)
        self.tex_ex1 = Formula(r"$\text{e.g. } 13 \times 17 \rightarrow 221$", font_size=38, color=COLOR_TEXT_PRIMARY, setup=setup)

        self.tex_eq2 = Formula(r"$N \rightarrow p \times q$", font_size=76, color=COLOR_ALERT, setup=setup)
        self.tex_lbl2 = Formula(r"$\mathrm{Hard\ to\ reverse}$", font_size=44, color=COLOR_ALERT, setup=setup)
        self.tex_ex2 = Formula(r"$\text{e.g. } 221 \rightarrow 13 \times 17$", font_size=38, color=COLOR_TEXT_PRIMARY, setup=setup)

        # Precomputed formula sub-bounds
        self.b_red = get_formula_sub_bounds(self.tex_eq, [0, 1, 2])
        self.b_green = get_formula_sub_bounds(self.tex_eq, [2, 3, 4])



    # Tree code removed



    def _draw_dialogue(self, frame):

        segments = [

            # (start_f, end_f, ts, idx, fade_out)

            (int(1.5 * FPS), T_A1_NODES, int(1.5 * FPS), 1, True),

            (T_A1_NODES + 30, T_A2_START, T_A1_NODES + 30, 2, False),

            (T_A2_START, T_A2_START + int(8*FPS), T_A2_START, 3, False), 

            (T_A2_START + int(8*FPS), T_A3_START, T_A2_START + int(8*FPS), 4, True),

            (T_A4_START, T_A5_START, T_A4_START, 6, True),

            (T_A7_START + 350, N_FRAMES - int(1.0 * FPS), T_A7_START + 350, 9, True)

        ]



        text, start_f, end_f, idx, do_fade = "", 0, 0, 0, True

        for s_start, s_end, s_ts, s_idx, s_fade in segments:

            if s_start <= frame < s_end:

                text, start_f, end_f, ts, idx, do_fade = self.dialogue_lines[s_idx], s_start, s_end, s_ts, s_idx, s_fade

                break

                

        if not text or frame < ts: return

        

        revealed = typewriter(frame, ts, len(text), cps=40)

        

        # Fade out synchronized with the scene elements

        a_hud = 1.0

        if do_fade and frame > end_f - 30:

            a_hud = max(0.0, (end_f - frame) / 30.0)

            

        if a_hud > 0:

            t_board = ease_io(frame_window(frame, T_A3_START, 40))

            

            # Room theme: noticeably lighter than walls with soft metallic border
            r_bg = (*COLOR_BG_CARD, 230)
            r_border = (*COLOR_BORDER, 220)
            r_name = (*COLOR_BG_DARK, 255)
            r_name_col = COLOR_TEXT_PRIMARY

            # Grid theme:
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

                int(lerp(r_name_col[2], g_name_col[2], t_board))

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



    def _sync_frame_state(self, frame):
        self._synced_frame = frame
        dt = 1.0 / FPS

        T_INTRO_HAND_DOWN = int(6.0 * FPS)

        # Update expression first so procedural idle animation evaluates current frame's intent
        if frame < T_INTRO_HAND_DOWN:
            self.scientist.set_expression(Expression.HAPPY)
        elif T_THINKING_START <= frame < T_A2_START:
            self.scientist.set_expression(Expression.THINKING)
        else:
            self.scientist.set_expression(Expression.NEUTRAL)

        self.scientist.animate_idle(frame * dt)

        # Slide character in
        t_in = min(1.0, frame / (1.5 * FPS))
        self.scientist.x = ORIGIN[0] - 1600 + 950 * (1.0 - (1.0 - t_in) ** 3)

        # Seamless Pointing Animation (blends directly from canonical idle pose with zero snap)
        if frame < T_A2_START:
            T_INTRO_DIALOGUE_2 = int(22.5 * FPS)
            point_t = 0.0
            if frame < T_INTRO_HAND_DOWN:
                point_t = 1.0
            elif frame < T_INTRO_HAND_DOWN + int(1.0 * FPS):
                point_t = 1.0 - ((frame - T_INTRO_HAND_DOWN) / float(1.0 * FPS))
            elif frame >= T_INTRO_DIALOGUE_2 and frame < T_INTRO_DIALOGUE_2 + int(1.0 * FPS):
                point_t = (frame - T_INTRO_DIALOGUE_2) / float(1.0 * FPS)
            elif frame >= T_INTRO_DIALOGUE_2 + int(1.0 * FPS):
                point_t = 1.0

            if self.scientist.expression != Expression.THINKING:
                self.scientist.point_at(angles=(-30.0, -40.0), arm="right", weight=ease_io(point_t))
            else:
                self.scientist.stop_pointing(immediate=True)
        else:
            self.scientist.stop_pointing(immediate=True)

        self.scientist.update(dt)

    def update(self, frame):
        self._sync_frame_state(frame)

    def draw(self, frame):
        if getattr(self, "_synced_frame", None) != frame:
            self._sync_frame_state(frame)

        self.screen.fill(BG)

        

        # Camera Math (Anim 3 transition zoom into board)
        cam_zoom = 1.0
        cam_x, cam_y = self.pixel_cx, self.pixel_cy
        t_board_zoom = ease_io(frame_window(frame, T_A3_START, 40))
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

        def blit_scaled(surf, pos, alpha=1.0):
            x, y = pos
            cx, cy = x + surf.get_width() // 2, y + surf.get_height() // 2
            ncx, ncy = t_pt(cx, cy)
            draw_scaled_surface(self.screen.canvas, surf, ncx, ncy, cam_zoom, alpha=alpha)

        def draw_text_scaled(text, pos, font, color=(255, 255, 255), alpha=255):
            ncx, ncy = t_pt(pos[0], pos[1])
            f_size = max(4, int(round(68 * self.scale * cam_zoom)))
            self.screen.draw_text(
                text,
                (ncx, ncy),
                font="Inter_24pt-Bold.ttf",
                size=f_size,
                color=color,
                alpha=alpha / 255.0,
                anchor="center"
            )

        # ----------------------------------------------------
        # LAYER 1: The Math Grid (appears fully after zoom)
        # ----------------------------------------------------
        self.grid.draw(self.screen, frame)
        
        # ----------------------------------------------------
        # LAYER 2: The Physical Classroom (fades out as we zoom)
        # ----------------------------------------------------
        classroom_alpha = int(255 * (1.0 - t_board_zoom))
        if classroom_alpha > 0:
            self.screen.save_layer_alpha(alpha=classroom_alpha)
            if cam_zoom > 1.0:
                self.screen.canvas.save()
                self.screen.canvas.translate(self.pixel_cx, self.pixel_cy)
                self.screen.canvas.scale(cam_zoom, cam_zoom)
                self.screen.canvas.translate(-cam_x, -cam_y)

            draw_room_bg(self, self.screen, self.pixel_w, self.pixel_h, warm_tint=0.0)
            self.assets.draw_blackboard(self.bx, self.by, self.bw, self.bh, alpha=255, frame_color=(70, 48, 28), board_color=(28, 52, 40), surface=self.screen, camera=False)
            self.scientist.draw(self.screen, getattr(self, 'camera', None))

            if cam_zoom > 1.0:
                self.screen.canvas.restore()
            self.screen.restore()

                

            # Draw Speech Bubble during Thinking phase

            if T_THINKING_START <= frame <= T_A2_START:

                sc = self.scale

                hx, hy = self.scientist.body_parts["head"].pos

                if getattr(self, 'camera', None): hx, hy = self.camera.transform(int(hx), int(hy))

                bx = hx + int(160 * sc)

                by = hy - int(195 * sc)

                

                self.ui.draw_dynamic_speech_bubble(

                    "Is that enough?", frame,

                    T_THINKING_START, T_A2_START,

                    sc, (bx, by),

                    bg_color=C_BUBBLE_LIGHT, border_color=C_BUBBLE_BORDER, text_color=C_BUBBLE_TEXT,

                    font_name="Inter_24pt-Bold.ttf", font_size=34,

                    tail_side="left", pad_x=34, pad_y=22, corner_radius=20

                )



        # ----------------------------------------------------

        # Anim 1 & 2: Helper for board numbers

        # ----------------------------------------------------

        def get_number_pos(num):

            spacing_x = 150 * self.scale

            spacing_y = 160 * self.scale

            

            if -3 <= num <= 3:

                row = 1

                col = num

            elif num >= 4:

                row = 2

                col = num - 6.5

            else:

                row = 0

                col = num + 6.5

                

            x = self.board_cx + col * spacing_x

            return x, self.board_cy + (row - 1) * spacing_y



        # ----------------------------------------------------

        # Anim 1: The Images on the Blackboard

        # ----------------------------------------------------

        if frame < T_A3_START + 60:

            a_imgs = fade(frame, 0, 30, T_A1_NODES, 30)

            if a_imgs > 0:

                img_y = self.board_cy - self.img_days.get_height() // 2 - 20 * self.scale

                space = 340 * self.scale

                # Days

                if frame >= T_A1_IMG1:

                    a = fade(frame, T_A1_IMG1, 30) * a_imgs

                    if a > 0:
                        blit_scaled(self.img_days, (self.board_cx - space - self.img_days.get_width()//2, img_y), alpha=a)

                # Livestock
                if frame >= T_A1_IMG2:
                    a = fade(frame, T_A1_IMG2, 30) * a_imgs
                    if a > 0:
                        blit_scaled(self.img_live, (self.board_cx - self.img_live.get_width()//2, img_y), alpha=a)

                # Grain
                if frame >= T_A1_IMG3:
                    a = fade(frame, T_A1_IMG3, 30) * a_imgs
                    if a > 0:
                        blit_scaled(self.img_grain, (self.board_cx + space - self.img_grain.get_width()//2, img_y), alpha=a)

                        

            # Numbers 1 to 9 replacing images

            a_out = fade(frame, 0, 30, T_A3_START, 60) # Fade out in Anim 3 zoom

            if frame >= T_A1_NODES and a_out > 0:

                for i in range(1, 10):

                    t_in = ease_out(frame_window(frame, T_A1_NODES + 10 + i * 20, 20))

                    if t_in > 0:

                        nx, ny = get_number_pos(i)

                        final_alpha = int(255 * t_in * a_out)
                        if final_alpha > 0:
                            draw_text_scaled(str(i), (nx, ny), self.board_font, alpha=final_alpha)

        # ----------------------------------------------------
        # Anim 2: 0 and Negatives
        # ----------------------------------------------------
        if T_A2_START <= frame < T_A3_START + 60:
            a_out = fade(frame, 0, 30, T_A3_START, 60)
            if a_out > 0:
                t_zero = ease_out(frame_window(frame, T_A2_START + 60, 30))
                if t_zero > 0:
                    nx, ny = get_number_pos(0)
                    a_val = int(255 * t_zero * a_out)
                    if a_val > 0:
                        draw_text_scaled("0", (nx, ny), self.board_font, alpha=a_val)

                for i in range(1, 10):
                    t_neg = ease_out(frame_window(frame, T_A2_START + 180 + i*30, 30))
                    if t_neg > 0:
                        nx, ny = get_number_pos(-i)
                        a_val = int(255 * t_neg * a_out)
                        if a_val > 0:
                            draw_text_scaled(f"-{i}", (nx, ny), self.board_font, alpha=a_val)



        # ----------------------------------------------------

        # Anim 3 & 4 Shared: Arithmetic Heading

        # ----------------------------------------------------

        if T_A3_START <= frame < T_A5_START:

            # Heading appears after dissolve completes and stays through Anim 4

            a_head = fade(frame, T_A3_START + 40, 30, T_A5_START-30, 30)

            

            if a_head > 0:
                self.f_arith.x = self.CX - self.f_arith.get_width() // 2
                self.f_arith.y = 65
                self.f_arith.opacity = int(255 * a_head)
                self.f_arith.write(self.screen, frame, T_A3_START + 40, 30)



        # ----------------------------------------------------

        # Anim 3: Arithmetic Grid Visuals

        # ----------------------------------------------------

        if T_A3_START <= frame < T_A4_START:

            a_out = fade(frame, T_A3_START, 0, T_A4_START-30, 30)

            if a_out > 0:

                left_x = self.CX - 580

                base_y = self.CY - 170

                spacing_y = 150

                

                # Addition
                t_add = ease_out(frame_window(frame, T_A3_START + 80, 30))
                if t_add > 0:
                    self.tex_add.opacity = int(255 * a_out)
                    self.tex_add.x, self.tex_add.y = int(left_x), int(base_y)
                    self.tex_add.write(self.screen, frame, T_A3_START + 80, 30)

                # Subtraction
                t_sub = ease_out(frame_window(frame, T_A3_START + 140, 60))
                if t_sub > 0:
                    self.tex_sub.opacity = int(255 * a_out)
                    self.tex_sub.x, self.tex_sub.y = int(left_x), int(base_y + spacing_y)
                    self.tex_sub.write(self.screen, frame, T_A3_START + 140, 60)

                # Multiplication
                t_mul = ease_out(frame_window(frame, T_A3_START + 230, 70))
                if t_mul > 0:
                    self.tex_mul.opacity = int(255 * a_out)
                    self.tex_mul.x, self.tex_mul.y = int(left_x), int(base_y + 2 * spacing_y)
                    self.tex_mul.write(self.screen, frame, T_A3_START + 230, 70)

                # Multiplication Expansion (Line below)
                t_mul_exp = ease_out(frame_window(frame, T_A3_START + 315, 45))
                if t_mul_exp > 0:
                    self.tex_mul_exp.opacity = int(255 * a_out)
                    self.tex_mul_exp.x = int(left_x + 391.0)
                    self.tex_mul_exp.y = int(base_y + 2 * spacing_y + 118.0)
                    self.tex_mul_exp.write(self.screen, frame, T_A3_START + 315, 45)

        # ----------------------------------------------------
        # Anim 4: Order of Operations
        # ----------------------------------------------------
        if T_A4_START <= frame < T_A5_START:
            a_eq = fade(frame, T_A4_START, 30, T_A5_START-30, 30)
            if a_eq > 0:
                t_simplify_out = ease_in(frame_window(frame, T_A4_START + 360, 20))
                t_simplify_in = ease_out(frame_window(frame, T_A4_START + 380, 20))

                with self.logical_canvas():
                    if t_simplify_out < 1.0:
                        tex_eq = self.tex_eq
                        t_reveal = ease_out(frame_window(frame, T_A4_START + 10, 45))
                        tex_eq.opacity = int(255 * (1.0 - t_simplify_out) * a_eq)
                        ex = int(self.CX - tex_eq.get_width()//2)
                        ey = int(self.CY - tex_eq.get_height()//2 - 30)
                        tex_eq.x, tex_eq.y = ex, ey
                        tex_eq.write(self.screen, frame, T_A4_START + 10, 45)

                        # Sequential Order of Operations Highlight Boxes:
                        # 1. Red box around "3 + 4" (Wrong order)
                        t_red_in = ease_out(frame_window(frame, T_A4_START + 70, 25))
                        t_red_out = ease_in(frame_window(frame, T_A4_START + 160, 20))
                        a_red_box = (1.0 - t_red_out) * t_red_in * (1.0 - t_simplify_out) * a_eq

                        # 2. Green box around "4 \times 2" (Right order)
                        t_green_in = ease_out(frame_window(frame, T_A4_START + 190, 25))
                        a_green_box = t_green_in * (1.0 - t_simplify_out) * a_eq

                        # Precomputed Indices in "$3 + 4 \times 2$"
                        b_red = self.b_red
                        b_green = self.b_green

                        # Red Box (Wrong: 3 + 4)
                        if b_red and a_red_box > 0.005:
                            pad_red = 26 * t_red_in
                            red_base_w = b_red[2] * tex_eq.scale
                            red_base_h = tex_eq.get_height()
                            red_cx = ex + b_red[0] * tex_eq.scale + red_base_w / 2
                            red_cy = ey + tex_eq.get_height() / 2

                            red_w = red_base_w * t_red_in + pad_red * 2
                            red_h = red_base_h * t_red_in + pad_red * 2
                            red_x = red_cx - red_w / 2
                            red_y = red_cy - red_h / 2

                            with self.screen.save_layer_alpha(int(255 * a_red_box)):
                                self.screen.draw_rect(
                                    (red_x, red_y, red_w, red_h),
                                    fill=(*COLOR_ALERT, 60),
                                    stroke=COLOR_ALERT,
                                    width=4.0,
                                    border_radius=14.0
                                )

                        # Green Box (Right: 4 \times 2)
                        if b_green and a_green_box > 0.005:
                            pad_green = 26 * t_green_in
                            green_base_w = b_green[2] * tex_eq.scale
                            green_base_h = tex_eq.get_height()
                            green_cx = ex + b_green[0] * tex_eq.scale + green_base_w / 2
                            green_cy = ey + tex_eq.get_height() / 2

                            green_w = green_base_w * t_green_in + pad_green * 2
                            green_h = green_base_h * t_green_in + pad_green * 2
                            green_x = green_cx - green_w / 2
                            green_y = green_cy - green_h / 2

                            with self.screen.save_layer_alpha(int(255 * a_green_box)):
                                self.screen.draw_rect(
                                    (green_x, green_y, green_w, green_h),
                                    fill=(*COLOR_SUCCESS, 60),
                                    stroke=COLOR_SUCCESS,
                                    width=4.0,
                                    border_radius=14.0
                                )

                    if t_simplify_in > 0:
                        t_final_out = ease_out(frame_window(frame, T_A4_START + 630, 20))
                        t_final_in = ease_out(frame_window(frame, T_A4_START + 635, 20))

                        if t_final_out < 1.0:
                            tex_simp = self.tex_simp
                            tex_simp.opacity = int(255 * (1.0 - t_final_out) * a_eq)
                            s_x = int(self.CX - tex_simp.get_width()//2)
                            s_y = int(self.CY - tex_simp.get_height()//2 - 30)
                            tex_simp.x, tex_simp.y = s_x, s_y
                            tex_simp.write(self.screen, frame, T_A4_START + 380, 20)

                            t_simp_box = ease_out(frame_window(frame, T_A4_START + 420, 30))
                            if t_simp_box > 0:
                                pad = 26 * t_simp_box
                                box_w = tex_simp.get_width() * t_simp_box + pad * 2
                                box_h = tex_simp.get_height() * t_simp_box + pad * 2
                                box_x = s_x + tex_simp.get_width()/2 - box_w/2
                                box_y = s_y + tex_simp.get_height()/2 - box_h/2
                                simp_box_a = (1.0 - t_final_out) * t_simplify_in * a_eq
                                if simp_box_a > 0.005:
                                    with self.screen.save_layer_alpha(int(255 * simp_box_a)):
                                        self.screen.draw_rect(
                                            (box_x, box_y, box_w, box_h),
                                            fill=(*COLOR_SUCCESS, 60),
                                            stroke=COLOR_SUCCESS,
                                            width=4.0,
                                            border_radius=14.0
                                        )

                        if t_final_in > 0:
                            tex_fin = self.tex_fin
                            tex_fin.opacity = int(255 * t_final_in * a_eq)
                            f_x = int(self.CX - tex_fin.get_width()//2)
                            f_y = int(self.CY - tex_fin.get_height()//2 - 30)
                            tex_fin.x, tex_fin.y = f_x, f_y
                            tex_fin.write(self.screen, frame, T_A4_START + 635, 20)

        # ----------------------------------------------------

        # Anim 5, 6, 7 Shared: Number Theory Heading

        # ----------------------------------------------------

        if frame >= T_A5_START:

            a_head_nt = fade(frame, T_A5_START, 30, N_FRAMES - 30, 30)

            if a_head_nt > 0:
                self.f_num_theory.x = self.CX - self.f_num_theory.get_width() // 2
                self.f_num_theory.y = 65
                self.f_num_theory.opacity = int(255 * a_head_nt)
                self.f_num_theory.write(self.screen, frame, T_A5_START, 30)



        # ----------------------------------------------------

        # Anim 5: Measuring vs Pure Numbers

        # ----------------------------------------------------

        if T_A5_START <= frame < T_A6_START:

            a_anim5 = fade(frame, T_A5_START, 30, T_A6_START-30, 30)

            if a_anim5 > 0:

                # Tape and Weight on left

                t_imgs = ease_out(frame_window(frame, T_A5_START + 30, 30))

                if t_imgs > 0:

                    left_cx = int(round((self.CX - 520) * self.scale))
                    tape_cy = int(round((self.CY - 136) * self.scale))
                    weight_cy = int(round((self.CY + 232) * self.scale))

                    rect_tape = self.img_tape.get_rect(center=(left_cx, tape_cy))
                    rect_weight = self.img_weight.get_rect(center=(left_cx, weight_cy))

                    self.screen.blit(self.img_tape, rect_tape.topleft, alpha=t_imgs * a_anim5)
                    self.screen.blit(self.img_weight, rect_weight.topleft, alpha=t_imgs * a_anim5)

                    

                    # Red cross

                    t_cross = ease_out(frame_window(frame, T_A5_START + 90, 20))
                    if t_cross > 0:
                        cw = 120 * self.scale * t_cross
                        cross_w = max(1, int(15 * self.scale))
                        self.screen.draw_line((left_cx - cw, rect_tape.centery - cw), (left_cx + cw, rect_tape.centery + cw), color=COLOR_ALERT, width=cross_w, alpha=a_anim5)
                        self.screen.draw_line((left_cx + cw, rect_tape.centery - cw), (left_cx - cw, rect_tape.centery + cw), color=COLOR_ALERT, width=cross_w, alpha=a_anim5)
                        self.screen.draw_line((left_cx - cw, rect_weight.centery - cw), (left_cx + cw, rect_weight.centery + cw), color=COLOR_ALERT, width=cross_w, alpha=a_anim5)
                        self.screen.draw_line((left_cx + cw, rect_weight.centery - cw), (left_cx - cw, rect_weight.centery + cw), color=COLOR_ALERT, width=cross_w, alpha=a_anim5)

                

                # Checklist on right

                self.ui.draw_dynamic_checklist(

                    ["Integers", "Divisibility", "Prime Numbers", "Modular Arithmetic"],

                    frame=frame,

                    start_frame=T_A5_START + 120,

                    end_frame=T_A6_START - 30,

                    scale=self.scale,

                    pos=(1120, 340),

                    box_w=620,

                    gap=45,

                    glow_intensity=110,

                    color=COLOR_SUCCESS

                )



        # ----------------------------------------------------

        # Anim 6: Prime Numbers Definition

        # ----------------------------------------------------

        if T_A6_START <= frame < T_A7_START:

            a_anim6 = fade(frame, T_A6_START, 30, T_A7_START-30, 30)

            if a_anim6 > 0:
                # Definition line 1: Title + Text
                tex_title = self.tex_title
                tex_l1 = self.tex_l1
                
                gap1 = 20
                w1 = tex_title.get_width() + gap1 + tex_l1.get_width()
                sx1 = int(self.CX - w1//2)
                sy1 = int(self.CY - 130)
                
                tex_title.opacity = int(255 * a_anim6)
                tex_title.x, tex_title.y = sx1, sy1
                tex_title.write(self.screen, frame, T_A6_START + 20, 30)
                
                tex_l1.opacity = int(255 * a_anim6)
                # Aligned from the bottom/baseline mathematically with "Prime Numbers:"
                tex_l1.x = sx1 + tex_title.get_width() + gap1
                tex_l1.y = sy1 + (tex_title.get_baseline() - tex_l1.get_baseline())
                tex_l1.write(self.screen, frame, T_A6_START + 50, 40)

                # Definition line 2
                tex_l2 = self.tex_l2
                tex_l2.opacity = int(255 * a_anim6)
                tex_l2.x, tex_l2.y = int(self.CX - tex_l2.get_width()//2), int(self.CY - 28)
                tex_l2.write(self.screen, frame, T_A6_START + 90, 50)

                # Examples
                tex_ex = self.tex_ex
                tex_ex.opacity = int(255 * a_anim6)
                tex_ex.x, tex_ex.y = int(self.CX - tex_ex.get_width()//2), int(self.CY + 90)
                tex_ex.write(self.screen, frame, T_A6_START + 140, 90)

        # ----------------------------------------------------
        # Anim 7: Cryptography 
        # ----------------------------------------------------
        if frame >= T_A7_START:
            a_anim7 = fade(frame, T_A7_START, 30, N_FRAMES - 30, 30)
            if a_anim7 > 0:
                t_eq1 = ease_out(frame_window(frame, T_A7_START + 60, 30))
                if t_eq1 > 0:
                    left_cx = self.CX - 420
                    row0_y = self.CY - 180
                    row1_y = row0_y + 152
                    row2_y = row0_y + 268

                    tex_eq1 = self.tex_eq1
                    tex_eq1.opacity = int(255 * a_anim7)
                    tex_eq1.x, tex_eq1.y = int(left_cx - tex_eq1.get_width()//2), int(row0_y)
                    tex_eq1.write(self.screen, frame, T_A7_START + 60, 30)

                    tex_lbl1 = self.tex_lbl1
                    tex_lbl1.opacity = int(255 * a_anim7)
                    tex_lbl1.x, tex_lbl1.y = int(left_cx - tex_lbl1.get_width()//2), int(row1_y)
                    tex_lbl1.write(self.screen, frame, T_A7_START + 60, 30)

                    tex_ex1 = self.tex_ex1
                    tex_ex1.opacity = int(255 * a_anim7)
                    tex_ex1.x, tex_ex1.y = int(left_cx - tex_ex1.get_width()//2), int(row2_y)
                    tex_ex1.write(self.screen, frame, T_A7_START + 120, 30)

                t_eq2 = ease_out(frame_window(frame, T_A7_START + 240, 30))
                if t_eq2 > 0:
                    right_cx = self.CX + 420
                    row0_y = self.CY - 180
                    row1_y = row0_y + 152
                    row2_y = row0_y + 268

                    tex_eq2 = self.tex_eq2
                    tex_eq2.opacity = int(255 * a_anim7)
                    tex_eq2.x, tex_eq2.y = int(right_cx - tex_eq2.get_width()//2), int(row0_y)
                    tex_eq2.write(self.screen, frame, T_A7_START + 240, 30)

                    tex_lbl2 = self.tex_lbl2
                    tex_lbl2.opacity = int(255 * a_anim7)
                    tex_lbl2.x, tex_lbl2.y = int(right_cx - tex_lbl2.get_width()//2), int(row1_y)
                    tex_lbl2.write(self.screen, frame, T_A7_START + 240, 30)

                    tex_ex2 = self.tex_ex2
                    tex_ex2.opacity = int(255 * a_anim7)
                    tex_ex2.x, tex_ex2.y = int(right_cx - tex_ex2.get_width()//2), int(row2_y)
                    tex_ex2.write(self.screen, frame, T_A7_START + 300, 30)



        # Draw HUD over everything

        self._draw_dialogue(frame)



if __name__ == "__main__":
    NumbersHistoryScene.run()

