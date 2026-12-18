"""Gridnum All of Maths — Scene 7: Infinite Subdivision, Limits & Fractal Convergence."""

import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

from clients.gridnum._brand.palette import (
    COLOR_ACCENT_EMERALD,
    COLOR_BG_DARK,
    COLOR_BG_SURFACE,
    COLOR_BG_VOID,
    COLOR_BORDER,
    COLOR_BORDER_HOT,
    COLOR_CYAN_GLOW,
    COLOR_NEON_BLUE,
    COLOR_TEXT_HERO,
    COLOR_TEXT_PRIMARY,
)
from clients.gridnum.videos.all_of_maths._common import (
    clamp01,
    ease_io,
    ease_out,
    fade,
    frame_window,
    lerp,
    typewriter,
)
from engine import GameScene
from engine.assets import AssetRenderer
from engine.environment import MathGridBackground
from engine.graphs import LineGraph, NetworkTree, RiemannArea
from engine.typesetting import Formula
from engine.ui import UIRenderer

LOGICAL_W = 1920
LOGICAL_H = 1080
FPS = 30
DURATION = 75.0
N_FRAMES = int(DURATION * FPS)

# -- Timings --
T_FADE_IN = 0
T_A1_TEXT_IN = int(1.0 * FPS)
T_LINE_DRAW = int(1.5 * FPS)
T_INT_START = int(7.0 * FPS)
T_LINE_BREAK = int(19.0 * FPS)
T_DOTS_CLEAR = int(38.0 * FPS)
T_A2_TREE_IN = int(38.5 * FPS)
T_A2_FORMULA_IN = int(44.5 * FPS)
T_HUD_IN = int(47.5 * FPS)
T_END = int(75.0 * FPS)

BG = COLOR_BG_DARK
BG_GRID = COLOR_BORDER
C_CYAN = COLOR_CYAN_GLOW
C_GREEN = COLOR_ACCENT_EMERALD
C_MONITOR = COLOR_TEXT_PRIMARY
C_SCREEN = COLOR_BG_VOID


def calc_func(x: float) -> float:
    """Evaluate benchmark curve for subdivision Riemann approximation."""
    return 0.15 * (x ** 2) + 0.5 * math.sin(x * 1.2) + 0.5


class InfinityLimitsScene(GameScene):

    def setup(self):
        self.add_sound("drone_mystery.wav", start_frame=0, gain_db=-2.0)
        self.add_sound("typing_data.wav", start_frame=T_A1_TEXT_IN, gain_db=0.0)
        self.add_sound("whoosh_1.wav", start_frame=T_LINE_DRAW, gain_db=-1.0)
        self.add_sound("whoosh_1.wav", start_frame=T_INT_START, gain_db=-1.0)
        self.add_sound("whoosh_1.wav", start_frame=T_LINE_BREAK, gain_db=-1.0)
        self.add_sound("ding.wav", start_frame=T_DOTS_CLEAR, gain_db=0.0)
        self.add_sound("cluster_points.wav", start_frame=T_A2_TREE_IN, gain_db=0.0)
        self.add_sound("typing_data.wav", start_frame=T_A2_FORMULA_IN, gain_db=0.0)
        self.add_sound("dialogue_box.wav", start_frame=T_HUD_IN, gain_db=0.0)

        self.scene_length = N_FRAMES

        self.ui = UIRenderer(self)
        self.assets = AssetRenderer(self)

        self.grid = MathGridBackground(
            width=self.pixel_w, height=self.pixel_h, bg_color=BG, line_color=BG_GRID,
            cell_size=60, major_every=4, minor_opacity=0.08, major_opacity=0.20,
            scale=self.scale, vignette=False, spotlight=False
        )

        # Line Graph (Label styling identical to scene_5.py)
        self.line_graph = LineGraph(
            x=0, y=-10,
            width=820, height=520,
            series=[{
                "func": calc_func,
                "color": C_CYAN,
                "name": "Main Curve",
                "fill": False,
                "line_width": 4.0
            }],
            x_min=0, x_max=4, y_min=0, y_max=4,
            xticks=[0, 1, 2, 3, 4],
            yticks=[0, 1, 2, 3, 4],
            show_formula=False,
            x_label="Time", y_label="Distance", show_labels=True, exclude_negative=True,
            label_font_size=46,
            tick_font_size=34,
            label_offset=(40, 45),
            axis_width=2.5,
            axis_extend_negative=16
        )

        # Riemann Area (Seamless transition to continuous definite integral as in scene_5.py)
        self.riemann = RiemannArea(
            func=calc_func,
            a=0, b=4,
            n=4, evaluation='left',
            x=0, y=-10,
            width=820, height=520,
            x_min=0, x_max=4, y_min=0, y_max=4,
            color=COLOR_CYAN_GLOW,
            fill_opacity=140,
            outline_color=COLOR_TEXT_HERO,
            outline_width=1.5,
            show_x_axis=False, show_y_axis=False, show_tick_labels=False,
            origin_dot=False, show_arrows=False,
            exclude_negative=True
        )

        # Combinatorics Tree (decreased in size for compact, elegant framing)
        self.tree = NetworkTree.from_n_ary_tree(
            branches_per_level=[3, 3, 3],
            x=-401, y=-50, width=620, height=400,
            node_radius=7.5, edge_width=1.8, node_color=COLOR_CYAN_GLOW,
            edge_color=COLOR_NEON_BLUE, directed_edges=False,
            glowing_nodes=True
        )
        self.tree.progress = 0.0

        # Formulas
        setup = r"\usepackage{amsmath} \usepackage{amssymb}"
        self.f_perm = Formula(r"P(n, r) = \frac{n!}{(n - r)!}", font_size=52, color=COLOR_TEXT_PRIMARY, setup=setup)
        self.f_title1 = Formula(r"\textbf{Discrete Mathematics}", font_size=72, color=COLOR_TEXT_HERO, setup=setup)
        self.f_title2 = Formula(r"\textbf{Combinatorics}", font_size=72, color=COLOR_TEXT_HERO, setup=setup)

        self.binary_font = self.get_font("JetBrainsMono-Medium.ttf", 20)

    def update(self, frame):
        pass

    def draw(self, frame):
        self.screen.fill(BG)
        self.grid.draw(self.screen, frame)

        # Lock camera to origin with canonical resolution scaling
        self.camera.x = 0
        self.camera.y = 0
        self.camera.zoom = self.scale

        # ── ANIMATION 1: The Continuous vs Discrete ──
        if frame < T_DOTS_CLEAR:
            a_anim1 = fade(frame, T_FADE_IN, 30, T_DOTS_CLEAR - 30, 30)
            if a_anim1 > 0:
                # Title 1
                t_title1 = fade(frame, T_FADE_IN + 15, 30, T_DOTS_CLEAR - 30, 30)
                if t_title1 > 0:
                    self.f_title1.x = int(self.CX - self.f_title1.get_width() // 2)
                    self.f_title1.y = 65
                    self.f_title1.opacity = int(255 * t_title1)
                    self.f_title1.write(self.screen, frame, T_FADE_IN + 15, 45)

                # Smooth slide to left panel & decrease size
                t_slide = ease_io(frame_window(frame, T_LINE_BREAK, 60))
                gx = lerp(0.0, -340.0, t_slide)
                gw = lerp(820.0, 620.0, t_slide)
                gh = lerp(520.0, 400.0, t_slide)
                gy = -10.0
                self.line_graph.x = gx
                self.line_graph.width = gw
                self.line_graph.height = gh
                self.riemann.x = gx
                self.riemann.width = gw
                self.riemann.height = gh
                self.line_graph.y = gy
                self.riemann.y = gy

                # Draw Pillars (after line graph begins)
                t_pillars = ease_out(frame_window(frame, T_INT_START, 60))
                if t_pillars > 0:
                    T_SPLIT_START = T_INT_START + 60
                    t_n8  = ease_io(frame_window(frame, T_SPLIT_START, 15))
                    t_n16 = ease_io(frame_window(frame, T_SPLIT_START + 30, 15))
                    t_n32 = ease_io(frame_window(frame, T_SPLIT_START + 60, 15))
                    t_n64 = ease_io(frame_window(frame, T_SPLIT_START + 90, 15))
                    t_inf = ease_io(frame_window(frame, T_SPLIT_START + 120, 60))

                    n_val = 4.0 + 4.0 * t_n8 + 8.0 * t_n16 + 16.0 * t_n32 + 32.0 * t_n64
                    if t_inf > 0:
                        n_val += 64.0 * min(1.0, t_inf * 1.5)
                        self.riemann.outline_opacity = int(255 * clamp01(1.0 - t_inf * 1.5))
                        self.riemann.continuous_progress = ease_io(clamp01(t_inf * 1.15))
                    else:
                        self.riemann.outline_opacity = 255
                        self.riemann.continuous_progress = 0.0

                    self.riemann.n = n_val
                    self.riemann.outline_color = COLOR_TEXT_HERO
                    self.riemann.fill_opacity = int(100 + 100 * t_inf)
                    self.riemann.opacity = int(255 * a_anim1 * min(1.0, t_pillars * 1.5))
                    self.riemann.height_progress = t_pillars

                    # Draw Riemann area underneath line graph
                    self.riemann.draw(self.screen, self.camera)

                t_draw = ease_out(frame_window(frame, T_LINE_DRAW, 150))
                self.line_graph.progress = t_draw
                self.line_graph.opacity = int(255 * a_anim1)
                self.line_graph.draw(self.screen, self.camera)

                # Draw Computer Screen on Right
                t_comp = ease_out(frame_window(frame, T_LINE_BREAK + 45, 60))
                if t_comp > 0:
                    alpha = int(255 * t_comp * a_anim1)
                    mx = float(self.pixel_cx + 450.0 * self.scale)
                    my = float(self.pixel_cy + gy * self.scale)

                    inner_rect = self.assets.draw_monitor(
                        x=mx,
                        y=my,
                        w=640,
                        h=400,
                        alpha=alpha,
                        c_monitor=C_MONITOR,
                        c_screen=C_SCREEN,
                        pad=14,
                        pad_bottom=14,
                        stand_h=58,
                        camera=False
                    )

                    # Dynamic binary text grid with perfectly symmetric black padding
                    char_w = self.binary_font.measure("0")[0]
                    char_h = self.binary_font.get_height()

                    # Target symmetric black border on screen (decreased slightly for compact terminal framing)
                    target_pad = 12.0 * self.scale
                    usable_w = inner_rect.width - 2 * target_pad
                    cols = max(10, int(round((usable_w + 1e-3) / char_w)))
                    total_text_w = cols * char_w
                    pad_x = (inner_rect.width - total_text_w) / 2.0

                    # Match vertical padding dynamically to pad_x
                    req_text_h = inner_rect.height - 2 * pad_x
                    best_diff = 999.0
                    best_rows = 11
                    best_sp = 5.0 * self.scale
                    for r in range(8, 16):
                        sp = (req_text_h - r * char_h) / max(1, r - 1)
                        if 1.0 * self.scale <= sp <= 8.0 * self.scale:
                            t_h = (r - 1) * sp + r * char_h
                            p_y = (inner_rect.height - t_h) / 2.0
                            diff = abs(p_y - pad_x)
                            if diff < best_diff:
                                best_diff = diff
                                best_rows = r
                                best_sp = sp

                    row_h = char_h + best_sp
                    total_text_h = (best_rows - 1) * best_sp + best_rows * char_h
                    pad_y = (inner_rect.height - total_text_h) / 2.0

                    rng = random.Random(frame // 5)  # Deterministic binary refresh every 5 frames

                    # Clip to ensure text never bleeds outside inner screen
                    self.screen.canvas.save()
                    self.screen.canvas.clipRect(inner_rect.to_skia())
                    for r in range(best_rows):
                        s = "".join([rng.choice(["0", "1"]) for _ in range(cols)])
                        self.screen.draw_text(
                            text=s,
                            pos=(inner_rect.left + pad_x, inner_rect.top + pad_y + r * row_h),
                            font=self.binary_font,
                            color=C_GREEN,
                            alpha=alpha / 255.0,
                            anchor="topleft"
                        )
                    self.screen.canvas.restore()

        # ── ANIMATION 2: Combinatorics & Tree ──
        if frame >= T_A2_TREE_IN:
            a_anim2 = fade(frame, T_A2_TREE_IN, 30, T_END - 30, 30)
            if a_anim2 > 0:
                self.tree.opacity = int(255 * a_anim2)
                t_tree_draw = ease_io(frame_window(frame, T_A2_TREE_IN, 180))  # 6 seconds to draw the tree
                self.tree.progress = t_tree_draw
                self.tree.draw(self.screen, self.camera)

                # Formula on Right (centered horizontally on the right half)
                t_form = fade(frame, T_A2_FORMULA_IN, 30, T_END - 30, 30)
                if t_form > 0:
                    self.f_perm.opacity = int(255 * t_form)
                    fx = int(self.CX + 390 - self.f_perm.get_width() // 2)
                    fy = int(self.CY - 50 - self.f_perm.get_height() // 2)
                    self.f_perm.x = fx
                    self.f_perm.y = fy
                    self.f_perm.write(self.screen, frame, T_A2_FORMULA_IN, 60)

                # Title 2
                t_title2 = fade(frame, T_A2_TREE_IN, 30, T_END - 30, 30)
                if t_title2 > 0:
                    self.f_title2.x = int(self.CX - self.f_title2.get_width() // 2)
                    self.f_title2.y = 65
                    self.f_title2.opacity = int(255 * t_title2)
                    self.f_title2.write(self.screen, frame, T_A2_TREE_IN, 45)

                # HUD
                if frame >= T_HUD_IN:
                    text = "Combinatorics calculates the exact number of possible outcomes in discrete systems, such as unique passwords or probability events."
                    revealed = typewriter(frame, T_HUD_IN, len(text), cps=40)
                    a_hud = fade(frame, T_HUD_IN, 30, T_END - 30, 30)
                    if a_hud > 0:
                        self.ui.draw_dialogue_hud(
                            text=text,
                            revealed_chars=revealed,
                            frame=frame,
                            scale=self.scale,
                            pos=(260, 870),
                            box_w=1400,
                            name_w=250,
                            speaker="NARRATOR",
                            bg_color=(*COLOR_BG_SURFACE, 230),
                            border_color=(*COLOR_BORDER_HOT, 220),
                            name_bg_color=(*COLOR_BG_DARK, 255),
                            name_color=COLOR_CYAN_GLOW,
                            alpha=a_hud
                        )

        # Fade in/out
        a_fade_in = 1.0 - fade(frame, T_FADE_IN, 30)
        if a_fade_in > 0:
            self.screen.draw_rect(self.screen.get_rect(), color=(0, 0, 0), alpha=a_fade_in)

        a_fade_out = fade(frame, T_END - 30, 30)
        if a_fade_out > 0:
            self.screen.draw_rect(self.screen.get_rect(), color=(0, 0, 0), alpha=a_fade_out)


if __name__ == "__main__":
    InfinityLimitsScene.run()
