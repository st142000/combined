"""Gridnum All of Maths — Scene 9: Probability, Combinatorics & Distributions."""

import math
import os
import random
import sys
from typing import List
import skia

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

from clients.gridnum._brand.palette import (
    COLOR_ACCENT_PINK,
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
    ease_io,
    ease_out,
    fade,
    frame_window,
    lerp,
    typewriter,
)
from engine import GameScene, Rect
from engine.environment import MathGridBackground
from engine.graphs import Histogram, LineGraph
from engine.typesetting import Formula
from engine.ui import UIRenderer

LOGICAL_W = 1920
LOGICAL_H = 1080
FPS = 30
DURATION = 86.0
N_FRAMES = int(DURATION * FPS)

# -- Timings --
T_A1_START = int(0.0 * FPS)
T_A2_START = int(10.0 * FPS)
T_A3_START = int(29.0 * FPS)
T_A4_START = int(48.0 * FPS)
T_A5_START = int(61.0 * FPS)
T_END = int(83.0 * FPS)

BG = COLOR_BG_DARK
BG_GRID = COLOR_BORDER


class FallingDigit:
    def __init__(self, x_init: float, y_init: float, char: str, speed: float, target_bar_index: int, phase: float):
        self.x_init = x_init
        self.y_init = y_init
        self.char = char
        self.speed = speed
        self.target_bar_index = target_bar_index
        self.phase = phase


class ProbabilityDataScene(GameScene):

    def setup(self):
        # Audio schedule (preserved exact sound design)
        self.add_sound("drone_mystery.wav", start_frame=0, gain_db=-2.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A1_START, gain_db=-1.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A2_START, gain_db=-1.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A3_START, gain_db=-1.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A4_START, gain_db=-1.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A5_START, gain_db=-1.0)

        self.duration = DURATION
        self.scene_length = N_FRAMES
        self.ui = UIRenderer(self)

        # Background grid matching physical buffer dimensions
        self.grid = MathGridBackground(
            width=self.pixel_w, height=self.pixel_h,
            bg_color=BG, line_color=BG_GRID,
            cell_size=60, major_every=4,
            minor_opacity=0.08, major_opacity=0.20,
            scale=self.scale, vignette=False, spotlight=False
        )

        # Fonts (unscaled logical size passed to get_font per Master Scaling Matrix)
        self.font_math = self.get_font("FiraCode-Medium.ttf", 36)
        self.font_stat_val = self.get_font("FiraCode-Bold.ttf", 42)
        self.font_stat_label = self.get_font("Inter_24pt-Bold.ttf", 30)

        # ── Animation 1 & 2 (Falling Digits -> Bar Chart) ──
        random.seed(42)
        self.hist_values = [10, 25, 45, 80, 120, 85, 40, 20, 5]
        self.hist_sum = sum(self.hist_values)
        self.hist_bars_count = len(self.hist_values)

        self.digits: List[FallingDigit] = []
        for i, val in enumerate(self.hist_values):
            for _ in range(val):
                x = random.uniform(80 * self.scale, self.pixel_w - 80 * self.scale)
                y = random.uniform(-self.pixel_h, self.pixel_h)
                char = str(random.randint(0, 9))
                speed = random.uniform(8, 16) * self.scale
                phase = random.uniform(0, 100)
                self.digits.append(FallingDigit(x, y, char, speed, i, phase))

        # Precompiled Headings & Formulas (zero runtime Typst compilation lag)
        setup = r"\usepackage{amsmath} \usepackage{amssymb}"
        self.f_stats_title = Formula(r"\textbf{Statistics}", font_size=72, color=COLOR_TEXT_HERO, setup=setup)
        self.f_prob_title = Formula(r"\textbf{Probability}", font_size=72, color=COLOR_TEXT_HERO, setup=setup)
        self.tex_0 = Formula(r"0\ \text{(Impossible)}", font_size=46, color=COLOR_TEXT_PRIMARY, setup=setup)
        self.tex_1 = Formula(r"1\ \text{(Certain)}", font_size=46, color=COLOR_TEXT_PRIMARY, setup=setup)
        self.tex_p = Formula(r"P(E) = 0.5", font_size=64, color=COLOR_CYAN_GLOW, setup=setup)
        self.tex_dist = Formula(r"\textbf{Normal Distribution}", font_size=60, color=COLOR_ACCENT_PINK, setup=setup)

        # Base Bar Chart Object (offset +27px horizontally for exact screen centering)
        self.bar_chart_hist = Histogram(
            x=self.CX + 27,
            y=self.CY + 40,
            width=1400, height=600,
            values=[0] * self.hist_bars_count,
            bin_start=1.0, bin_width=1.0, x_step=1.0, x_min=0.0,
            bar_color=COLOR_NEON_BLUE, fill_alpha=0.6,
            y_max=200, y_step=40.0, show_values=False, exclude_negative=True,
            tick_length=10, tick_minor_length=5, tick_width=2.5, axis_width=2.5,
            tick_font_size=32, axis_extend_negative=16
        )

        # ── Animation 4 & 5 (Random Experiment & Distributions) ──
        n = 20
        p = 0.5
        bin_vals = []
        for k in range(n + 1):
            comb = math.factorial(n) / (math.factorial(k) * math.factorial(n - k))
            prob = comb * (p ** k) * ((1 - p) ** (n - k))
            bin_vals.append(prob)

        # Offset +26px horizontally for exact screen center alignment
        self.bar_chart_dist = Histogram(
            x=self.CX + 26,
            y=self.CY + 70,
            width=1400, height=500,
            values=bin_vals,
            bin_start=0.0, bin_width=1.0, x_step=5.0,
            bar_color=COLOR_NEON_BLUE, fill_alpha=0.5,
            y_max=max(bin_vals) * 1.1, show_values=False, exclude_negative=True,
            tick_label_decimals=2, y_step=0.05,
            tick_length=10, tick_minor_length=5, tick_width=2.5, axis_width=2.5,
            tick_font_size=32, axis_extend_negative=16
        )

        total_balls = 300
        self.rand_exp_sequence = []
        for i, prob in enumerate(bin_vals):
            count = int(round(prob * total_balls))
            self.rand_exp_sequence.extend([i] * count)
        random.shuffle(self.rand_exp_sequence)

        self.bar_chart_rand = Histogram(
            x=self.CX + 26,
            y=self.CY + 70,
            width=1400, height=500,
            values=[0.0] * (n + 1),
            bin_start=0.0, bin_width=1.0, x_step=5.0,
            bar_color=COLOR_NEON_BLUE, fill_alpha=0.5,
            y_max=max(bin_vals) * 1.1, show_values=False, exclude_negative=True,
            tick_label_decimals=2, y_step=0.05,
            tick_length=10, tick_minor_length=5, tick_width=2.5, axis_width=2.5,
            tick_font_size=32, axis_extend_negative=16
        )

        # Gaussian curve aligned with domain [0, 21] and mean = 10.5 (exact bin center match)
        def gaussian(x):
            mean = 10.5
            std_dev = math.sqrt(n * p * (1 - p))
            return (1.0 / (std_dev * math.sqrt(2 * math.pi))) * math.exp(-0.5 * ((x - mean) / std_dev) ** 2)

        self.line_graph_norm = LineGraph(
            x=self.CX + 26,
            y=self.CY + 70,
            width=1400, height=500,
            x_min=0, x_max=21, y_min=0, y_max=max(bin_vals) * 1.1,
            series=[{"func": gaussian, "color": COLOR_ACCENT_PINK}],
            fill=True, fill_alpha=0.25, line_width=4.0,
            show_x_axis=False, show_y_axis=False, show_tick_labels=False, exclude_negative=True,
            origin_dot=False, axis_extend_negative=16
        )

    def update(self, frame):
        pass

    def draw(self, frame):
        self.screen.fill(BG)
        self.grid.draw(self.screen, frame)

        # ── Headings ──
        if T_A2_START <= frame < T_A3_START:
            a_head = fade(frame, T_A2_START, 30, T_A3_START - 30, 30)
            if a_head > 0:
                self.f_stats_title.opacity = int(255 * a_head)
                self.f_stats_title.x = int(self.CX - self.f_stats_title.get_width() // 2)
                self.f_stats_title.y = 65
                self.f_stats_title.write(self.screen, frame, T_A2_START, 45)

        if frame >= T_A3_START:
            a_head = fade(frame, T_A3_START, 30, T_END - 30, 30)
            if a_head > 0:
                self.f_prob_title.opacity = int(255 * a_head)
                self.f_prob_title.x = int(self.CX - self.f_prob_title.get_width() // 2)
                self.f_prob_title.y = 65
                self.f_prob_title.write(self.screen, frame, T_A3_START, 45)

        # ── Animation 1: Chaos of Data ──
        if frame < T_A2_START + int(4.0 * FPS):
            a_a1 = fade(frame, 0, 30, T_A2_START + 60, 60)
            if a_a1 > 0:
                wrap_h = self.pixel_h + 120 * self.scale
                for d in self.digits:
                    alpha = int(255 * a_a1)

                    if frame < T_A2_START:
                        # Deterministic, multi-process safe fall calculation
                        y_draw = ((d.y_init + d.speed * frame) % wrap_h) - 60 * self.scale
                        x_draw = d.x_init
                    else:
                        # Smooth continuous gather towards exact bar chart column
                        t_gather = ease_io(frame_window(frame, T_A2_START, 60))
                        target_val_x = d.target_bar_index + 1.5 + (math.sin(d.phase) * 0.3)
                        target_val_y = (self.hist_values[d.target_bar_index] * (math.cos(d.phase) * 0.4 + 0.5))
                        tx, ty = self.bar_chart_hist.coords_to_px_float(target_val_x, target_val_y, surface=self.screen)

                        y_snap = ((d.y_init + d.speed * T_A2_START) % wrap_h) - 60 * self.scale
                        x_snap = d.x_init
                        x_draw = lerp(x_snap, tx, t_gather)
                        y_draw = lerp(y_snap, ty, t_gather)
                        alpha = int(255 * a_a1 * (1.0 - ease_out(frame_window(frame, T_A2_START + 30, 40))))

                    if alpha > 5 and 0 <= y_draw <= self.pixel_h:
                        self.screen.draw_text(
                            d.char,
                            (int(x_draw), int(y_draw)),
                            font=self.font_math,
                            color=COLOR_CYAN_GLOW,
                            alpha=(alpha / 255.0) * 0.65,
                            anchor="center"
                        )

        # Dialogue HUD (Title / Intro)
        if T_A1_START <= frame < T_A2_START:
            text = "We live in a world driven by vast, unorganized streams of raw numbers."
            revealed = typewriter(frame, T_A1_START + 30, len(text), cps=20)
            a_hud = fade(frame, T_A1_START + 30, 30, T_A2_START - 30, 30)
            if a_hud > 0:
                self.ui.draw_dialogue_hud(
                    text=text, revealed_chars=revealed, frame=frame, scale=self.scale, 
                    pos=None, box_w=1400, name_w=250, speaker="NARRATOR",
                    bg_color=(*COLOR_BG_SURFACE, 230),
                    border_color=(*COLOR_BORDER_HOT, 220),
                    name_bg_color=(*COLOR_BG_DARK, 255),
                    name_color=COLOR_CYAN_GLOW,
                    alpha=a_hud
                )

        # ── Animation 2: Descriptive Statistics ──
        if T_A2_START <= frame < T_A3_START:
            a_a2 = fade(frame, T_A2_START, 30, T_A3_START - 30, 30)
            if a_a2 > 0:
                t_bars = ease_out(frame_window(frame, T_A2_START + 30, 60))
                t_std_contract = ease_io(frame_window(frame, T_A2_START + 240, 40))
                t_std_expand = ease_io(frame_window(frame, T_A2_START + 320, 60))

                current_values = []
                mean_val = sum([v * (i + 1.5) for i, v in enumerate(self.hist_values)]) / self.hist_sum

                for i, v in enumerate(self.hist_values):
                    dist_to_mean = abs((i + 1.5) - mean_val)
                    contract_v = v * (1.5 if dist_to_mean < 1.5 else 0.2)
                    expand_v = self.hist_sum / self.hist_bars_count

                    val = lerp(v, contract_v, t_std_contract)
                    val = lerp(val, expand_v, t_std_expand)
                    current_values.append(val * t_bars)

                self.bar_chart_hist.values = current_values

                current_sum = sum(current_values)
                if current_sum > 0:
                    dynamic_mean = sum(v * (i + 1.5) for i, v in enumerate(current_values)) / current_sum
                    half_sum = current_sum / 2.0
                    cum = 0
                    dynamic_median = 0
                    for i, v in enumerate(current_values):
                        cum += v
                        if cum >= half_sum:
                            if v > 0:
                                frac = (half_sum - (cum - v)) / v
                                dynamic_median = (i + 1.0) + frac
                            else:
                                dynamic_median = i + 1.0
                            break
                else:
                    dynamic_mean = mean_val
                    dynamic_median = mean_val

                self.bar_chart_hist.opacity = int(255 * a_a2)
                self.bar_chart_hist.draw(self.screen)

                # Top-Right Statistics Box
                t_mean = ease_out(frame_window(frame, T_A2_START + 100, 30))
                t_median = ease_out(frame_window(frame, T_A2_START + 160, 30))

                if t_mean > 0 or t_median > 0:
                    box_w = 450 * self.scale
                    box_h = 150 * self.scale
                    box_x = int(self.pixel_w - box_w - 110 * self.scale)
                    box_y = int(204 * self.scale)

                    card_alpha = a_a2 * max(t_mean, t_median)

                    if card_alpha > 0.005:
                        with self.screen.save_layer_alpha(int(255 * card_alpha)):
                            # Modern rounded card with luminous border (shadow=False avoids dark void burn)
                            self.draw_card(
                                rect=(box_x, box_y, box_w, box_h),
                                bg_color=(*COLOR_BG_DARK, 235),
                                border_color=(*COLOR_BORDER_HOT, 190),
                                border_radius=16 * self.scale,
                                border_width=max(1.5, 1.8 * self.scale),
                                shadow=False,
                                logical=False
                            )

                            # Subtle divider line between rows (fades in as median arrives)
                            sep_y = int(box_y + box_h * 0.5)
                            if t_median > 0:
                                self.screen.draw_line(
                                    COLOR_BORDER,
                                    (int(box_x + 28 * self.scale), sep_y),
                                    (int(box_x + box_w - 28 * self.scale), sep_y),
                                    width=max(1, int(1.0 * self.scale)),
                                    alpha=0.45 * t_median
                                )

                            # Row 1: Mean (closer spacing to divider for tighter typographic harmony)
                            if t_mean > 0:
                                row1_cy = sep_y - 31 * self.scale
                                with self.screen.save_layer_alpha(int(255 * t_mean)):
                                    # Luminous indicator dot
                                    self.screen.draw_circle((*COLOR_ACCENT_PINK, 60), (int(box_x + 36 * self.scale), int(row1_cy)), 10 * self.scale)
                                    self.screen.draw_circle(COLOR_ACCENT_PINK, (int(box_x + 36 * self.scale), int(row1_cy)), 4.5 * self.scale)

                                    # Label
                                    self.screen.draw_text(
                                        "MEAN", (box_x + 58 * self.scale, row1_cy),
                                        font=self.font_stat_label, color=COLOR_TEXT_PRIMARY,
                                        anchor="midleft"
                                    )

                                    # Clean right-aligned value without the pill box
                                    self.screen.draw_text(
                                        f"{dynamic_mean:.2f}",
                                        (box_x + box_w - 34 * self.scale, row1_cy),
                                        font=self.font_stat_val, color=COLOR_ACCENT_PINK,
                                        anchor="midright"
                                    )

                            # Row 2: Median (closer spacing to divider for tighter typographic harmony)
                            if t_median > 0:
                                row2_cy = sep_y + 31 * self.scale
                                with self.screen.save_layer_alpha(int(255 * t_median)):
                                    # Luminous indicator dot
                                    self.screen.draw_circle((*COLOR_CYAN_GLOW, 60), (int(box_x + 36 * self.scale), int(row2_cy)), 10 * self.scale)
                                    self.screen.draw_circle(COLOR_CYAN_GLOW, (int(box_x + 36 * self.scale), int(row2_cy)), 4.5 * self.scale)

                                    # Label
                                    self.screen.draw_text(
                                        "MEDIAN", (box_x + 58 * self.scale, row2_cy),
                                        font=self.font_stat_label, color=COLOR_TEXT_PRIMARY,
                                        anchor="midleft"
                                    )

                                    # Clean right-aligned value without the pill box
                                    self.screen.draw_text(
                                        f"{dynamic_median:.2f}",
                                        (box_x + box_w - 34 * self.scale, row2_cy),
                                        font=self.font_stat_val, color=COLOR_CYAN_GLOW,
                                        anchor="midright"
                                    )

        # ── Animation 3: Probability Slider ──
        if T_A3_START <= frame < T_A4_START:
            a_a3 = fade(frame, T_A3_START, 30, T_A4_START - 30, 30)
            if a_a3 > 0:
                t_slider = ease_out(frame_window(frame, T_A3_START + 20, 40))
                t_ptr = ease_out(frame_window(frame, T_A3_START + 60, 60))

                sw_log = 1200
                sx_log = self.CX - sw_log / 2
                sy_log = self.CY

                sw = sw_log * self.scale
                sx = sx_log * self.scale
                sy = sy_log * self.scale

                with self.screen.save_layer_alpha(int(255 * a_a3)):
                    # Dynamic glowing probability spectrum line (draws on cleanly without any pre-existing track)
                    if t_slider > 0.001:
                        end_x = min(float(sx + sw), float(sx + sw * t_slider))
                        p_start = (float(sx), float(sy))
                        p_end = (float(end_x), float(sy))

                        # Strict bounds clipping: horizontal line strictly contained within [sx, sx + sw]
                        self.screen.canvas.save()
                        self.screen.canvas.clipRect(
                            skia.Rect.MakeLTRB(
                                float(sx),
                                float(sy - 40 * self.scale),
                                float(sx + sw),
                                float(sy + 40 * self.scale)
                            )
                        )

                        # 4-tier luminous vector synthesis (Bloom -> Aura -> Core -> Specular Centerline)
                        self.screen.draw_line((*COLOR_CYAN_GLOW, 35), p_start, p_end, max(4, int(20 * self.scale)), cap="butt")
                        self.screen.draw_line((*COLOR_CYAN_GLOW, 90), p_start, p_end, max(3, int(12 * self.scale)), cap="butt")
                        self.screen.draw_line(COLOR_CYAN_GLOW, p_start, p_end, max(2, int(6 * self.scale)), cap="butt")
                        self.screen.draw_line((255, 255, 255), p_start, p_end, max(1, int(1.8 * self.scale)), alpha=0.9, cap="butt")

                        self.screen.canvas.restore()

                    # Boundary Ticks & Labels (smoothly fade in as the line meets the endpoints)
                    t_tick0 = ease_out(frame_window(frame, T_A3_START + 25, 15))
                    if t_tick0 > 0:
                        with self.screen.save_layer_alpha(int(255 * t_tick0)):
                            self.screen.draw_line(COLOR_BORDER_HOT, (int(sx), int(sy - 20 * self.scale)), (int(sx), int(sy + 20 * self.scale)), max(2, int(4 * self.scale)))
                            self.tex_0.opacity = 255
                            self.tex_0.x = int(sx_log - self.tex_0.get_width() // 2)
                            self.tex_0.y = int(sy_log + 36)
                            self.tex_0.write(self.screen, frame, 0, 1)

                    t_tick1 = ease_out(frame_window(frame, T_A3_START + 55, 15))
                    if t_tick1 > 0:
                        with self.screen.save_layer_alpha(int(255 * t_tick1)):
                            self.screen.draw_line(COLOR_BORDER_HOT, (int(sx + sw), int(sy - 20 * self.scale)), (int(sx + sw), int(sy + 20 * self.scale)), max(2, int(4 * self.scale)))
                            self.tex_1.opacity = 255
                            self.tex_1.x = int(sx_log + sw_log - self.tex_1.get_width() // 2)
                            self.tex_1.y = int(sy_log + 36)
                            self.tex_1.write(self.screen, frame, 0, 1)

                    # Pointer with 4-tier luminous vector synthesis (Bloom -> Aura -> Core -> Pip)
                    if t_ptr > 0:
                        px = sx + sw * (t_ptr * 0.5)
                        px_log = sx_log + sw_log * (t_ptr * 0.5)
                        t_ptr_alpha = min(1.0, t_ptr * 5.0)

                        with self.screen.save_layer_alpha(int(255 * t_ptr_alpha)):
                            self.screen.draw_circle((*COLOR_CYAN_GLOW, 64), (int(px), int(sy)), 26 * self.scale)
                            self.screen.draw_circle((*COLOR_CYAN_GLOW, 153), (int(px), int(sy)), 18 * self.scale)
                            self.screen.draw_circle(COLOR_CYAN_GLOW, (int(px), int(sy)), 12 * self.scale)
                            self.screen.draw_circle((255, 255, 255), (int(px), int(sy)), 5 * self.scale)

                        if t_ptr >= 1.0:
                            self.tex_p.opacity = 255
                            self.tex_p.x = int(px_log - self.tex_p.get_width() // 2)
                            self.tex_p.y = int(sy_log - 120)
                            self.tex_p.write(self.screen, frame, T_A3_START + 120, 40)

                # Dialogue HUD (Probability Explanation)
                text_prob = "Probability measures likelihood: impossibility is 0, certainty is 1, and a coin flip is 0.5."
                revealed_prob = typewriter(frame, T_A3_START + 120, len(text_prob), cps=25)
                a_hud_prob = fade(frame, T_A3_START + 120, 30, T_A4_START - 30, 30)
                if a_hud_prob > 0:
                    self.ui.draw_dialogue_hud(
                        text=text_prob, revealed_chars=revealed_prob, frame=frame, scale=self.scale, 
                        pos=None, box_w=1400, name_w=250, speaker="NARRATOR",
                        bg_color=(*COLOR_BG_SURFACE, 230),
                        border_color=(*COLOR_BORDER_HOT, 220),
                        name_bg_color=(*COLOR_BG_DARK, 255),
                        name_color=COLOR_CYAN_GLOW,
                        alpha=a_hud_prob
                    )

        # ── Animation 4: Random Experiment ──
        if T_A4_START <= frame < T_A5_START:
            a_hist = fade(frame, T_A4_START, 30, T_END - 30, 30)
            if a_hist > 0:
                total_spawns = len(self.rand_exp_sequence)
                tmp_chart = self.bar_chart_rand
                current_values = [0.0] * len(tmp_chart.values)

                # Deterministic simulation of all active and accumulated falling balls
                active_balls = []
                for i in range(total_spawns):
                    bin_index = self.rand_exp_sequence[i]
                    spawn_f = T_A4_START + 30 + (i // 2)
                    fall_dur = 16 + (i * 7) % 10

                    # If ball has completed landing, accumulate into histogram
                    if frame >= spawn_f + fall_dur:
                        current_values[bin_index] += 1.0 / total_spawns
                    elif spawn_f <= frame < spawn_f + fall_dur:
                        # Ball is currently actively falling
                        t = (frame - spawn_f) / fall_dur
                        x_start = (self.pixel_cx + 26.0 * self.scale) + math.sin(i * 1.7) * 90.0 * self.scale
                        y_start = -50.0 * self.scale
                        target_x, target_y = tmp_chart.coords_to_px_float(bin_index + 0.5, 0, surface=self.screen)

                        x = lerp(x_start, target_x, t)
                        y = lerp(y_start, target_y, t ** 2)
                        active_balls.append((int(round(x)), int(round(y))))

                if active_balls:
                    with self.screen.save_layer_alpha(int(255 * a_hist)):
                        for bx, by in active_balls:
                            # Luminous vector particles with cyan bloom
                            self.screen.draw_circle((*COLOR_CYAN_GLOW, 130), (bx, by), 10 * self.scale)
                            self.screen.draw_circle(COLOR_TEXT_HERO, (bx, by), 5 * self.scale)

                self.bar_chart_rand.values = current_values
                self.bar_chart_rand.opacity = int(255 * a_hist)
                self.bar_chart_rand.draw(self.screen)

        # ── Animation 5: Distributions ──
        if frame >= T_A5_START:
            a_hist = fade(frame, T_A4_START, 30, T_END - 30, 30)
            if a_hist > 0:
                t_bin = ease_out(frame_window(frame, T_A5_START + 30, 60))
                final_rand = [0.0] * len(self.bar_chart_dist.values)
                total_spawns = len(self.rand_exp_sequence)

                for bin_idx in self.rand_exp_sequence:
                    final_rand[bin_idx] += 1.0 / total_spawns

                display_vals = [lerp(r, d, t_bin) for r, d in zip(final_rand, self.bar_chart_dist.values)]
                self.bar_chart_dist.values = display_vals

                self.bar_chart_dist.opacity = int(255 * a_hist)
                self.bar_chart_dist.draw(self.screen)

                # Gaussian Curve
                t_curve = ease_io(frame_window(frame, T_A5_START + 90, 90))
                if t_curve > 0:
                    alpha_fade = min(1.0, t_curve * 10.0)
                    self.line_graph_norm.opacity = int(255 * a_hist * alpha_fade)
                    self.line_graph_norm.progress = t_curve
                    self.line_graph_norm.draw(self.screen)

                    self.tex_dist.opacity = int(255 * a_hist * t_curve)
                    self.tex_dist.x = int(self.CX - self.tex_dist.get_width() // 2)
                    self.tex_dist.y = int(self.CY - 300)
                    self.tex_dist.write(self.screen, frame, T_A5_START + 90, 90)

        # ── Fade In & Out ──
        a_fade_in = 1.0 - fade(frame, 0, 30)
        if a_fade_in > 0:
            self.screen.draw_rect(Rect(0, 0, self.pixel_w, self.pixel_h), color=(0, 0, 0, int(255 * a_fade_in)))

        if frame >= T_END:
            end_t = frame_window(frame, T_END, int(3.0 * FPS))
            self.screen.draw_rect(Rect(0, 0, self.pixel_w, self.pixel_h), color=(0, 0, 0, int(255 * ease_out(end_t))))


if __name__ == "__main__":
    ProbabilityDataScene.run()
