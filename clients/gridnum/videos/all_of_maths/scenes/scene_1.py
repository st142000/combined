"""Gridnum All of Maths (Phase 4) — Scene 1: Cosmic Constellation, Causal Timeline & Tally Aperture."""

import math
import os
import sys
import skia

sys.path.insert(
    0,
    os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ),
)

from clients.gridnum._brand.backgrounds import aurora_studio
from clients.gridnum._brand.characters import GRIDNUM_HOST_COMPOSITE
from clients.gridnum._brand.palette import (
    COLOR_BG_CARD,
    COLOR_BG_DARK,
    COLOR_BG_PANEL,
    COLOR_BG_SURFACE,
    COLOR_BG_VOID,
    COLOR_RIM_LIGHT,
    STUDIO_AMBER,
    STUDIO_AXIS,
    STUDIO_CORAL,
    STUDIO_GLACIER,
    STUDIO_INK_DIM,
    STUDIO_INK_HERO,
    STUDIO_INK_PRIMARY,
    STUDIO_IRIS,
    STUDIO_SAGE,
    STUDIO_SAPPHIRE,
    to_skia,
)
from clients.gridnum.videos.all_of_maths.scenes._shared import (
    clamp01,
    draw_luminous_path,
    draw_studio_glow_circle,
    draw_void_backdrop,
    ease_in,
    ease_io,
    ease_out,
    ease_overshoot,
    fade,
    get_video_host_config,
    lerp,
    save_scene_cues,
    sec_window,
    setup_scene_narration,
)
from engine import GameScene, Surface
from engine.audio.speech_sync import SpeechSyncTrack
from engine.camera import Camera3D
from engine.characters import Expression, PuppetCharacter, draw_studio_composited_character
from engine.geometry import Arrow
from engine.geometry.three_d import Torus3D
from engine.geometry.two_d import Circle2D, Rect2D
from engine.graphs import Histogram, LineGraph, Table
from engine.typesetting import Formula
from engine.ui import PANEL_TAXONOMY, UIRenderer, draw_faded_divider


class MiniProjectileAnim:
    """Stateless parabolic launch showing dashed arc, sphere, and velocity components inside 430x310 viewport."""

    def __init__(self, cx: float, cy: float, w: float, h: float, color):
        self.x = cx
        self.y = cy
        self.w = w
        self.h = h
        self.color = color
        self.ball = Circle2D(x=0, y=0, radius=8, color=color, fill=True, fill_opacity=1.0)
        self.f_vx = Formula(r"$v_x$", font_size=28, color=STUDIO_GLACIER)
        self.f_vy = Formula(r"$v_y$", font_size=28, color=STUDIO_SAGE)

    def draw(self, surface: Surface, alpha_norm: float, local_t_sec: float) -> None:
        op = int(255 * clamp01(alpha_norm))
        if op <= 2:
            return
        target_range = self.w * 0.62
        start_x = self.x - target_range * 0.5 - 2.5
        start_y = self.y + self.h * 0.25 - 26.0
        theta = math.radians(65.0)
        g = 500.0
        v0 = math.sqrt(target_range * g / math.sin(2.0 * theta))
        t_ground = 2.0 * (v0 * math.sin(theta)) / g
        period = t_ground + 0.90
        t_cycle = max(0.0, float(local_t_sec)) % period
        if t_cycle < 0.12:
            sim_t = 0.0
        elif t_cycle < 0.12 + t_ground:
            sim_t = t_cycle - 0.12
        else:
            sim_t = t_ground

        pts = []
        steps = max(2, int(t_ground * 60))
        for pt in range(steps + 1):
            tt = pt / 60.0
            px = start_x + (v0 * math.cos(theta)) * tt
            py = start_y - (v0 * math.sin(theta) * tt - 0.5 * g * tt * tt)
            pts.append((px, py))

        line_col = (*self.color[:3], int(op * 0.72))
        for i in range(0, len(pts) - 1, 3):
            p2 = pts[min(i + 1, len(pts) - 1)]
            surface.draw_line(line_col, (int(pts[i][0]), int(pts[i][1])), (int(p2[0]), int(p2[1])), 2)

        curr_x = start_x + (v0 * math.cos(theta)) * sim_t
        curr_y = start_y - (v0 * math.sin(theta) * sim_t - 0.5 * g * sim_t * sim_t)
        vx = v0 * math.cos(theta)
        vy = -(v0 * math.sin(theta) - g * sim_t)

        tip_hx = curr_x + vx * 0.30
        tip_hy = curr_y + vy * 0.16

        def _draw_vec_arrow(x0: float, y0: float, x1: float, y1: float, col_rgb) -> None:
            dx, dy = x1 - x0, y1 - y0
            ln = math.hypot(dx, dy)
            if ln < 2.0:
                return
            ux, uy = dx / ln, dy / ln
            nx, ny = -uy, ux
            head_l, head_w = 9.0, 5.0
            bx, by = x1 - ux * head_l, y1 - uy * head_l
            surface.canvas.drawLine(
                float(x0), float(y0), float(bx), float(by),
                skia.Paint(AntiAlias=True, Color=to_skia(col_rgb, op), StrokeWidth=2.3, StrokeCap=skia.Paint.kRound_Cap),
            )
            ah = skia.Path()
            ah.moveTo(float(x1), float(y1))
            ah.lineTo(float(bx + nx * head_w), float(by + ny * head_w))
            ah.lineTo(float(bx - nx * head_w), float(by - ny * head_w))
            ah.close()
            surface.canvas.drawPath(ah, skia.Paint(AntiAlias=True, Color=to_skia(col_rgb, op), Style=skia.Paint.kFill_Style))

        _draw_vec_arrow(curr_x, curr_y, tip_hx, curr_y, STUDIO_GLACIER)
        _draw_vec_arrow(curr_x, curr_y, curr_x, tip_hy, STUDIO_SAGE)

        surface.draw_circle((*self.color[:3], op), (int(curr_x), int(curr_y)), 8)

        self.f_vx.opacity = op
        vx_mid_x = curr_x + max(24.0, (tip_hx - curr_x) * 0.62)
        self.f_vx.x = vx_mid_x - self.f_vx.get_width() * 0.5
        if vy > 0.0:
            self.f_vx.y = curr_y - self.f_vx.get_height() - 10.0
        else:
            self.f_vx.y = curr_y + 10.0
        self.f_vx.draw(surface, camera=False)

        self.f_vy.opacity = op
        self.f_vy.x = curr_x - self.f_vy.get_width() - 14.0
        self.f_vy.y = (curr_y + tip_hy) * 0.5 - self.f_vy.get_height() * 0.5
        self.f_vy.draw(surface, camera=False)


class MiniArithmeticAnim:
    """Stateless arithmetic cascade rendered inside a 430x310 card viewport."""

    def __init__(self, cx: float, cy: float, color):
        fs = 40
        spacing = 72.0
        self.f1 = Formula(r"$3 + 4 = 7$", font_size=fs, color=STUDIO_INK_PRIMARY)
        self.f2 = Formula(r"$8 - 5 = 3$", font_size=fs, color=STUDIO_INK_PRIMARY)
        self.f3 = Formula(r"$6 \times 3 = 18$", font_size=fs, color=color)
        max_w = max(self.f1.get_width(), self.f2.get_width(), self.f3.get_width())
        sx = cx - max_w * 0.5
        for idx, frm in enumerate((self.f1, self.f2, self.f3)):
            frm.x = sx
            frm.y = cy + (idx - 1) * spacing - frm.get_height() * 0.5

    def draw(self, surface: Surface, progress: float, alpha_norm: float) -> None:
        p = clamp01(progress)
        for idx, frm in enumerate((self.f1, self.f2, self.f3)):
            step_a = clamp01(p * 3.0 - idx) * clamp01(alpha_norm)
            frm.opacity = int(255 * step_a)
            if frm.opacity > 2:
                frm.draw(surface, camera=False)


class MiniAlgebraAnim:
    """Stateless 3-line symbolic equation solve rendered inside a 430x310 card viewport."""

    def __init__(self, cx: float, cy: float, color):
        fs = 36
        spacing = 68.0
        self.rows = [
            (None, Formula(r"$2x + 5$", font_size=fs, color=STUDIO_INK_PRIMARY), Formula(r"$= 13$", font_size=fs, color=STUDIO_INK_PRIMARY)),
            (Formula(r"$\Rightarrow$", font_size=fs, color=STUDIO_GLACIER), Formula(r"$2x$", font_size=fs, color=STUDIO_INK_PRIMARY), Formula(r"$= 8$", font_size=fs, color=STUDIO_INK_PRIMARY)),
            (Formula(r"$\therefore$", font_size=fs, color=color), Formula(r"$x$", font_size=fs, color=color), Formula(r"$= 4$", font_size=fs, color=STUDIO_INK_HERO)),
        ]
        eq_x = cx + 10.0
        sp = 10.0
        for _, lhs, rhs in self.rows:
            rhs.x = eq_x
            lhs.x = eq_x - lhs.get_width() - sp
        sym_x = min(self.rows[1][1].x, self.rows[2][1].x) - 52.0
        for idx, (sym, lhs, rhs) in enumerate(self.rows):
            row_y = cy + (idx - 1) * spacing
            lhs.y = row_y - lhs.get_height() * 0.5
            rhs.y = row_y - rhs.get_height() * 0.5
            if sym is not None:
                sym.x = sym_x - sym.get_width() * 0.5
                sym.y = row_y - sym.get_height() * 0.5

    def draw(self, surface: Surface, progress: float, alpha_norm: float) -> None:
        p = clamp01(progress)
        for idx, (sym, lhs, rhs) in enumerate(self.rows):
            op = int(255 * clamp01(p * 3.0 - idx) * clamp01(alpha_norm))
            if op <= 2:
                continue
            for item in (sym, lhs, rhs):
                if item is not None:
                    item.opacity = op
                    item.draw(surface, camera=False)


class TimelineBranchNode:
    """Elevated documentary SDF card hosting a live stateless MObject viewport + centralized branch name."""

    def __init__(self, world_x: float, branch_lines, color, anim_type: str, scale: float):
        self.x = float(world_x)
        self.branch_lines = list(branch_lines)
        self.color = color
        self.anim_type = anim_type
        self.scale = float(scale)

        self.panel_w = int(470 * scale)
        self.panel_h = int(535 * scale)
        self.anim_w = self.panel_w - int(40 * scale)
        self.anim_h = int(310 * scale)
        self.anim_surf = Surface(max(4, self.anim_w), max(4, self.anim_h))
        self.card_base = None

        ANIM_W, ANIM_H = 430.0, 310.0
        ANIM_CX, ANIM_CY = ANIM_W * 0.5, ANIM_H * 0.5
        self.calc_time = 0.0
        self.cam3d = None
        self.anim_obj2 = None
        self.dot_s = 0.0
        self.pop_s = 0.0

        if anim_type == "arithmetic":
            self.anim_obj = MiniArithmeticAnim(ANIM_CX, ANIM_CY, color)
        elif anim_type == "algebra":
            self.anim_obj = MiniAlgebraAnim(ANIM_CX, ANIM_CY, color)
        elif anim_type == "geometry":
            self.anim_obj = Rect2D(x=ANIM_CX - 86, y=ANIM_CY, width=114, height=114, color=color, stroke_width=5)
            self.anim_obj2 = Circle2D(x=ANIM_CX + 82, y=ANIM_CY, radius=62, color=STUDIO_AMBER, stroke_width=5)
        elif anim_type == "calculus":
            self.anim_obj = LineGraph(
                x=ANIM_CX - 8,
                y=ANIM_CY + 6,
                width=270,
                height=200,
                series=[
                    {
                        "func": lambda x: math.sin(x - self.calc_time * 2.1) + 1.5 if x <= 6.6 else float("nan"),
                        "color": color,
                        "name": "",
                        "fill": True,
                        "fill_colors": [color, color],
                        "fill_alpha": 0.30,
                    }
                ],
                x_min=0,
                x_max=7.0,
                y_min=0,
                y_max=3.5,
                x_step=2.0,
                y_step=1.0,
                xticks=[2, 4, 6],
                yticks=[1, 2, 3],
                exclude_negative=True,
                scale=1.0,
                axis_width=4.6,
                axis_color=STUDIO_AXIS,
                line_width=4.6,
                arrow_size=14,
                tick_length=8.0,
                tick_width=3.0,
                tick_font_size=26,
                tick_label_offset=16,
                axis_extend_negative=16,
            )
            self.anim_obj.show_axes = True
        elif anim_type == "logic":
            self.anim_obj = Table(
                x=ANIM_CX,
                y=ANIM_CY,
                headers=["P", "Q", "P => Q"],
                rows=[["T", "T", "T"], ["T", "F", "F"], ["F", "T", "T"], ["F", "F", "T"]],
                col_widths=[96, 96, 152],
                row_height=52,
                header_row_height=56,
                cell_padding_x=18,
                cell_padding_y=12,
                heading_col_pad=0,
                header_colors=[COLOR_BG_SURFACE, COLOR_BG_CARD, COLOR_BG_SURFACE],
                alt_row_color=COLOR_BG_CARD,
                row_color=COLOR_BG_PANEL,
                border_color=COLOR_RIM_LIGHT,
                border_width=1.5,
                corner_radius=14.0,
                show_vertical_lines=True,
                vertical_line_alpha=35,
                font_size=26,
                header_font_size=26,
                cell_font_size=26,
                header_font_name="Inter_24pt-Bold.ttf",
                cell_font_name="Inter_24pt-Bold.ttf",
                bold_cells=True,
                bool_pill=False,
                use_math=True,
                bool_tint=True,
                true_color=STUDIO_SAGE,
                false_color=STUDIO_CORAL,
                header_text_color=STUDIO_INK_HERO,
                scale=1.0,
            )
            self.anim_obj.opacity = 255
            self.anim_obj.progress = 0.0
        elif anim_type == "probability":
            self.anim_obj = Histogram(
                values=[1, 3, 6, 8, 6, 3, 1],
                x=ANIM_CX - 6,
                y=ANIM_CY + 6,
                width=270,
                height=200,
                bar_color=color,
                fill_alpha=0.72,
                bin_start=0.0,
                bin_width=1.0,
                x_step=2.0,
                x_min=0.0,
                x_max=7.0,
                xticks=[2, 4, 6],
                yticks=[5, 10],
                y_max=10.0,
                y_step=5.0,
                show_values=False,
                show_y_grid=False,
                exclude_negative=True,
                tick_label_decimals=0,
                scale=1.0,
                axis_width=4.6,
                axis_color=STUDIO_AXIS,
                arrow_size=14,
                tick_length=8.0,
                tick_width=3.0,
                tick_font_size=26,
                tick_label_offset=16,
                axis_extend_negative=16,
            )
        elif anim_type == "topology":
            self.cam3d = Camera3D(
                pos=(0, 138 * scale, -238 * scale),
                look_at=(0, 0, 0),
                up=(0, 1, 0),
                fov=55.0,
                screen_w=self.anim_w,
                screen_h=self.anim_h,
            )
            self.anim_obj = Torus3D(
                R=78 * scale,
                r=33 * scale,
                color=STUDIO_SAPPHIRE,
                edge_color=STUDIO_GLACIER,
                stroke_width=max(2.0, 3.0 * scale),
                show_wireframe=True,
                major_div=28,
                minor_div=16,
                cam=self.cam3d,
                pos3d=(0, 20 * scale, 0),
            )
        elif anim_type == "applied":
            self.anim_obj = MiniProjectileAnim(ANIM_CX, ANIM_CY, ANIM_W, ANIM_H, color)
        else:
            self.anim_obj = None


class Scene1(GameScene):
    """Scene 1 — Studio Polish: Random->System Alignment, Optical Dolly, Rich Viewports & Card->Tally Morph."""

    def setup(self) -> None:
        self.meta = setup_scene_narration(self, scene_num=1, attach_audio=True, include_bridge_pad=True)
        self.enable_micro_motion(preset="cinematic", amplitude=0.65, pause_gain=0.80, camera_drift=False)

        self.ui = UIRenderer(self, use_gl=True)
        self.font_head = self.get_font("Oswald-Bold.ttf", 92)
        self.font_branch_1 = self.get_font("Oswald-Bold.ttf", 44)
        self.font_branch_2 = self.get_font("Oswald-Bold.ttf", 36)
        self.font_count_num = self.get_font("Oswald-Bold.ttf", 82)
        self.font_count_hint = self.get_font("Inter_24pt-Bold.ttf", 26)
        self._counting_chamber_bases = self._bake_counting_chambers()

        self.bg_aurora = aurora_studio(
            width=self.pixel_w,
            height=self.pixel_h,
            scale=self.scale,
        )

        # Canonical talking Gridnum host (anchors Beat 2 causal evolution on the left half)
        self.speech_track = SpeechSyncTrack(
            audio_path=self.meta["wav_path"],
            transcript_json=self.meta["timeline_path"],
            fps=max(12, int(self.fps)),
            seed=101,
        )
        anchor_cfg = get_video_host_config(head_yaw=0.05, body_yaw=0.04, light_angle=-135.0)
        self.anchor_char = PuppetCharacter(scale_factor=640, config=anchor_cfg, use_gl=True)

        # Deterministic spatial depth particles tying foreground diagrams into the aurora room
        self.depth_specks = [
            {
                "x0": ((i * 197 + 83) % 2400) - 200.0,
                "y0": ((i * 131 + 47) % 1080),
                "depth": 0.16 if (i % 3 == 0) else (0.28 if i % 3 == 1 else 0.42),
                "r": 1.6 + (i % 4) * 0.75,
                "alpha": 0.14 + (i % 5) * 0.045,
                "phase": i * 0.73,
                "col": (STUDIO_GLACIER, STUDIO_SAPPHIRE, STUDIO_INK_HERO, STUDIO_AMBER)[i % 4],
            }
            for i in range(56)
        ]

        lock_ev = self.timeline.schedule_on_phrase("b1_lock", "structured system", lead_sec=0.07, fallback_start=3.97)
        b2_ev = self.timeline.schedule_on_phrase("b2_collapse", "Maths की लगभग", lead_sec=0.07, fallback_start=9.48)
        fail_ev = self.timeline.schedule_on_phrase("b2_fail", "fail हुए", lead_sec=0.07, fallback_start=17.08)
        surge_ev = self.timeline.schedule_on_phrase("b2_surge", "तब एक नई", lead_sec=0.07, fallback_start=18.16)
        b3_ev = self.timeline.schedule_on_phrase("b3_timeline_sweep", "यहाँ हर नया", lead_sec=0.07, fallback_start=19.96)
        b4_ev = self.timeline.schedule_on_phrase("b4_origin_pivot", "तो चलो, बिल्कुल", lead_sec=0.07, fallback_start=30.56)

        self.t_b1_s = 0.0
        self.t_lock_s = float(lock_ev.start_time)        # "structured system" (~3.90s)
        self.t_b2_s = float(b2_ev.start_time)            # "Maths की लगभग" (~9.41s)
        self.t_glide_s = self.t_b2_s + 1.15              # ~10.56s
        self.t_dot_s = self.t_glide_s + 0.80             # ~11.36s Arithmetic ignites dead-center
        self.t_surge_s = float(surge_ev.start_time)      # "तब एक नई" (~18.09s)
        self.t_fail_s = min(self.t_surge_s - 1.65, max(self.t_dot_s + 1.25, float(fail_ev.start_time) - 1.55))
        self.t_b3_s = float(b3_ev.start_time)            # "यहाँ हर नया" (~19.89s)
        self.t_b4_s = float(b4_ev.start_time)            # "तो चलो, बिल्कुल" (~30.49s)
        self.t_rail_end_s = min(self.t_b4_s - 2.30, self.t_b3_s + 7.60)
        self.t_pan_end_s = min(self.t_b4_s - 1.50, self.t_rail_end_s + 0.65)
        self.t_rewind_done_s = min(self.meta["duration_s"] - 4.70, self.t_b4_s + 5.10)
        self.t_morph_s = self.t_rewind_done_s + 0.15     # Card->Circle Morph -> Counting Tallies
        self.t_end_s = self.meta["total_s"]              # 41.021s

        # 12 Typst Formulas for Opening Cosmic Constellation (bold 31-36pt, Cinema-Documentary Warm Ink)
        f_specs = [
            ("P(A|B) = (P(B|A) P(A)) / P(B)", 31, STUDIO_INK_PRIMARY),
            ("E = m c^2", 36, STUDIO_INK_HERO),
            ("nabla dot bold(E) = rho / epsilon_0", 31, STUDIO_INK_PRIMARY),
            ("F = m a", 36, STUDIO_INK_HERO),
            ("sum_(n=1)^infinity 1/n^2 = pi^2 / 6", 31, STUDIO_INK_PRIMARY),
            ("P => Q", 36, STUDIO_INK_HERO),
            ("x = (-b plus.minus sqrt(b^2 - 4 a c)) / (2 a)", 31, STUDIO_INK_PRIMARY),
            ("a^2 + b^2 = c^2", 35, STUDIO_INK_HERO),
            ("(dif) / (dif x) e^x = e^x", 31, STUDIO_INK_PRIMARY),
            ("e^(i pi) + 1 = 0", 35, STUDIO_INK_PRIMARY),
            ("integral.cont_C f(z) dif z = 0", 31, STUDIO_INK_PRIMARY),
            ("V - E + F = 2", 33, STUDIO_INK_PRIMARY),
        ]
        orbital_layout = [
            (480.0, 0.00),
            (276.0, 0.5236),
            (480.0, 1.0472),
            (276.0, 1.5708),
            (480.0, 2.0944),
            (276.0, 2.6180),
            (480.0, 3.1416),
            (276.0, 3.6652),
            (480.0, 4.1888),
            (276.0, 4.7124),
            (480.0, 5.2360),
            (276.0, 5.7596),
        ]
        self.burst_formulas = []
        self.orb_cy = self.pixel_cy
        for i, (expr, sz, col) in enumerate(f_specs):
            frm = Formula(expr, font_size=sz, color=col)
            frm.x, frm.y, frm.centered = 0.0, 0.0, True
            frm.scale = self.scale
            base_r, base_theta = orbital_layout[i]
            # Uniform 12-node double-ring constellation clearing heading and center astrolabe cleanly
            phase = i * 1.91 + 0.4
            self.burst_formulas.append(
                {
                    "formula": frm,
                    "base_r": base_r * self.scale,
                    "base_theta": base_theta,
                    "t_start_s": i * (1.25 / len(f_specs)),
                    "chaos_dx": 30.0 * math.sin(phase),
                    "chaos_dy": 22.0 * math.cos(phase * 1.3),
                    "chaos_freq": 1.15 + 0.15 * (i % 4),
                    "chaos_phase": phase,
                }
            )

        branches = [
            (["ARITHMETIC"], STUDIO_GLACIER, "arithmetic"),
            (["ALGEBRA"], STUDIO_CORAL, "algebra"),
            (["GEOMETRY"], STUDIO_IRIS, "geometry"),
            (["CALCULUS"], STUDIO_SAGE, "calculus"),
            (["LOGIC &", "DISCRETE MATH"], STUDIO_AMBER, "logic"),
            (["PROBABILITY &", "STATISTICS"], STUDIO_SAPPHIRE, "probability"),
            (["TOPOLOGY"], STUDIO_GLACIER, "topology"),
            (["APPLIED", "MATHEMATICS"], STUDIO_AMBER, "applied"),
        ]
        # Timeline geometry harmonized with Beat 2 asymmetric host stage (Host left x=395, Arithmetic x=1020, Algebra x=1560)
        self.node_spacing = 540.0 * self.scale
        self.timeline_start_x = 1020.0 * self.scale
        self.timeline_cy = self.pixel_h - 150.0 * self.scale
        self.timeline_nodes = []
        for i, (lines, col, atype) in enumerate(branches):
            wx = self.timeline_start_x + i * self.node_spacing
            node = TimelineBranchNode(wx, lines, col, atype, self.scale)
            self.timeline_nodes.append(node)
        self.timeline_end_x = self.timeline_start_x + (len(branches) - 1) * self.node_spacing

        self.timeline_nodes[0].dot_s = self.t_dot_s
        self.timeline_nodes[0].pop_s = self.t_dot_s + 0.16
        self.timeline_nodes[1].dot_s = self.t_surge_s + 0.65
        self.timeline_nodes[1].pop_s = self.timeline_nodes[1].dot_s + 0.14

        dur_rail_b3 = max(0.1, self.t_rail_end_s - self.t_b3_s)
        for i in range(2, len(self.timeline_nodes)):
            node = self.timeline_nodes[i]
            node.dot_s = self.t_rail_end_s - 0.05
            for st in range(401):
                ts = self.t_b3_s + (st / 400.0) * dur_rail_b3
                u = clamp01((ts - self.t_b3_s) / dur_rail_b3)
                # Brisk linear-blended ease so Beat 3 never stalls slowly at the start
                pace = lerp(u, ease_io(u), 0.35)
                cur_x = lerp(self.timeline_nodes[1].x + 20.0 * self.scale, self.timeline_end_x + 12.0 * self.scale, pace)
                if cur_x >= node.x:
                    node.dot_s = ts
                    break
            node.pop_s = node.dot_s + 0.10

        for node in self.timeline_nodes:
            self._bake_node_card(node)

        self.timeline.log_cue(0.15, "sfx", "sfx_constellation_open", label="Random formulas crystallize into orbit")
        self.timeline.log_cue(self.t_lock_s, "sfx", "sfx_system_lock", label="Structured orbital rings lock in")
        self.timeline.log_cue(self.t_b2_s, "sfx", "sfx_singularity_collapse", label="Logarithmic inward collapse")
        self.timeline.log_cue(self.t_dot_s, "sfx", "sfx_timeline_ignite", label="Photon ignites Arithmetic node")
        self.timeline.log_cue(self.t_fail_s, "sfx", "sfx_compression_barrier", label="Kinetic rail compression tension")
        self.timeline.log_cue(self.t_surge_s, "sfx", "sfx_branch_surge", label="Breakthrough wave ignites Algebra")
        self.timeline.log_cue(self.t_b3_s, "sfx", "sfx_timeline_sweep", label="Panoramic sweep across 8 branches")
        self.timeline.log_cue(self.t_morph_s, "sfx", "sfx_counting_scale_open", label="Arithmetic card hands off to calibrated counting scale")
        save_scene_cues(self, scene_num=1)

    def _bake_node_card(self, node: TimelineBranchNode) -> None:
        sc = self.scale
        w, h = node.panel_w, node.panel_h
        glow_pad = int(42 * sc)
        spec = PANEL_TAXONOMY["glass_card"]
        b_radius = int(spec["corner_radius"] * sc)

        base_surf = self.ui._render_sdf_card(
            width=w,
            height=h,
            corner_radius=b_radius,
            bg_color=(*spec["gradient"][-1][:3], int(spec["bg_alpha"])),
            border_color=(*spec["border_rgb"][:3], int(spec["border_alpha"])),
            border_width=max(1.0, float(spec["border_width"]) * sc),
            glow_pad=glow_pad,
            glow_color=node.color[:3],
            glow_alpha=0.0,
            glow_width=0.0,
            gradient=spec["gradient"],
            gradient_angle=132.0,
            sheen_factor=float(spec["sheen_factor"]),
            top_rim=True,
            specular_border=True,
            border_gradient_angle=135.0,
            inner_bevel=True,
            inner_blooms=(((0.18, 0.16), node.color[:3], 0.80, 0.13),),
            shadow_alpha=float(spec["shadow_alpha"]),
            shadow_blur=float(spec["shadow_blur"]) * sc,
            shadow_offset=(0.0, float(spec["shadow_offset_y"]) * sc),
            noise_alpha=float(spec["noise_alpha"]),
        )

        anim_bottom = glow_pad + int(22 * sc) + node.anim_h
        sep_y = anim_bottom + int(26 * sc)
        card_bottom = glow_pad + h
        footer_cy = (sep_y + card_bottom) * 0.5

        sep_w = int(w * 0.80)
        half_w = sep_w * 0.5
        cx = glow_pad + w * 0.5
        nr, ng, nb = node.color[:3]
        canvas = base_surf.canvas

        for layer_h, alphas in (
            (max(3.0, 9.0 * sc), (0.0, 0.25, 0.42, 0.25, 0.0)),
            (max(2.2, 4.4 * sc), (0.0, 0.85, 1.0, 0.85, 0.0)),
        ):
            p = skia.Path()
            p.moveTo(cx - half_w, sep_y)
            p.quadTo(cx, sep_y - layer_h * 0.5, cx + half_w, sep_y)
            p.quadTo(cx, sep_y + layer_h * 0.5, cx - half_w, sep_y)
            p.close()
            shader = skia.GradientShader.MakeLinear(
                points=[(cx - half_w, sep_y), (cx + half_w, sep_y)],
                colors=[
                    skia.Color4f(nr / 255.0, ng / 255.0, nb / 255.0, alphas[0]),
                    skia.Color4f(nr / 255.0, ng / 255.0, nb / 255.0, alphas[1]),
                    skia.Color4f(1.0, 1.0, 1.0, alphas[2]) if alphas[2] > 0.9 else skia.Color4f(nr / 255.0, ng / 255.0, nb / 255.0, alphas[2]),
                    skia.Color4f(nr / 255.0, ng / 255.0, nb / 255.0, alphas[3]),
                    skia.Color4f(nr / 255.0, ng / 255.0, nb / 255.0, alphas[4]),
                ],
                positions=[0.0, 0.25, 0.5, 0.75, 1.0],
            )
            canvas.drawPath(p, skia.Paint(Shader=shader, AntiAlias=True))

        sh_off = max(1, int(2 * sc))
        if len(node.branch_lines) == 1:
            base_surf.draw_text(
                node.branch_lines[0],
                (int(cx), int(footer_cy)),
                font=self.font_branch_1,
                color=STUDIO_INK_HERO,
                anchor="center",
                shadow=True,
                shadow_offset=(0, sh_off),
                shadow_color=(0, 0, 0),
                shadow_alpha=0.65,
            )
        else:
            line_gap = 24.0 * sc
            for li, txt in enumerate(node.branch_lines):
                ly = footer_cy + (-line_gap if li == 0 else line_gap)
                base_surf.draw_text(
                    txt,
                    (int(cx), int(ly)),
                    font=self.font_branch_2,
                    color=STUDIO_INK_HERO,
                    anchor="center",
                    shadow=True,
                    shadow_offset=(0, sh_off),
                    shadow_color=(0, 0, 0),
                    shadow_alpha=0.65,
                )

        node.card_base = base_surf

    def _bake_counting_chambers(self):
        """Pre-bake true PANEL_TAXONOMY['glass_card'] specular obsidian chambers for final 1..5 counting stations."""
        sc = self.scale
        spec = PANEL_TAXONOMY["glass_card"]
        glow_pad = int(28 * sc)
        w, h = int(172 * sc), int(94 * sc)
        chambers = []
        for idx in range(5):
            col = STUDIO_AMBER if idx == 4 else STUDIO_GLACIER
            surf = self.ui._render_sdf_card(
                width=w,
                height=h,
                corner_radius=int(18 * sc),
                bg_color=(*spec["gradient"][-1][:3], int(spec["bg_alpha"])),
                border_color=(*spec["border_rgb"][:3], int(spec["border_alpha"])),
                border_width=max(1.0, float(spec["border_width"]) * sc),
                glow_pad=glow_pad,
                glow_color=col[:3],
                glow_alpha=0.0,
                glow_width=0.0,
                gradient=spec["gradient"],
                gradient_angle=135.0,
                sheen_factor=float(spec["sheen_factor"]),
                top_rim=True,
                specular_border=True,
                border_gradient_angle=135.0,
                inner_bevel=True,
                inner_blooms=(((0.22, 0.22), col[:3], 0.72, 0.14),),
                shadow_alpha=float(spec["shadow_alpha"]),
                shadow_blur=float(spec["shadow_blur"]) * sc,
                shadow_offset=(0.0, float(spec["shadow_offset_y"]) * 0.75 * sc),
                noise_alpha=float(spec["noise_alpha"]),
            )
            chambers.append((surf, w, h, glow_pad))
        return chambers

    def _camera_x_at(self, t_sec: float) -> float:
        half_sp = self.node_spacing * 0.5
        b3_start_cam = self.timeline_start_x - self.pixel_cx + half_sp
        max_pan = self.timeline_end_x - self.pixel_cx - half_sp
        rewind_cam = self.timeline_start_x - self.pixel_cx
        if t_sec < self.t_b3_s:
            return 0.0
        if t_sec <= self.t_pan_end_s:
            u_b3 = sec_window(t_sec, self.t_b3_s, self.t_pan_end_s - self.t_b3_s)
            pace = lerp(u_b3, ease_io(u_b3), 0.45)
            return lerp(0.0, max_pan, pace)
        if t_sec < self.t_b4_s:
            return max_pan
        u_back = sec_window(t_sec, self.t_b4_s, self.t_rewind_done_s - self.t_b4_s)
        return lerp(max_pan, rewind_cam, ease_io(u_back))

    def _draw_editorial_heading(self, title: str, alpha: float, accent=STUDIO_GLACIER, cy_log: float = 112.0) -> None:
        if alpha <= 0.01:
            return
        a = clamp01(alpha)
        sc = self.scale
        cx, cy = int(self.pixel_cx), int(cy_log * sc)
        draw_studio_glow_circle(self.screen.canvas, cx, cy, 240.0 * sc, accent[:3], alpha=0.11 * a)
        self.screen.draw_text(
            title,
            (cx, cy),
            font=self.font_head,
            color=STUDIO_INK_HERO,
            alpha=a,
            anchor="center",
            shadow=True,
            shadow_offset=(0, max(1, int(3 * sc))),
            shadow_color=(0, 0, 0),
            shadow_alpha=0.58,
        )
        draw_faded_divider(
            self.screen.canvas,
            cx - 170.0 * sc,
            cy + 52.0 * sc,
            cx + 170.0 * sc,
            color=accent,
            alpha=0.48 * a,
            width=max(1.2, 1.8 * sc),
            glow_color=accent,
        )

    def _draw_studio_depth(self, t_sec: float, cam_x: float) -> None:
        """Draws subtle multi-depth bokeh particles and blueprint studio horizon to unify room & foreground."""
        sc = self.scale
        canvas = self.screen.canvas
        w_wrap = 2400.0 * sc
        for spk in self.depth_specks:
            sx = ((spk["x0"] * sc - cam_x * spk["depth"]) % w_wrap) - 200.0 * sc
            sy = spk["y0"] * sc + math.sin(t_sec * 0.45 + spk["phase"]) * 8.0 * sc
            twinkle = 0.72 + 0.28 * math.sin(t_sec * 1.15 + spk["phase"])
            r_px = spk["r"] * sc
            draw_studio_glow_circle(canvas, sx, sy, r_px * 4.5, spk["col"], alpha=spk["alpha"] * 0.42 * twinkle)
            canvas.drawCircle(
                sx,
                sy,
                r_px,
                skia.Paint(AntiAlias=True, Color=to_skia(spk["col"], int(255 * spk["alpha"] * twinkle))),
            )

    def _draw_horizon_floor(self, cam_x: float, alpha: float) -> None:
        """Grounds the timeline rail inside a physical obsidian-slate datum horizon plane."""
        a = clamp01(alpha)
        if a <= 0.01:
            return
        sc = self.scale
        canvas = self.screen.canvas
        ly = float(self.timeline_cy)
        floor_shader = skia.GradientShader.MakeLinear(
            points=[(0.0, ly - 180.0 * sc), (0.0, float(self.pixel_h))],
            colors=[
                to_skia((16, 22, 34), 0),
                to_skia((22, 29, 44), int(62 * a)),
                to_skia((12, 15, 22), int(125 * a)),
            ],
            positions=[0.0, 0.56, 1.0],
        )
        canvas.drawRect(
            skia.Rect.MakeLTRB(0.0, ly - 180.0 * sc, float(self.pixel_w), float(self.pixel_h)),
            skia.Paint(Shader=floor_shader, AntiAlias=True),
        )
        draw_faded_divider(
            canvas,
            0.0,
            ly,
            float(self.pixel_w),
            color=STUDIO_AXIS,
            alpha=0.22 * a,
            width=max(1.0, 1.4 * sc),
            glow_color=STUDIO_SAPPHIRE,
        )
        # Parallax studio ruler tick marks anchored to world coordinate grid along datum
        step_px = 90.0 * sc
        offset_px = -(cam_x % step_px)
        tx = offset_px
        idx_tick = int(math.floor(cam_x / step_px))
        while tx < self.pixel_w:
            is_maj = (idx_tick % 4 == 0)
            th = (10.0 if is_maj else 5.0) * sc
            canvas.drawLine(
                tx, ly + 4.0 * sc, tx, ly + 4.0 * sc + th,
                skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_AXIS, int((58 if is_maj else 28) * a)), StrokeWidth=max(1.0, 1.2 * sc)),
            )
            tx += step_px
            idx_tick += 1

    def _apply_host_expression(self, t_sec: float) -> None:
        """Applies Sentence-Synced FACS expression + gentle breakthrough lift for Beat 2 host."""
        expr_data = self.speech_track.sample_expression(t_sec)
        w = dict(expr_data["weights"])
        smile = float(expr_data["smile_bias"])
        # Warm subtle excitement boost when breakthrough surge ignites Algebra
        surge_u = ease_out(sec_window(t_sec, self.t_surge_s - 0.1, 0.7))
        if surge_u > 0.01:
            w[Expression.HAPPY] = max(w.get(Expression.HAPPY, 0.0), 0.34 * surge_u)
            smile = max(smile, 0.18 * surge_u)
        self.anchor_char.set_continuous_expression(weights=w, smile_bias=smile, lock_thinking_arm=True)

    def _stage_zoom_at(self, t_sec: float) -> float:
        """Strictly C1-continuous camera scale (zero discontinuous frame jumps anywhere)."""
        if t_sec < self.t_b2_s:
            return lerp(1.035, 1.00, ease_io(sec_window(t_sec, 0.0, 4.8)))
        return 1.00

    def _draw_astrolabe_lemniscate(self, cx: float, cy: float, r: float, alpha_ratio: float, collapse_scale: float, t_sec: float, detail_alpha: float) -> None:
        if detail_alpha <= 0.01 or r <= 2.0:
            return
        canvas = self.screen.canvas
        sc = self.scale
        a_scale = alpha_ratio * detail_alpha

        for gr_mult, col, a_mult in (
            (2.2, STUDIO_SAPPHIRE, 0.20),
            (1.6, STUDIO_IRIS, 0.30),
            (1.15, STUDIO_GLACIER, 0.48),
        ):
            gr = r * gr_mult
            if gr > 2:
                g_shader = skia.GradientShader.MakeRadial(
                    center=(cx, cy),
                    radius=gr,
                    colors=[to_skia(col, int(36 * a_mult * a_scale)), to_skia(col, 0)],
                    positions=[0.0, 1.0],
                )
                canvas.drawCircle(cx, cy, gr, skia.Paint(Shader=g_shader, BlendMode=skia.BlendMode.kPlus))

        r_outer = r * 1.25
        if r_outer > 3:
            canvas.drawCircle(
                cx,
                cy,
                r_outer,
                skia.Paint(
                    AntiAlias=True,
                    Color=to_skia(STUDIO_GLACIER, int(68 * a_scale)),
                    StrokeWidth=max(1.0, 5.0 * sc * collapse_scale),
                    Style=skia.Paint.kStroke_Style,
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.5, 2.5 * sc * collapse_scale)),
                ),
            )
            canvas.drawCircle(
                cx,
                cy,
                r_outer,
                skia.Paint(
                    AntiAlias=True,
                    Color=to_skia(STUDIO_SAPPHIRE, int(185 * a_scale)),
                    StrokeWidth=max(1.0, 1.8 * sc * collapse_scale),
                    Style=skia.Paint.kStroke_Style,
                ),
            )
            for card_i in range(4):
                c_rad = card_i * math.pi * 0.5
                p_in = (cx + (r_outer - 8 * sc * collapse_scale) * math.cos(c_rad), cy + (r_outer - 8 * sc * collapse_scale) * math.sin(c_rad))
                p_out = (cx + (r_outer + 10 * sc * collapse_scale) * math.cos(c_rad), cy + (r_outer + 10 * sc * collapse_scale) * math.sin(c_rad))
                canvas.drawLine(
                    p_in[0], p_in[1], p_out[0], p_out[1],
                    skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_GLACIER, int(215 * a_scale)), StrokeWidth=max(1.0, 2.2 * sc * collapse_scale), StrokeCap=skia.Paint.kRound_Cap),
                )
            spin_deg = t_sec * 0.09
            for tick_i in range(36):
                t_rad = tick_i * (math.tau / 36.0) + spin_deg
                t_in = (cx + (r_outer - 4 * sc * collapse_scale) * math.cos(t_rad), cy + (r_outer - 4 * sc * collapse_scale) * math.sin(t_rad))
                t_out = (cx + (r_outer + 4 * sc * collapse_scale) * math.cos(t_rad), cy + (r_outer + 4 * sc * collapse_scale) * math.sin(t_rad))
                canvas.drawLine(t_in[0], t_in[1], t_out[0], t_out[1], skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_SAPPHIRE, int(125 * a_scale)), StrokeWidth=max(1.0, 1.0 * sc * collapse_scale)))

        canvas.drawCircle(cx, cy, r, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_GLACIER, int(195 * a_scale)), StrokeWidth=max(1.0, 2.0 * sc * collapse_scale), Style=skia.Paint.kStroke_Style))
        spin_pins = -t_sec * 0.15
        for pin_i in range(48):
            p_rad = pin_i * (math.tau / 48.0) + spin_pins
            p_s = (cx + (r + 3 * sc * collapse_scale) * math.cos(p_rad), cy + (r + 3 * sc * collapse_scale) * math.sin(p_rad))
            p_e = (cx + (r + 11 * sc * collapse_scale) * math.cos(p_rad), cy + (r + 11 * sc * collapse_scale) * math.sin(p_rad))
            canvas.drawLine(p_s[0], p_s[1], p_e[0], p_e[1], skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_GLACIER, int(145 * a_scale)), StrokeWidth=max(1.0, 1.4 * sc * collapse_scale)))

        n_nodes = 12
        pts = []
        poly_spin = t_sec * 0.18
        for ni in range(n_nodes):
            th = ni * math.tau / n_nodes + poly_spin
            pts.append((cx + (r * 0.85) * math.cos(th), cy + (r * 0.85) * math.sin(th)))
        for ni in range(n_nodes):
            for nj in range(ni + 1, n_nodes):
                diff = min(abs(ni - nj), n_nodes - abs(ni - nj))
                if diff == 1:
                    col, w = (*STUDIO_GLACIER, int(255 * a_scale * 0.36)), max(1.0, 1.8 * sc * collapse_scale)
                elif diff in (2, 3):
                    col, w = (*STUDIO_SAPPHIRE, int(255 * a_scale * 0.24)), max(1.0, 1.4 * sc * collapse_scale)
                else:
                    col, w = (*STUDIO_IRIS, int(255 * a_scale * 0.16)), max(1.0, 1.0 * sc * collapse_scale)
                canvas.drawLine(pts[ni][0], pts[ni][1], pts[nj][0], pts[nj][1], skia.Paint(AntiAlias=True, Color=skia.Color(*col), StrokeWidth=w))
        for px, py in pts:
            canvas.drawCircle(px, py, max(1.5, 4.5 * sc * collapse_scale), skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_GLACIER, int(180 * a_scale))))
            canvas.drawCircle(px, py, max(1.0, 2.0 * sc * collapse_scale), skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_INK_HERO, int(245 * a_scale))))

        core_r = max(2.0, 36.0 * sc * (r / (125.0 * sc)))
        dial_shader = skia.GradientShader.MakeRadial(
            center=(cx, cy - 3.0 * sc * collapse_scale),
            radius=core_r * 1.15,
            colors=[to_skia((24, 34, 54), int(255 * a_scale)), to_skia(COLOR_BG_SURFACE, int(255 * a_scale)), to_skia(COLOR_BG_VOID, int(255 * a_scale))],
            positions=[0.0, 0.55, 1.0],
        )
        canvas.drawCircle(cx, cy, core_r, skia.Paint(Shader=dial_shader, AntiAlias=True))
        canvas.drawCircle(cx, cy, core_r, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_GLACIER, int(215 * a_scale)), StrokeWidth=max(1.0, 2.0 * sc * collapse_scale), Style=skia.Paint.kStroke_Style))

        a_param = 14.5 * sc * (r / (125.0 * sc))
        if a_param > 0.5:
            path_lem = skia.Path()
            for step in range(181):
                ang = step * (math.tau / 180.0)
                denom = math.sin(ang) ** 2 + 1.0
                lx = cx + (a_param * math.sqrt(2.0) * math.cos(ang)) / denom
                ly = cy + (a_param * math.sqrt(2.0) * math.cos(ang) * math.sin(ang) * 1.22) / denom
                if step == 0:
                    path_lem.moveTo(lx, ly)
                else:
                    path_lem.lineTo(lx, ly)
            path_lem.close()
            draw_luminous_path(canvas, path_lem, STUDIO_GLACIER, base_width=3.0 * collapse_scale, alpha=a_scale, scale=sc)
            canvas.drawCircle(cx, cy, max(1.0, 3.6 * sc * collapse_scale), skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_INK_HERO, int(255 * a_scale)), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.5, 1.5 * sc * collapse_scale))))

    def _draw_node_panel(
        self,
        node: TimelineBranchNode,
        sx: float,
        line_y: float,
        alpha_norm: float,
        t_sec: float,
        pop_u: float = 1.0,
        fold_u: float = 0.0,
        morph_u: float = 0.0,
        numeral_alpha: float = 1.0,
    ) -> None:
        if alpha_norm <= 0.02:
            return
        sc = self.scale
        w, h = node.panel_w, node.panel_h
        resting_gap = 108.0 * sc

        rise_u = ease_overshoot(pop_u) * (1.0 - ease_in(fold_u))
        anim_offset_y = (1.0 - rise_u) * resting_gap
        py_base = line_y - h - resting_gap + anim_offset_y
        px_base = sx - w * 0.5

        card_a = clamp01(alpha_norm * (1.0 - ease_in(fold_u)))
        if card_a <= 0.01:
            return

        canvas = self.screen.canvas
        m_u = ease_io(morph_u)
        chrome_a = card_a * clamp01(1.0 - m_u * 2.2)

        card_bottom = py_base + h
        if line_y > card_bottom and chrome_a > 0.02:
            canvas.save()
            canvas.clipRect(skia.Rect.MakeLTRB(-10000, float(card_bottom), float(self.pixel_w + 10000), float(self.pixel_h + 10000)), doAntiAlias=True)
            stalk_path = skia.Path()
            stalk_path.moveTo(float(sx), float(card_bottom))
            stalk_path.lineTo(float(sx), float(line_y))
            draw_luminous_path(canvas, stalk_path, node.color, base_width=4.0, alpha=chrome_a, scale=sc)
            canvas.restore()

        glow_pad = int(42 * sc)
        if chrome_a > 0.01:
            self.screen.blit(node.card_base, (int(px_base) - glow_pad, int(py_base) - glow_pad), alpha=chrome_a)

        local_t = max(0.0, t_sec - node.pop_s)
        anim_prog = ease_io(clamp01(local_t / 0.85))
        node.calc_time = t_sec * 1.1
        if node.anim_type == "geometry":
            node.anim_obj.rotation = t_sec * 42.0
            node.anim_obj.scale = 1.0 + 0.08 * math.sin(t_sec * 2.4)
            node.anim_obj2.scale = 1.0 + 0.08 * math.sin(t_sec * 2.4 + math.pi)
        elif node.anim_type == "logic":
            node.anim_obj.progress = anim_prog
        elif node.anim_type == "topology":
            node.anim_obj.set_rotation(rx=30.0 + 15.0 * math.sin(t_sec * 0.6), ry=t_sec * 45.0, rz=0.0)
        elif node.anim_type == "probability":
            node.anim_obj.values = [
                1.0 + 0.4 * math.sin(t_sec * 2.2),
                3.0 + 0.8 * math.sin(t_sec * 2.2 + 1.0),
                5.8 + 1.1 * math.sin(t_sec * 2.2 + 2.0),
                8.0 + 1.4 * math.sin(t_sec * 2.2 + 3.0),
                5.8 + 1.1 * math.sin(t_sec * 2.2 + 4.0),
                3.0 + 0.8 * math.sin(t_sec * 2.2 + 5.0),
                1.0 + 0.4 * math.sin(t_sec * 2.2 + 6.0),
            ]

        content_a = card_a * numeral_alpha
        if content_a <= 0.01:
            return

        anim_x = int(px_base) + int(20 * sc)
        anim_y = int(py_base) + int(22 * sc)
        if node.cam3d is not None:
            node.anim_surf.clear((0, 0, 0, 0))
            node.anim_obj.draw(node.anim_surf)
            self.screen.blit(node.anim_surf, (anim_x, anim_y), alpha=content_a)
        else:
            canvas.save()
            canvas.translate(float(anim_x), float(anim_y))
            canvas.scale(sc, sc)
            canvas.clipRect(skia.Rect.MakeWH(430, 310), doAntiAlias=True)
            if node.anim_type in ("arithmetic", "algebra"):
                node.anim_obj.draw(self.screen, anim_prog, content_a)
            elif node.anim_type == "applied":
                node.anim_obj.draw(self.screen, content_a, local_t)
            else:
                if hasattr(node.anim_obj, "opacity"):
                    node.anim_obj.opacity = int(255 * content_a)
                node.anim_obj.draw(self.screen)
                if node.anim_obj2 is not None:
                    if hasattr(node.anim_obj2, "opacity"):
                        node.anim_obj2.opacity = int(255 * content_a)
                    node.anim_obj2.draw(self.screen)
            canvas.restore()

    def _draw_ending_counting_scale(self, t_sec: float) -> None:
        """
        Studio-grade Calibrated Counting Scale (`35.75s -> 41.02s`):
        1. Ascending origin photon rises from timeline node[0] `(960, 930) -> (960, 515)`.
        2. Calibrated obsidian-glass caliper track unfolds left-to-right from center.
        3. Progressive vernier focus glides across stations 1..5 pairing crisp numerals with
           3D-lit counting spheres inside specular PANEL_TAXONOMY['glass_card'] chambers.
        """
        sc = self.scale
        cx = self.pixel_cx
        axis_cy = 515.0 * sc
        canvas = self.screen.canvas

        t_ascend_start = self.t_morph_s + 0.02
        t_ascend_dur = 0.44
        t_unfold_start = t_ascend_start + t_ascend_dur - 0.06
        exit_u = 1.0 - ease_io(sec_window(t_sec, self.meta["duration_s"] - 0.12, 0.68))
        if exit_u <= 0.01:
            return

        # Phase A: Continuous Origin Photon ascending from Arithmetic rail node (cx, timeline_cy) -> (cx, axis_cy)
        asc_u = sec_window(t_sec, t_ascend_start, t_ascend_dur)
        if t_sec >= t_ascend_start and asc_u < 1.0:
            py_orb = lerp(self.timeline_cy, axis_cy, ease_io(asc_u))
            orb_in = ease_out(sec_window(t_sec, t_ascend_start, 0.16))
            trail_bot = lerp(self.timeline_cy, py_orb, ease_out(clamp01(asc_u * 1.15)))
            if py_orb < trail_bot - 4.0:
                tr_p = skia.Path()
                tr_p.moveTo(cx, trail_bot)
                tr_p.lineTo(cx, py_orb)
                draw_luminous_path(canvas, tr_p, STUDIO_GLACIER, base_width=2.6, alpha=0.55 * orb_in * (1.0 - asc_u * 0.5), scale=sc)
            draw_studio_glow_circle(canvas, cx, py_orb, 44.0 * sc, STUDIO_GLACIER, alpha=0.72 * orb_in * exit_u)
            canvas.drawCircle(cx, py_orb, max(2.5, 6.5 * sc), skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_INK_HERO, int(255 * orb_in * exit_u))))

        enter_u = ease_out(sec_window(t_sec, t_unfold_start, 0.42))
        vis = enter_u * exit_u
        if vis <= 0.01:
            return

        # Top editorial lockup matching Scene 3 spacing ("COUNTING")
        head_a = ease_out(sec_window(t_sec, t_unfold_start + 0.18, 0.48)) * exit_u
        if head_a > 0.01:
            self._draw_editorial_heading("COUNTING", head_a, accent=STUDIO_GLACIER, cy_log=112.0)

        # Gentle continuous dolly push-in across final 4.4s
        dolly_zoom = 1.0 + 0.042 * ease_io(sec_window(t_sec, t_unfold_start + 0.30, 4.2))
        canvas.save()
        if dolly_zoom > 1.0005:
            canvas.translate(cx, axis_cy + 35.0 * sc)
            canvas.scale(dolly_zoom, dolly_zoom)
            canvas.translate(-cx, -(axis_cy + 35.0 * sc))

        # Grounded studio datum floor wash catching reflected glow beneath the counting chambers
        floor_shader = skia.GradientShader.MakeLinear(
            points=[(0.0, 695.0 * sc), (0.0, float(self.pixel_h))],
            colors=[
                to_skia((16, 22, 34), 0),
                to_skia((22, 30, 46), int(62 * vis)),
                to_skia((12, 15, 22), int(128 * vis)),
            ],
            positions=[0.0, 0.55, 1.0],
        )
        canvas.drawRect(
            skia.Rect.MakeLTRB(0.0, 695.0 * sc, float(self.pixel_w), float(self.pixel_h)),
            skia.Paint(Shader=floor_shader, AntiAlias=True),
        )

        # Sleek translucent obsidian caliper rule bar unfolding horizontally from center
        unfold_u = ease_io(sec_window(t_sec, t_unfold_start, 0.58))
        full_hw = 610.0 * sc
        cur_hw = full_hw * unfold_u
        spacing = 225.0 * sc  # Stations: 510, 735, 960, 1185, 1410
        x_left_int = cx - 2.0 * spacing

        if cur_hw > 10.0:
            bar_h = 18.0 * sc
            bar_r = skia.RRect.MakeRectXY(
                skia.Rect.MakeLTRB(cx - cur_hw, axis_cy - bar_h * 0.5, cx + cur_hw, axis_cy + bar_h * 0.5),
                9.0 * sc,
                9.0 * sc,
            )
            bar_shader = skia.GradientShader.MakeLinear(
                points=[(cx - cur_hw, axis_cy), (cx + cur_hw, axis_cy)],
                colors=[
                    to_skia((16, 22, 34), 0),
                    to_skia((24, 33, 50), int(185 * vis)),
                    to_skia((24, 33, 50), int(185 * vis)),
                    to_skia((16, 22, 34), 0),
                ],
                positions=[0.0, 0.14, 0.86, 1.0],
            )
            canvas.drawRRect(bar_r, skia.Paint(Shader=bar_shader, AntiAlias=True))
            draw_faded_divider(
                canvas,
                cx - cur_hw,
                axis_cy,
                cx + cur_hw,
                color=STUDIO_GLACIER,
                alpha=0.52 * vis,
                width=max(1.4, 2.0 * sc),
                glow_color=STUDIO_SAPPHIRE,
            )

        # Calibrated vernier sub-ticks between integer stations 1..5
        sub_steps = 40
        span_total = 4.0 * spacing
        tick_alpha = vis * clamp01((unfold_u - 0.35) / 0.65)
        if tick_alpha > 0.01:
            for si in range(sub_steps + 1):
                if si % 10 == 0:
                    continue
                tx = x_left_int + (si / sub_steps) * span_total
                is_half = (si % 5 == 0)
                th = (8.5 if is_half else 4.2) * sc
                canvas.drawLine(
                    tx,
                    axis_cy - th,
                    tx,
                    axis_cy + th,
                    skia.Paint(
                        AntiAlias=True,
                        Color=to_skia(STUDIO_AXIS, int((115 if is_half else 58) * tick_alpha)),
                        StrokeWidth=max(1.0, 1.1 * sc),
                    ),
                )

        # Progressive luminous sweep rail & gliding optical cursor across 1..5
        st_first = t_unfold_start + 0.24
        st_step = 0.42
        sweep_u = sec_window(t_sec, st_first, st_step * 4.0)
        if sweep_u > 0.005 and unfold_u > 0.45:
            cur_sweep_x = lerp(x_left_int, cx + 2.0 * spacing, ease_io(sweep_u))
            sw_p = skia.Path()
            sw_p.moveTo(x_left_int, axis_cy)
            sw_p.lineTo(cur_sweep_x, axis_cy)
            draw_luminous_path(canvas, sw_p, STUDIO_GLACIER, base_width=3.6, alpha=0.88 * vis, scale=sc)
            if sweep_u < 0.99:
                draw_studio_glow_circle(canvas, cur_sweep_x, axis_cy, 24.0 * sc, STUDIO_GLACIER, alpha=0.75 * vis)

        # Continuation arrow + soft ellipsis hinting infinite counting progression rightward
        cont_a = ease_out(sec_window(t_sec, st_first + st_step * 4.0 + 0.22, 0.55)) * vis
        if cont_a > 0.01:
            end_x = cx + 2.0 * spacing + 115.0 * sc
            cont_pulse = 0.72 + 0.28 * math.sin(t_sec * 3.0)
            draw_faded_divider(
                canvas,
                cx + 2.0 * spacing + 22.0 * sc,
                axis_cy,
                end_x + 52.0 * sc,
                color=STUDIO_AMBER,
                alpha=0.52 * cont_a * cont_pulse,
                width=max(1.3, 2.0 * sc),
                glow_color=STUDIO_AMBER,
            )
            self.screen.draw_text(
                "...",
                (int(end_x + 52.0 * sc), int(418.0 * sc)),
                font=self.font_count_num,
                color=STUDIO_INK_DIM,
                alpha=0.68 * cont_a,
                anchor="midleft",
            )

        # 5 Precision Counting Stations: Numerals (`1..5`) <-> Obsidian-Glass Counting Chambers (`1..5` spheres)
        sh_off = max(1, int(3 * sc))
        cham_cy = 636.0 * sc
        for idx in range(5):
            n_val = idx + 1
            t_st = st_first + idx * st_step
            st_u = ease_out(sec_window(t_sec, t_st, 0.42))
            if st_u <= 0.01:
                continue
            ov_u = ease_overshoot(sec_window(t_sec, t_st, 0.48))
            sx = cx + (idx - 2) * spacing
            is_five = (n_val == 5)
            accent = STUDIO_AMBER if is_five else STUDIO_GLACIER
            st_a = vis * st_u

            # Subtle pool glow cast behind station into studio atmosphere
            draw_studio_glow_circle(canvas, sx, axis_cy - 55.0 * sc, 150.0 * sc, accent, alpha=0.08 * st_a)

            # Precision integer tick & glowing beacon on datum axis
            tick_h = 18.0 * sc * st_u
            canvas.drawLine(
                sx,
                axis_cy - tick_h,
                sx,
                axis_cy + tick_h,
                skia.Paint(
                    AntiAlias=True,
                    Color=to_skia(accent, int(235 * st_a)),
                    StrokeWidth=max(1.5, 2.5 * sc),
                    StrokeCap=skia.Paint.kRound_Cap,
                ),
            )
            draw_studio_glow_circle(canvas, sx, axis_cy, 15.0 * sc, accent, alpha=0.50 * st_a)
            canvas.drawCircle(
                sx,
                axis_cy,
                max(2.0, 5.2 * sc * ov_u),
                skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_INK_HERO, int(248 * st_a))),
            )

            # Crisp Numeral (1..5) settling cleanly above tick
            num_y = lerp(448.0 * sc, 418.0 * sc, ease_out(st_u))
            self.screen.draw_text(
                str(n_val),
                (int(sx), int(num_y)),
                font=self.font_count_num,
                color=accent if is_five else STUDIO_INK_HERO,
                alpha=st_a,
                anchor="center",
                shadow=True,
                shadow_offset=(0, sh_off),
                shadow_color=(0, 0, 0),
                shadow_alpha=0.65,
            )

            # Pre-baked Specular Obsidian-Glass Chamber (matches Beat 2 & 3 cards cleanly)
            ch_surf, ch_w, ch_h, ch_pad = self._counting_chamber_bases[idx]
            ch_top = cham_cy - ch_h * 0.5 + (1.0 - ease_overshoot(sec_window(t_sec, t_st, 0.45))) * 18.0 * sc
            ch_left = sx - ch_w * 0.5

            # Stem connecting axis tick cleanly into top of obsidian glass chamber
            if ch_top > axis_cy + tick_h + 2.0 * sc:
                stem_p = skia.Path()
                stem_p.moveTo(sx, axis_cy + tick_h + 2.0 * sc)
                stem_p.lineTo(sx, ch_top)
                draw_luminous_path(canvas, stem_p, accent, base_width=2.2, alpha=0.72 * st_a, scale=sc)

            self.screen.blit(ch_surf, (int(ch_left) - ch_pad, int(ch_top) - ch_pad), alpha=st_a)

            # Grounded subtle floor reflection pool beneath each chamber
            draw_studio_glow_circle(canvas, sx, ch_top + ch_h + 36.0 * sc, 110.0 * sc, accent, alpha=0.055 * st_a)

            # 1..n 3D-shaded unit counting spheres cleanly popping inside the glass chamber
            pip_step = 28.0 * sc
            pip_r = 8.4 * sc
            cur_cham_cy = ch_top + ch_h * 0.5
            for pi in range(n_val):
                pip_u = ease_overshoot(sec_window(t_sec, t_st + 0.08 + pi * 0.055, 0.28))
                if pip_u <= 0.01:
                    continue
                px = sx + (pi - (n_val - 1) * 0.5) * pip_step
                py = cur_cham_cy
                r_cur = max(1.5, pip_r * pip_u)
                sph_hi = (255, 244, 206) if is_five else (235, 249, 255)
                sph_mid = STUDIO_AMBER if is_five else STUDIO_GLACIER
                sph_lo = (145, 92, 28) if is_five else (38, 88, 134)
                draw_studio_glow_circle(canvas, px, py, r_cur * 1.9, sph_mid, alpha=0.35 * st_a * clamp01(pip_u))
                sph_shader = skia.GradientShader.MakeRadial(
                    center=(px - r_cur * 0.30, py - r_cur * 0.30),
                    radius=max(2.0, r_cur * 1.25),
                    colors=[to_skia(sph_hi, int(255 * st_a)), to_skia(sph_mid, int(255 * st_a)), to_skia(sph_lo, int(255 * st_a))],
                    positions=[0.0, 0.45, 1.0],
                )
                canvas.drawCircle(px, py, r_cur, skia.Paint(Shader=sph_shader, AntiAlias=True))

        canvas.restore()

    def draw(self, frame: int) -> None:
        t_sec = frame / float(max(1, self.fps))
        mm = self.micro_motion(frame)
        sc = self.scale
        cam_x = self._camera_x_at(t_sec)
        stage_zoom = self._stage_zoom_at(t_sec)

        draw_void_backdrop(self.screen)
        self.bg_aurora.draw(self.screen, frame)
        self._draw_studio_depth(t_sec, cam_x)

        glow_boost = 0.72 + 0.25 * float(mm.get("pause_envelope", 0.0))
        if t_sec < self.t_glide_s + 0.5:
            b1_fade = 1.0 - ease_io(sec_window(t_sec, self.t_b2_s, 1.25))
            draw_studio_glow_circle(self.screen.canvas, self.pixel_cx, self.pixel_cy, 540.0 * sc, STUDIO_SAPPHIRE, alpha=0.14 * glow_boost * b1_fade)

        # Grounded studio datum horizon plane beneath timeline rail (Beats 2-4, clears smoothly before Counting Scale)
        if t_sec >= self.t_dot_s - 0.35:
            floor_in = ease_out(sec_window(t_sec, self.t_dot_s - 0.35, 0.75))
            floor_out = 1.0 - ease_io(sec_window(t_sec, self.t_morph_s - 0.05, 0.55))
            self._draw_horizon_floor(cam_x, floor_in * floor_out)

        head_b3_a = ease_out(sec_window(t_sec, self.t_b3_s, 0.65)) * (1.0 - ease_in(sec_window(t_sec, self.t_b4_s + 0.4, 0.65)))
        if head_b3_a > 0.01:
            self._draw_editorial_heading("MAP OF MATHEMATICS", head_b3_a, accent=STUDIO_GLACIER, cy_log=112.0)

        canvas = self.screen.canvas
        canvas.save()
        if abs(stage_zoom - 1.0) > 1e-4:
            canvas.translate(self.pixel_cx, self.orb_cy)
            canvas.scale(stage_zoom, stage_zoom)
            canvas.translate(-self.pixel_cx, -self.orb_cy)

        # ── 1. Beat 1: Random Formulas Snap Cleanly into Structured Orbital System (3.90s) ──
        t_collapse = sec_window(t_sec, self.t_b2_s, 1.10)
        inward_t = ease_in(t_collapse)
        chaos_w = 1.0 - ease_io(sec_window(t_sec, self.t_lock_s - 0.15, 1.45))

        orb_cy = self.orb_cy
        sys_ring_a = ease_out(sec_window(t_sec, self.t_lock_s + 0.25, 0.95)) * (1.0 - t_collapse)
        if sys_ring_a > 0.01 and t_sec < self.t_glide_s:
            for orb_r, col in ((276.0 * sc, STUDIO_SAPPHIRE), (480.0 * sc, STUDIO_GLACIER)):
                ov_rect = skia.Rect.MakeLTRB(
                    self.pixel_cx - cam_x - orb_r * 1.40,
                    orb_cy - orb_r * 0.89,
                    self.pixel_cx - cam_x + orb_r * 1.40,
                    orb_cy + orb_r * 0.89,
                )
                canvas.drawOval(
                    ov_rect,
                    skia.Paint(
                        AntiAlias=True,
                        Color=to_skia(col, int(56 * sys_ring_a)),
                        StrokeWidth=max(1.2, 1.8 * sc),
                        Style=skia.Paint.kStroke_Style,
                    ),
                )

        fil_pulse = 0.5 + 0.5 * math.sin(t_sec * 2.4)
        for bf in self.burst_formulas:
            if t_sec < bf["t_start_s"]:
                continue
            a_burst = clamp01((t_sec - bf["t_start_s"]) / 0.55)
            orbit_angle = bf["base_theta"] + t_sec * 0.66 + inward_t * 3.4 * math.pi
            curr_r = bf["base_r"] * (1.0 - inward_t)
            ox = bf["chaos_dx"] * math.sin(t_sec * bf["chaos_freq"] + bf["chaos_phase"]) * chaos_w * sc
            oy = bf["chaos_dy"] * math.cos(t_sec * (bf["chaos_freq"] * 0.85) + bf["chaos_phase"]) * chaos_w * sc
            bx = self.pixel_cx - cam_x + math.cos(orbit_angle) * curr_r * 1.40 + ox
            by = orb_cy + math.sin(orbit_angle) * curr_r * 0.89 + oy

            collapse_sc = max(0.001, 1.0 - (t_collapse ** 1.8))
            if t_collapse > 0.0:
                dist_fade = clamp01((curr_r - 175.0 * sc) / (120.0 * sc))
                alpha_f = int(255 * a_burst * dist_fade * ((1.0 - t_collapse) ** 1.4))
            else:
                alpha_f = int(255 * a_burst)

            if alpha_f > 2:
                if sys_ring_a > 0.05 and t_collapse < 0.25:
                    fil_a = int((22 + 22 * fil_pulse) * sys_ring_a * (1.0 - t_collapse * 4.0))
                    self.screen.draw_line((*STUDIO_GLACIER, fil_a), (self.pixel_cx - cam_x, orb_cy), (bx, by), width=max(1, int(1.3 * sc)))
                frm = bf["formula"]
                frm.opacity = alpha_f
                canvas.save()
                canvas.translate(float(bx), float(by))
                if collapse_sc < 0.999:
                    canvas.scale(collapse_sc, collapse_sc)
                frm.x = 0.0
                frm.y = 0.0
                frm.draw(self.screen, camera=False)
                canvas.restore()

        # ── 2. Central Astrolabe -> Gliding Singularity Photon Core -> Node 0 (Arithmetic) ──
        a_nexus = fade(frame, 0, int(0.8 * self.fps), int((self.t_dot_s + 0.12) * self.fps), int(0.25 * self.fps))
        if a_nexus > 0.01:
            t_glide = sec_window(t_sec, self.t_glide_s, self.t_dot_s - self.t_glide_s)
            cx = lerp(self.pixel_cx - cam_x, self.timeline_start_x - cam_x, ease_io(t_glide))
            cy = lerp(orb_cy, self.timeline_cy, ease_io(t_glide))
            pulse = 1.0 + 0.03 * math.sin(t_sec * 2.8) if t_collapse == 0.0 else 1.0
            r_rad = lerp(125.0 * sc * pulse, 15.0 * sc, ease_io(t_collapse))
            self._draw_astrolabe_lemniscate(cx, cy, r_rad, a_nexus, max(0.01, 1.0 - inward_t), t_sec, 1.0 - t_collapse)

            if t_collapse > 0.0:
                wave_r = 125.0 * sc + t_collapse * 290.0 * sc
                wave_a = int(175 * (1.0 - t_collapse) * a_nexus)
                if wave_a > 2:
                    canvas.drawCircle(
                        cx, cy, wave_r,
                        skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_GLACIER, wave_a), StrokeWidth=max(1.0, 3.0 * sc * (1.0 - t_collapse)), Style=skia.Paint.kStroke_Style),
                    )
            if t_collapse >= 0.99:
                draw_studio_glow_circle(canvas, cx, cy, 42.0 * sc, STUDIO_GLACIER, alpha=a_nexus)
                self.screen.draw_circle((int(cx), int(cy)), max(2, int(7.5 * sc)), color=(*STUDIO_INK_HERO, int(255 * a_nexus)))

        if t_sec >= self.t_dot_s:
            arr_t = sec_window(t_sec, self.t_dot_s, 0.70)
            if 0.0 < arr_t < 1.0:
                r_arr = 14.0 * sc + ease_out(arr_t) * 62.0 * sc
                a_arr = int(225 * (1.0 - ease_out(arr_t)))
                self.screen.draw_circle((int(self.timeline_start_x - cam_x), int(self.timeline_cy)), int(r_arr), color=(*STUDIO_GLACIER, a_arr), width=max(1, int(2.6 * sc)))

        # ── 2B. Beat 2 Talking Host Anchor (Left Asymmetric Studio Split, Hands Over to Panoramic Sweep at Beat 3) ──
        host_in = ease_out(sec_window(t_sec, self.t_b2_s + 0.35, 0.65))
        host_out = 1.0 - ease_io(sec_window(t_sec, self.t_b3_s - 0.35, 0.65))
        host_vis = host_in * host_out
        if host_vis > 0.01:
            host_exit_u = ease_io(sec_window(t_sec, self.t_b3_s - 0.35, 0.65))
            hx_log = lerp(405.0, 315.0, host_exit_u)
            self.anchor_char.x = hx_log
            self.anchor_char.y = 760.0
            self.anchor_char.animate_idle(t_sec, thinking_weight=0.0)
            self.anchor_char.set_yaw(head_yaw=0.05, body_yaw=0.04)
            self._apply_host_expression(t_sec)
            self.anchor_char.speak_at(
                t_sec, self.speech_track, intensity=0.96, gestures=True, nod=True, blink=True, yaw_sway=0.07, lock_lower_body=True
            )
            host_rim = STUDIO_CORAL if (self.t_fail_s <= t_sec < self.t_surge_s) else (STUDIO_AMBER if t_sec >= self.t_surge_s else STUDIO_GLACIER)
            draw_studio_glow_circle(canvas, hx_log * sc, 475.0 * sc, 390.0 * sc, STUDIO_SAPPHIRE, alpha=0.09 * host_vis)
            draw_studio_glow_circle(canvas, (hx_log + 45.0) * sc, 390.0 * sc, 250.0 * sc, host_rim, alpha=0.07 * host_vis)
            with self.logical_canvas():
                host_opts = dict(GRIDNUM_HOST_COMPOSITE)
                host_opts["key_rim_color"] = host_rim
                host_opts["key_rim_offset"] = (3.2, -0.8)
                host_opts["bottom_fade_frac"] = 0.16
                draw_studio_composited_character(
                    self.anchor_char,
                    self.screen,
                    camera=None,
                    opacity=host_vis,
                    **host_opts,
                )

        # ── 3. Unified Timeline Rail, Kinetic Compression Arcs & Beat 4 Smooth Rewind/Fold ──
        if t_sec >= self.t_dot_s:
            n0_fold_u = sec_window(t_sec, self.t_morph_s - 0.12, 0.46)
            rail_out = 1.0 - ease_io(sec_window(t_sec, self.t_morph_s - 0.04, 0.48))
            scene_out = 1.0 - ease_io(sec_window(t_sec, self.meta["duration_s"] - 0.15, 0.65))
            rail_alpha = rail_out * scene_out

            n0_x = self.timeline_nodes[0].x
            n1_x = self.timeline_nodes[1].x
            frontier_x = n0_x + self.node_spacing * 0.52

            if t_sec < self.t_fail_s:
                cur_end_world = n0_x
            elif t_sec < self.t_surge_s:
                cur_end_world = lerp(n0_x, frontier_x, ease_out(sec_window(t_sec, self.t_fail_s, 1.05)))
            elif t_sec < self.t_b3_s:
                cur_end_world = lerp(frontier_x, n1_x + 20.0 * sc, ease_io(sec_window(t_sec, self.t_surge_s, 0.70)))
            elif t_sec <= self.t_rail_end_s:
                u_b3 = sec_window(t_sec, self.t_b3_s, self.t_rail_end_s - self.t_b3_s)
                pace = lerp(u_b3, ease_io(u_b3), 0.35)
                cur_end_world = lerp(n1_x + 20.0 * sc, self.timeline_end_x + 12.0 * sc, pace)
            elif t_sec < self.t_b4_s + 0.8:
                cur_end_world = self.timeline_end_x + 12.0 * sc
            else:
                u_rec = ease_io(sec_window(t_sec, self.t_b4_s + 0.8, 4.3))
                cur_end_world = lerp(self.timeline_end_x + 12.0 * sc, n0_x, u_rec)

            sx0 = n0_x - 8.0 * sc - cam_x
            sx1 = cur_end_world - cam_x
            if rail_alpha > 0.01 and sx1 > sx0 + 2.0 and sx1 > 0 and sx0 < self.pixel_w:
                rail_path = skia.Path()
                rail_path.moveTo(float(sx0), float(self.timeline_cy))
                rail_path.lineTo(float(sx1), float(self.timeline_cy))
                draw_luminous_path(canvas, rail_path, STUDIO_GLACIER, base_width=5.2, alpha=rail_alpha, scale=sc)

            # Smooth optical compression wave -> Champagne Amber breakthrough surge wave along rail
            if self.t_fail_s + 0.50 <= t_sec <= self.t_surge_s + 0.95 and rail_alpha > 0.01:
                fx_scr = frontier_x - cam_x
                res_in = ease_out(sec_window(t_sec, self.t_fail_s + 0.50, 0.45))
                res_out = 1.0 - ease_io(sec_window(t_sec, self.t_surge_s + 0.35, 0.60))
                res_a = res_in * res_out * rail_alpha
                if res_a > 0.01:
                    comp_r = (25.0 + 3.5 * math.sin(t_sec * 4.2)) * sc
                    draw_studio_glow_circle(canvas, fx_scr, self.timeline_cy, comp_r * 2.2, STUDIO_CORAL, alpha=0.52 * res_a)
                    for span_deg in (-52.0, 128.0):
                        bar_arc = skia.Path()
                        bar_arc.addArc(
                            skia.Rect.MakeLTRB(fx_scr - comp_r, self.timeline_cy - comp_r, fx_scr + comp_r, self.timeline_cy + comp_r),
                            span_deg,
                            104.0,
                        )
                        draw_luminous_path(canvas, bar_arc, STUDIO_CORAL, base_width=2.8, alpha=0.88 * res_a, scale=sc)

                if t_sec >= self.t_surge_s:
                    sp_p = ease_io(sec_window(t_sec, self.t_surge_s, 0.65))
                    sx_p = lerp(fx_scr, n1_x - cam_x, sp_p)
                    sy_p = self.timeline_cy - 36.0 * sc * math.sin(sp_p * math.pi)
                    arc_p = skia.Path()
                    arc_p.moveTo(fx_scr, self.timeline_cy)
                    arc_p.quadTo((fx_scr + sx_p) * 0.5, self.timeline_cy - 48.0 * sc * math.sin(sp_p * math.pi * 0.5), sx_p, sy_p)
                    draw_luminous_path(canvas, arc_p, STUDIO_AMBER, base_width=4.0, alpha=res_out * rail_alpha, scale=sc)
                    draw_studio_glow_circle(canvas, sx_p, sy_p, 34.0 * sc, STUDIO_AMBER, alpha=res_out * rail_alpha)

            # Nodes 0..7
            for idx, node in enumerate(self.timeline_nodes):
                if t_sec < node.dot_s:
                    continue
                nx = node.x - cam_x
                if -540.0 * sc <= nx <= self.pixel_w + 540.0 * sc:
                    pop_u = sec_window(t_sec, node.pop_s, 0.48)
                    fold_u = n0_fold_u if idx == 0 else 0.0
                    if idx >= 1 and t_sec >= self.t_b4_s + 0.6:
                        fold_start = self.t_b4_s + 0.8 + (7 - idx) * 0.36
                        fold_u = sec_window(t_sec, fold_start, 0.55)

                    dot_a = ease_out(sec_window(t_sec, node.dot_s, 0.35)) * (1.0 - ease_in(fold_u)) * rail_alpha
                    if dot_a > 0.01:
                        # Subtle colored pool glow cast into the studio space behind each illuminated node
                        draw_studio_glow_circle(canvas, nx, self.timeline_cy - 180.0 * sc, 340.0 * sc, node.color[:3], alpha=0.075 * dot_a)
                        self.screen.draw_circle((int(nx), int(self.timeline_cy)), int(21 * sc), color=(*node.color[:3], int(65 * dot_a)))
                        self.screen.draw_circle((int(nx), int(self.timeline_cy)), int(14 * sc), color=(*node.color[:3], int(240 * dot_a)))
                        self.screen.draw_circle((int(nx), int(self.timeline_cy)), max(2, int(4 * sc)), color=(*STUDIO_INK_HERO, int(235 * dot_a)))

                    if t_sec >= node.pop_s and fold_u < 1.0:
                        self._draw_node_panel(node, nx, self.timeline_cy, scene_out, t_sec, pop_u=pop_u, fold_u=fold_u)

        # ── 4. Continuous Post-Morph Finale: Precision Calibrated Counting Scale (`1..5`) ──
        if t_sec >= self.t_morph_s + 0.02:
            self._draw_ending_counting_scale(t_sec)

        canvas.restore()


if __name__ == "__main__":
    Scene1.run()
