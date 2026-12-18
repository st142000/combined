"""Gridnum All of Maths (Phase 4) — Scene 3: Algebra, Balanced Equations, Curves & Linear Algebra Shear."""

import math
import os
import sys
from typing import Optional
import skia

sys.path.insert(
    0,
    os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ),
)

from clients.gridnum._brand.backgrounds import aurora_studio
from clients.gridnum._brand.palette import (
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
    draw_luminous_gradient_path,
    draw_luminous_path,
    draw_studio_glow_circle,
    draw_void_backdrop,
    ease_in,
    ease_io,
    ease_out,
    get_video_host_config,
    lerp,
    save_scene_cues,
    sec_window,
    setup_scene_narration,
)
from engine import GameScene, VectorField
from engine.audio.speech_sync import SpeechSyncTrack
from engine.characters import PuppetCharacter, draw_studio_composited_character
from engine.graphs import LineGraph
from engine.typesetting import Formula
from engine.ui import (
    UIRenderer,
    draw_curve_callout_pill,
    draw_faded_divider,
    draw_sdf_card_to_canvas,
    draw_studio_panel,
)


class _GraphCam:
    """Centered camera adapter mapping world origin to screen center at resolution scale."""

    def __init__(self, cx: float, cy: float, zoom: float):
        self.cx = float(cx)
        self.cy = float(cy)
        self.zoom = float(zoom)
        self.base_zoom = float(zoom)
        self.screen_w = int(round(cx * 2))
        self.screen_h = int(round(cy * 2))

    def transform(self, x: float, y: float):
        return self.cx + x * self.zoom, self.cy + y * self.zoom


class _FieldCam:
    """Horizontal-offset camera adapter for placing VectorField beside the matrix panel."""

    def __init__(self, cx: float, cy: float, sx_logical: float, zoom: float):
        self.cx = float(cx)
        self.cy = float(cy)
        self.sx = float(sx_logical)
        self.zoom = float(zoom)
        self.base_zoom = float(zoom)
        self.screen_w = int(round(cx * 2))
        self.screen_h = int(round(cy * 2))

    def transform(self, x: float, y: float):
        return self.cx + (x - self.sx) * self.zoom, self.cy + y * self.zoom


class Scene3(GameScene):
    """Scene 3 — Unknown Symbols, Equation Equilibrium, Linear/Quadratic Curves & Matrix Shear."""

    def setup(self) -> None:
        self.meta = setup_scene_narration(self, scene_num=3, attach_audio=True, include_bridge_pad=True)
        self.enable_micro_motion(preset="cinematic", amplitude=0.65, pause_gain=0.80, camera_drift=False)

        self.ui = UIRenderer(self, use_gl=True)
        self.font_head = self.get_font("Oswald-Bold.ttf", 92)
        self.font_head_vs = self.get_font("Oswald-Bold.ttf", 62)
        self.font_sub = self.get_font("Oswald-Bold.ttf", 44)
        self.font_badge = self.get_font("Inter_24pt-Bold.ttf", 26)
        self.font_label = self.get_font("Inter_24pt-Bold.ttf", 22)

        self.bg_aurora = aurora_studio(
            width=self.pixel_w,
            height=self.pixel_h,
            scale=self.scale,
            color_b=(10, 12, 18),
            color_a=(20, 24, 34),
            aurora_blooms=(
                ((0.15, 0.16), (44, 58, 92), 0.60, 0.17),
                ((0.86, 0.82), (28, 70, 84), 0.64, 0.15),
                ((0.82, 0.15), (96, 62, 48), 0.46, 0.09),
            ),
            grain_alpha=0.042,
        )

        # ── Documentary Anchor Presenter (Tailored Charcoal Suit, Zero Distracting Drawstrings) ──
        self.speech_track = SpeechSyncTrack(
            audio_path=self.meta["wav_path"],
            transcript_json=self.meta["timeline_path"],
            fps=max(12, int(self.fps)),
            seed=103,
        )
        anchor_cfg = get_video_host_config(head_yaw=0.04, body_yaw=0.03, light_angle=-135.0)
        self.anchor_char = PuppetCharacter(scale_factor=640, config=anchor_cfg, use_gl=True)
        self.anchor_char.x = 405.0
        self.anchor_char.y = 760.0

        # Beat anchors locked cleanly to scene_3_timeline.json + WAV silence valleys
        b2_ev = self.timeline.schedule_on_phrase("b2_balance", "इसका फायदा ये", lead_sec=0.07)
        b3_ev = self.timeline.schedule_on_phrase("b3_curves", "और equation का", lead_sec=0.07)
        b4_ev = self.timeline.schedule_on_phrase("b4_lin_alg", "लेकिन जब एक", lead_sec=0.07)

        self.t_b1 = 0.0
        self.t_b2 = float(b2_ev.start_time)   # ~24.49s (silence 23.65 -> 24.48s)
        self.t_b3 = float(b3_ev.start_time)   # ~44.25s (silence 43.30 -> 44.28s)
        self.t_b4 = float(b4_ev.start_time)   # ~66.93s (silence 65.95 -> 67.08s)
        self.t_end = self.meta["total_s"]     # 93.73s (93.18s + 0.55s pad)

        # Internal phrase anchors verified against scene_3_clean.wav speech bursts
        self.t_q = 6.50                       # "अगर बीच का कोई number ही गायब हो"
        self.t_alg_head = 11.45               # "यहीं पर काम आता है Algebra"
        self.t_x = 12.22                      # "...है Algebra" (x replaces ?)
        self.t_xy = 21.15                     # "x या y जैसे symbols रख देते हैं" (x@21.50)

        self.t_b2_step2 = 28.75               # "उल्टा चलकर..."
        self.t_b2_sol = 39.15                 # "बिल्कुल वही value ढूँढ सकें"
        self.t_b2_bal_start = 39.20           # equilibrium seek -> locks on "balance हो जाए" (42.50s)

        self.t_b3_lin_start = 49.65           # "एक linear equation हमेशा सीधी line"
        self.t_b3_rate_start = 53.30          # "input बराबर बढ़ाने पर output..."
        self.t_b3_rate_end = 57.95
        self.t_b3_quad_start = 58.55          # "quadratic equation में x का square"
        self.t_b3_ball_start = 62.25          # "हवा में फेंकी गई ball के रास्ते जैसा curved graph"

        self.t_b4_space = 74.15               # "तब maths आगे बढ़ती है multi-dimensional spaces की तरफ"
        self.t_b4_la_head = 78.55             # "और यहीं शुरू होता है Linear Algebra"
        self.t_b4_mat_in = 81.55              # "इसमें हम matrices और vectors का use करते हैं"
        self.t_b4_shear_start = 86.50         # "...और space में होने वाली exact transformations"

        # ── Beat 1 Formulas (100% pure Typst math font + per-symbol studio accents) ──
        self.f_known = Formula(r"$45 \times 60 = 2700$", font_size=80, color=STUDIO_INK_PRIMARY)
        self.f_qmark = Formula(r"$45 \times \: ? \; = 2700$", font_size=80, color=STUDIO_INK_PRIMARY).set_symbol_color(3, STUDIO_CORAL)
        self.f_xvar = Formula(r"$45 \times x = 2700$", font_size=80, color=STUDIO_INK_PRIMARY).set_symbol_color(3, STUDIO_GLACIER)
        self.f_xy_pair = (
            Formula(r"$x , \quad y$", font_size=64, color=STUDIO_INK_DIM)
            .set_symbol_color(0, STUDIO_GLACIER)
            .set_symbol_color(2, STUDIO_IRIS)
        )

        self.b1_q_bounds = self.f_qmark.get_bounds_of_color("#E87276")
        self.b1_x_bounds = self.f_xvar.get_bounds_of_color("#68C6DE")

        # ── Beat 2 Algebraic Rearrangement Formulas (pure Typst math font) ──
        self.f_b2_s1 = Formula(r"$45 \times x = 2700$", font_size=56, color=STUDIO_INK_PRIMARY).set_symbol_color(3, STUDIO_GLACIER)
        self.f_b2_s2 = Formula(r"$x = \frac{2700}{45}$", font_size=56, color=STUDIO_INK_PRIMARY).set_symbol_color(0, STUDIO_GLACIER)
        self.f_b2_s3 = Formula(r"$x = 60$", font_size=60, color=STUDIO_AMBER).set_symbol_color(0, STUDIO_GLACIER)
        self.f_pan_lhs = Formula(r"$45 x$", font_size=42, color=STUDIO_GLACIER)
        self.f_pan_rhs = Formula(r"$2700$", font_size=42, color=STUDIO_AMBER)

        # ── Beat 3 Open Gridless LineGraph ──
        self.lin_x_max = -4.5
        self.quad_x_max = -4.5
        self.graph = LineGraph(
            x=0,
            y=74,
            width=940,
            height=565,
            series=[
                {
                    "func": lambda x: (2.0 * x) if x <= self.lin_x_max else float("nan"),
                    "color": STUDIO_GLACIER,
                    "name": "Linear",
                    "fill": False,
                    "formula": r"y = 2x",
                    "formula_size": 36,
                },
                {
                    "func": lambda x: (x ** 2) if x <= self.quad_x_max else float("nan"),
                    "color": STUDIO_AMBER,
                    "name": "Quadratic",
                    "fill": False,
                    "formula": r"y = x^2",
                    "formula_size": 36,
                },
            ],
            x_min=-4,
            x_max=4,
            y_min=-8,
            y_max=16,
            x_step=1,
            y_step=4,
            xticks=[-4, -3, -2, -1, 0, 1, 2, 3, 4],
            yticks=[-8, -4, 0, 4, 8, 12, 16],
            axis_width=4.0,
            axis_color=STUDIO_AXIS,
            line_width=4.6,
            tick_font_size=30,
            show_formula=False,
        )
        self.gcam = _GraphCam(self.pixel_cx, self.pixel_cy, self.scale)

        # ── Beat 4 Linear Algebra Matrix & VectorField ──
        self.f_mv_left = (
            Formula(r"$x , \quad y$", font_size=58, color=STUDIO_INK_DIM)
            .set_symbol_color(0, STUDIO_GLACIER)
            .set_symbol_color(2, STUDIO_CORAL)
        )
        self.f_mv_right = (
            Formula(r"$z , \quad w$", font_size=58, color=STUDIO_INK_DIM)
            .set_symbol_color(0, STUDIO_IRIS)
            .set_symbol_color(2, STUDIO_AMBER)
        )
        self.f_matrix_id = (
            Formula(r'mat(delim: "[", 1, 0; 0, 1)', font_size=78, color=STUDIO_INK_HERO)
            .set_symbol_color(0, STUDIO_INK_DIM)
            .set_symbol_color(3, STUDIO_INK_DIM)
        )
        self.f_matrix = (
            Formula(r'mat(delim: "[", 1, 1; 0, 1)', font_size=78, color=STUDIO_INK_HERO)
            .set_symbol_color(0, STUDIO_INK_DIM)
            .set_symbol_color(2, STUDIO_AMBER)
            .set_symbol_color(3, STUDIO_INK_DIM)
        )
        self.b4_shear_bounds = self.f_matrix.get_bounds_of_color("#EEBA62")
        self.f_basis_i = Formula("bold(hat(i))", font_size=36, color=STUDIO_GLACIER)
        self.f_basis_j = Formula("bold(hat(j))", font_size=36, color=STUDIO_AMBER)
        self.v_field = VectorField(
            func=lambda x, y: (x / 400.0, y / 400.0),
            x_range=(-220, 220, 88),
            y_range=(-160, 160, 80),
            color=STUDIO_SAPPHIRE,
            color_tip=STUDIO_GLACIER,
            arrow_scale=1.32,
            normalize=True,
            stroke=3.2,
        )

        # Export passive SFX cues aligned to true WAV speech triggers
        self.timeline.log_cue(0.25, "sfx", "sfx_known_eq", label="Known arithmetic equation reveals")
        self.timeline.log_cue(self.t_q, "sfx", "sfx_missing_gap", label="60 turns into pulsing ?")
        self.timeline.log_cue(self.t_x, "sfx", "sfx_algebra_x", label="? becomes cyan x symbol")
        self.timeline.log_cue(self.t_xy, "sfx", "sfx_xy_pair", label="x, y variable pill arrives")
        self.timeline.log_cue(self.t_b2, "sfx", "sfx_balance_scale", label="Equation balance & reverse solve")
        self.timeline.log_cue(42.20, "sfx", "sfx_equilibrium_lock", label="Fulcrum snaps level at x = 60")
        self.timeline.log_cue(self.t_b3_lin_start, "sfx", "sfx_linear_beam", label="Linear y = 2x traces")
        self.timeline.log_cue(self.t_b3_quad_start, "sfx", "sfx_parabola_launch", label="Quadratic y = x^2 arcs across axes")
        self.timeline.log_cue(self.t_b4_mat_in, "sfx", "sfx_matrix_emerge", label="2x2 matrix opens on matrices cue")
        self.timeline.log_cue(self.t_b4_shear_start, "sfx", "sfx_space_shear", label="Matrix shear warps vector field")
        save_scene_cues(self, scene_num=3)

    def _draw_heading(self, title: str, alpha: float, color=STUDIO_INK_HERO, accent=STUDIO_GLACIER) -> None:
        if alpha <= 0.01:
            return
        a = clamp01(alpha)
        sc = self.scale
        cx, cy = int(self.pixel_cx), int(112 * sc)
        # Editorial display lockup: soft atmospheric halo + crisp headline + faded accent bar
        draw_studio_glow_circle(self.screen.canvas, cx, cy, 240.0 * sc, accent[:3], alpha=0.11 * a)
        if " vs " in title:
            left_raw, right_raw = title.split(" vs ", 1)
            left_p, right_p = left_raw.strip(), right_raw.strip()
            gap = 20.0 * sc
            w_l = self.font_head.measure(left_p)[0]
            w_vs = self.font_head_vs.measure("vs")[0]
            w_r = self.font_head.measure(right_p)[0]
            tot_w = w_l + w_vs + w_r + gap * 2.0
            sx = cx - tot_w * 0.5
            sh_off = (0, max(1, int(3 * sc)))
            self.screen.draw_text(
                left_p, (int(sx), cy), font=self.font_head, color=color, alpha=a, anchor="midleft",
                shadow=True, shadow_offset=sh_off, shadow_color=(0, 0, 0), shadow_alpha=0.58,
            )
            self.screen.draw_text(
                "vs", (int(sx + w_l + gap), int(cy + 6.0 * sc)), font=self.font_head_vs, color=STUDIO_INK_DIM, alpha=a * 0.92, anchor="midleft",
                shadow=True, shadow_offset=sh_off, shadow_color=(0, 0, 0), shadow_alpha=0.45,
            )
            self.screen.draw_text(
                right_p, (int(sx + w_l + gap * 2.0 + w_vs), cy), font=self.font_head, color=color, alpha=a, anchor="midleft",
                shadow=True, shadow_offset=sh_off, shadow_color=(0, 0, 0), shadow_alpha=0.58,
            )
        else:
            self.screen.draw_text(
                title,
                (cx, cy),
                font=self.font_head,
                color=color,
                alpha=a,
                anchor="center",
                shadow=True,
                shadow_offset=(0, max(1, int(3 * sc))),
                shadow_color=(0, 0, 0),
                shadow_alpha=0.58,
            )
        draw_faded_divider(
            self.screen.canvas,
            cx - 160.0 * sc,
            cy + 52.0 * sc,
            cx + 160.0 * sc,
            color=accent,
            alpha=0.48 * a,
            width=max(1.2, 1.8 * sc),
            glow_color=accent,
        )

    def _stage_zoom_at(self, t_sec: float) -> float:
        """Subtle C1-continuous optical lens push-in on non-presenter diagram beats."""
        if self.t_x <= t_sec < self.t_b2:
            u = ease_io(sec_window(t_sec, self.t_x, self.t_b2 - self.t_x - 0.8))
            u_out = 1.0 - ease_io(sec_window(t_sec, self.t_b2 - 0.65, 0.65))
            return 1.0 + 0.055 * u * u_out
        if self.t_b2 <= t_sec < self.t_b3:
            u = ease_io(sec_window(t_sec, self.t_b2_bal_start - 1.2, 4.2))
            u_out = 1.0 - ease_io(sec_window(t_sec, self.t_b3 - 0.65, 0.65))
            return 1.0 + 0.025 * u * u_out
        if t_sec >= self.t_b4_shear_start:
            u = ease_io(sec_window(t_sec, self.t_b4_shear_start, 6.2))
            return 1.0 + 0.032 * u
        return 1.0

    def _draw_highlight_bracket(self, fx: float, fy: float, bounds, color, alpha: float, pulse: float = 0.0) -> None:
        """Draw modern glassmorphic highlight token around ``get_bounds_of_color()`` (1080p canonical space)."""
        if not bounds or alpha <= 0.01:
            return
        bx, by, bw, bh = bounds
        pad = 16.0 + 3.5 * pulse
        rx = fx + bx - pad
        ry = fy + by - pad
        rw = bw + pad * 2.0
        rh = bh + pad * 2.0
        a = clamp01(alpha)
        draw_sdf_card_to_canvas(
            self.screen.canvas,
            rx,
            ry,
            rw,
            rh,
            14.0,
            bg_color=(18, 22, 32, int(round(46 * a))),
            border_color=(216, 224, 240, int(round(155 * a))),
            border_width=1.6,
            glow_pad=0,
            glow_color=color[:3],
            glow_alpha=0.14 * a,
            glow_width=8.0,
            gradient=(
                (int(lerp(24, color[0], 0.36)), int(lerp(28, color[1], 0.36)), int(lerp(40, color[2], 0.36))),
                (16, 20, 30),
            ),
            gradient_angle=135.0,
            top_rim=True,
            specular_border=True,
            inner_bevel=True,
            inner_blooms=(((0.25, 0.22), color[:3], 0.80, 0.16),),
        )

    def _apply_narration_expression(self, t_sec: float) -> None:
        """Drives presenter brows, eyelids, and smile directly from SpeechSyncTrack's sentence-aligned expression track."""
        expr_data = self.speech_track.sample_expression(t_sec)
        self.anchor_char.set_continuous_expression(
            weights=expr_data["weights"],
            smile_bias=expr_data["smile_bias"],
            lock_thinking_arm=True,
        )

    def _draw_beat1_unknowns(self, t_sec: float, frame: int) -> None:
        """0.00s -> 24.49s: Documentary Anchor Split Hook -> Full-Stage Algebra Hero Equation."""
        sc = self.scale
        fps = max(1, int(self.fps))
        a_in = ease_out(sec_window(t_sec, 0.0, 0.6))
        a_out = 1.0 - ease_io(sec_window(t_sec, self.t_b2 - 0.55, 0.55))
        vis = a_in * a_out
        if vis <= 0.01:
            return

        # Clean display headline on "यहीं पर काम आता है Algebra" (~11.45s)
        head_a = ease_out(sec_window(t_sec, self.t_alg_head, 0.55)) * vis
        self._draw_heading("ALGEBRA", head_a, color=STUDIO_INK_HERO, accent=STUDIO_GLACIER)

        t_q = self.t_q
        t_x = self.t_x
        # Anchor hosts Beat 1 opening hook (0.0s -> 13.0s) on the left while hero math opens on the right,
        # then smoothly hands full center stage (CX=960) to the Algebra reveal as 'x' locks in.
        glow_col = STUDIO_CORAL if (t_q <= t_sec < t_x) else STUDIO_GLACIER
        anchor_exit_u = ease_io(sec_window(t_sec, t_x - 0.22, 0.95))
        anchor_vis = vis * ease_out(sec_window(t_sec, 0.0, 0.55)) * (1.0 - anchor_exit_u)
        eq_cx_log = lerp(1260.0, self.CX, ease_io(sec_window(t_sec, t_x - 0.08, 1.00)))
        xy_shift_u = ease_io(sec_window(t_sec, self.t_xy - 0.20, 0.55))
        eq_cy_log = lerp(self.CY, self.CY - 42.0, xy_shift_u)

        if anchor_vis > 0.01:
            ax_log = lerp(405.0, 315.0, anchor_exit_u)
            self.anchor_char.x = ax_log
            self.anchor_char.y = 760.0
            self.anchor_char.animate_idle(t_sec, thinking_weight=0.0)
            self.anchor_char.set_yaw(head_yaw=0.04, body_yaw=0.03)
            self._apply_narration_expression(t_sec)
            self.anchor_char.speak_at(t_sec, self.speech_track, intensity=0.98, gestures=True, nod=True, blink=True, yaw_sway=0.07, lock_lower_body=True)
            # Subtle studio rim glow harmonized with Scene 3's obsidian & aurora blooms
            draw_studio_glow_circle(self.screen.canvas, ax_log * sc, 470.0 * sc, 375.0 * sc, STUDIO_SAPPHIRE, alpha=0.09 * anchor_vis)
            draw_studio_glow_circle(self.screen.canvas, (ax_log + 45.0) * sc, 385.0 * sc, 260.0 * sc, glow_col, alpha=0.07 * anchor_vis)
            with self.logical_canvas():
                draw_studio_composited_character(
                    self.anchor_char,
                    self.screen,
                    camera=None,
                    opacity=anchor_vis,
                    saturation=0.84,
                    exposure=0.92,
                    ambient_rgb=(12, 16, 26),
                    ambient_lift=0.22,
                    key_rim_color=glow_col,
                    key_rim_alpha=102,
                    key_rim_offset=(3.2, -0.8),
                    fill_rim_color=STUDIO_SAPPHIRE,
                    fill_rim_alpha=48,
                    fill_rim_offset=(-2.4, -1.0),
                    bottom_fade_frac=0.16,
                    bottom_fade_alpha=175,
                    backdrop_shadow_alpha=110,
                    tint_rgb=(0.97, 0.99, 1.03),
                )

        stage_zoom = self._stage_zoom_at(t_sec)
        canvas = self.screen.canvas
        canvas.save()
        if abs(stage_zoom - 1.0) > 1e-4:
            canvas.translate(self.pixel_cx, self.pixel_cy + 20.0 * sc)
            canvas.scale(stage_zoom, stage_zoom)
            canvas.translate(-self.pixel_cx, -(self.pixel_cy + 20.0 * sc))

        draw_studio_glow_circle(canvas, eq_cx_log * sc, eq_cy_log * sc, 290.0 * sc, glow_col, alpha=0.08 * vis)
        if t_sec >= 12.2:
            datum_a = ease_out(sec_window(t_sec, 12.3, 0.7)) * vis
            draw_faded_divider(
                canvas,
                (eq_cx_log - 340.0) * sc,
                (eq_cy_log + 78.0) * sc,
                (eq_cx_log + 340.0) * sc,
                color=STUDIO_AXIS,
                alpha=0.24 * datum_a,
                width=max(1.0, 1.4 * sc),
                glow_color=STUDIO_GLACIER,
            )

        with self.logical_canvas():
            cy = eq_cy_log
            # Phase A (0..6.22s): Known Arithmetic 45 x 60 = 2700 cleanly framed right of anchor
            if t_sec < t_q + 0.22:
                ka = vis * (1.0 - ease_in(sec_window(t_sec, t_q, 0.22)))
                self.f_known.place_centered(eq_cx_log, cy, optical=True)
                self.f_known.opacity = int(255 * ka)
                self.f_known.write(self.screen, frame, int(0.4 * fps), int(0.9 * fps), camera=None, animation_style="spark_trace")

            # Phase B (6.15..12.18s): Missing value '?' with coral-rose glass token chip (clears before x lands)
            if t_q + 0.15 <= t_sec < t_x:
                qa_in = ease_out(sec_window(t_sec, t_q + 0.15, 0.28))
                qa_out = 1.0 - ease_in(sec_window(t_sec, t_x - 0.22, 0.22))
                qa = vis * qa_in * qa_out
                if qa > 0.01:
                    self.f_qmark.place_centered(eq_cx_log, cy, optical=True)
                    fx, fy = self.f_qmark.x, self.f_qmark.y
                    self.f_qmark.opacity = int(255 * qa)
                    self.f_qmark.draw(self.screen, camera=None)
                    pulse = 0.5 + 0.5 * math.sin(t_sec * 5.0)
                    self._draw_highlight_bracket(fx, fy, self.b1_q_bounds, STUDIO_CORAL, qa, pulse=pulse)

            # Phase C (12.18s -> 24.29s): Glacier cerulean 'x' token glides smoothly to dead-center + 'x, y' inset pill
            if t_sec >= t_x - 0.02:
                xa = vis * ease_out(sec_window(t_sec, t_x - 0.02, 0.30))
                self.f_xvar.place_centered(eq_cx_log, cy, optical=True)
                fx, fy = self.f_xvar.x, self.f_xvar.y
                self.f_xvar.opacity = int(255 * xa)
                self.f_xvar.draw(self.screen, camera=None)
                box_in = ease_out(sec_window(t_sec, t_x + 0.22, 0.40))
                self._draw_highlight_bracket(fx, fy, self.b1_x_bounds, STUDIO_GLACIER, xa * box_in)

        # Focused compact inset pill ONLY for the secondary symbol pair "x, y" on "x या y जैसे symbols" (~21.15s)
        if t_sec >= self.t_xy:
            xya = vis * ease_out(sec_window(t_sec, self.t_xy, 0.50))
            pill_cy_px = (eq_cy_log + 185.0) * sc
            # Delicate vertical stem bridging datum line down to secondary variable pill
            stem_p = skia.Path()
            stem_p.moveTo(self.pixel_cx, (eq_cy_log + 82.0) * sc)
            stem_p.lineTo(self.pixel_cx, pill_cy_px - 56.0 * sc)
            draw_luminous_path(canvas, stem_p, STUDIO_GLACIER, base_width=1.4, alpha=0.45 * xya, scale=sc)
            xy_layout = draw_studio_panel(
                self.screen,
                (self.pixel_cx, pill_cy_px),
                (340.0 * sc, 108.0 * sc),
                variant="inset_row",
                accent=STUDIO_IRIS,
                secondary_accent=STUDIO_GLACIER,
                alpha=xya,
                scale=sc,
                pad_y=12.0,
                return_layout=True,
            )
            with self.logical_canvas():
                xy_layout.place_formula(self.f_xy_pair, align="center", valign="center", optical=True)
                self.f_xy_pair.opacity = int(255 * xya)
                self.f_xy_pair.write(self.screen, frame, int(self.t_xy * fps), int(0.70 * fps), camera=None, animation_style="spark_trace")

        canvas.restore()

    def _draw_beat2_balance_solve(self, t_sec: float, frame: int) -> None:
        """24.29s -> 42.82s: Asymmetric Layout — Left Focused Glass Card + Right Open Equilibrium Scale."""
        sc = self.scale
        fps = max(1, int(self.fps))
        a_in = ease_out(sec_window(t_sec, self.t_b2, 0.55))
        a_out = 1.0 - ease_io(sec_window(t_sec, self.t_b3 - 0.55, 0.55))
        vis = a_in * a_out
        if vis <= 0.01:
            return

        self._draw_heading("SOLVING EQUATIONS", vis, color=STUDIO_INK_HERO, accent=STUDIO_GLACIER)
        canvas = self.screen.canvas

        settle_u = ease_io(sec_window(t_sec, self.t_b2_bal_start, 3.15))
        eq_locked = settle_u > 0.90
        beam_col = STUDIO_SAGE if eq_locked else STUDIO_GLACIER

        # Left side: ONE focused obsidian-slate glass card aligned to optical body zone below heading
        left_cx_log, left_cy_log = 475.0, 578.0
        card_layout = draw_studio_panel(
            self.screen,
            (left_cx_log * sc, left_cy_log * sc),
            (560.0 * sc, 590.0 * sc),
            variant="glass_card",
            accent=beam_col,
            secondary_accent=STUDIO_AMBER if eq_locked else STUDIO_SAPPHIRE,
            eyebrow="STEP-BY-STEP",
            title="Isolate Unknown",
            header_align="left",
            show_divider=True,
            alpha=vis,
            scale=sc,
            return_layout=True,
        )
        sol_row_h = 108.0
        cy_s1, cy_s2, cy_s3 = card_layout.stack_centers_logical(
            [self.f_b2_s1.get_size()[1], self.f_b2_s2.get_size()[1], sol_row_h],
            gap=34.0,
            min_margin_y=14.0,
        )

        # Nested 'inset_row' solution bar automatically centered for its single formula
        sol_layout = None
        if t_sec >= self.t_b2_sol:
            s3_a = ease_out(sec_window(t_sec, self.t_b2_sol, 0.50)) * vis
            sol_layout = draw_studio_panel(
                self.screen,
                (left_cx_log * sc, cy_s3 * sc),
                (464.0 * sc, sol_row_h * sc),
                variant="inset_row",
                accent=STUDIO_AMBER,
                secondary_accent=STUDIO_SAGE if eq_locked else None,
                alpha=s3_a,
                scale=sc,
                pad_y=12.0,
                return_layout=True,
            )

        with self.logical_canvas():
            if t_sec >= self.t_b2 + 0.2:
                card_layout.place_formula(self.f_b2_s1, align="center", cy_logical=cy_s1, optical=True)
                self.f_b2_s1.opacity = int(255 * vis)
                self.f_b2_s1.write(self.screen, frame, int((self.t_b2 + 0.2) * fps), int(0.65 * fps), camera=None, animation_style="spark_trace")

            if t_sec >= self.t_b2_step2:
                card_layout.place_formula(self.f_b2_s2, align="center", cy_logical=cy_s2, optical=True)
                self.f_b2_s2.opacity = int(255 * vis)
                self.f_b2_s2.write(self.screen, frame, int(self.t_b2_step2 * fps), int(0.70 * fps), camera=None, animation_style="spark_trace")

            if t_sec >= self.t_b2_sol and sol_layout is not None:
                sol_layout.place_formula(self.f_b2_s3, align="center", valign="center", optical=True)
                self.f_b2_s3.opacity = int(255 * vis)
                self.f_b2_s3.write(self.screen, frame, int(self.t_b2_sol * fps), int(0.70 * fps), camera=None, animation_style="spark_trace")

        # Right side: Sculpted Precision Studio Balance Instrument
        scale_u = ease_out(sec_window(t_sec, self.t_b2 + 1.2, 0.8))
        if scale_u > 0.01:
            sa = scale_u * vis
            fcx = 1355.0 * sc
            fcy = 485.0 * sc
            tilt_deg = (12.0 * math.sin((t_sec - self.t_b2) * 1.9)) * (1.0 - settle_u)
            tilt_rad = math.radians(tilt_deg)

            stage_zoom = self._stage_zoom_at(t_sec)
            canvas.save()
            if abs(stage_zoom - 1.0) > 1e-4:
                canvas.translate(fcx, fcy + 30.0 * sc)
                canvas.scale(stage_zoom, stage_zoom)
                canvas.translate(-fcx, -(fcy + 30.0 * sc))

            draw_studio_glow_circle(canvas, fcx, fcy, 270.0 * sc, beam_col, alpha=0.17 * sa)

            # Sculpted central pillar & base plinth (metallic pewter gradient)
            base_y = fcy + 204.0 * sc
            col_w = 7.0 * sc
            col_shader = skia.GradientShader.MakeLinear(
                points=[(fcx - col_w, fcy), (fcx + col_w, fcy)],
                colors=[to_skia((72, 82, 102), int(235 * sa)), to_skia((156, 168, 194), int(245 * sa)), to_skia((66, 76, 96), int(235 * sa))],
                positions=[0.0, 0.45, 1.0],
            )
            canvas.drawRoundRect(
                skia.Rect.MakeLTRB(fcx - col_w * 0.5, fcy, fcx + col_w * 0.5, base_y),
                3.0 * sc, 3.0 * sc, skia.Paint(Shader=col_shader, AntiAlias=True),
            )
            draw_sdf_card_to_canvas(
                canvas,
                fcx - 134.0 * sc,
                base_y - 4.0 * sc,
                268.0 * sc,
                16.0 * sc,
                8.0 * sc,
                bg_color=(36, 44, 62, int(230 * sa)),
                border_color=(196, 208, 232, int(145 * sa)),
                border_width=1.2 * sc,
                glow_pad=0,
                gradient=((52, 60, 82), (24, 29, 42)),
                gradient_angle=90.0,
                top_rim=True,
                specular_border=True,
            )

            # Tapered precision balance beam with luminous gradient & pivot collar
            half_b = 268.0 * sc
            p_l = (fcx - half_b * math.cos(tilt_rad), fcy - half_b * math.sin(tilt_rad))
            p_r = (fcx + half_b * math.cos(tilt_rad), fcy + half_b * math.sin(tilt_rad))
            nx_b, ny_b = -math.sin(tilt_rad), math.cos(tilt_rad)
            beam_poly = skia.Path()
            beam_poly.moveTo(p_l[0] - nx_b * 2.4 * sc, p_l[1] - ny_b * 2.4 * sc)
            beam_poly.lineTo(fcx - nx_b * 6.0 * sc, fcy - ny_b * 6.0 * sc)
            beam_poly.lineTo(p_r[0] - nx_b * 2.4 * sc, p_r[1] - ny_b * 2.4 * sc)
            beam_poly.lineTo(p_r[0] + nx_b * 2.4 * sc, p_r[1] + ny_b * 2.4 * sc)
            beam_poly.lineTo(fcx + nx_b * 6.0 * sc, fcy + ny_b * 6.0 * sc)
            beam_poly.lineTo(p_l[0] + nx_b * 2.4 * sc, p_l[1] + ny_b * 2.4 * sc)
            beam_poly.close()
            beam_ramp = (
                (STUDIO_GLACIER, STUDIO_SAGE, STUDIO_AMBER)
                if eq_locked
                else (STUDIO_GLACIER, STUDIO_SAPPHIRE, STUDIO_AMBER)
            )
            beam_shader = skia.GradientShader.MakeLinear(
                points=[p_l, p_r],
                colors=[to_skia(c, int(230 * sa)) for c in beam_ramp],
                positions=[0.0, 0.5, 1.0],
            )
            canvas.drawPath(beam_poly, skia.Paint(Shader=beam_shader, AntiAlias=True))

            bp = skia.Path()
            bp.moveTo(p_l[0], p_l[1])
            bp.lineTo(p_r[0], p_r[1])
            draw_luminous_gradient_path(canvas, bp, p_l, p_r, beam_ramp, base_width=2.8, alpha=0.85 * sa, scale=sc)

            # Metallic pivot hub & equilibrium lock ring
            canvas.drawCircle(fcx, fcy, 15.0 * sc, skia.Paint(AntiAlias=True, Color=to_skia((26, 32, 46), int(245 * sa))))
            canvas.drawCircle(fcx, fcy, 15.0 * sc, skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=2.2 * sc, Color=to_skia(STUDIO_SAGE if eq_locked else (196, 208, 232), int(220 * sa))))
            canvas.drawCircle(fcx, fcy, 7.0 * sc, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_AMBER if eq_locked else STUDIO_INK_HERO, int(255 * sa))))

            # Frosted glass pan cradles holding 45x (Glacier) and 2700 (Champagne Amber)
            for px, py, frm, pcol in ((p_l[0], p_l[1], self.f_pan_lhs, STUDIO_GLACIER), (p_r[0], p_r[1], self.f_pan_rhs, STUDIO_AMBER)):
                pan_y = py + 102.0 * sc
                rope = skia.Path()
                rope.moveTo(px, py)
                rope.lineTo(px - 62.0 * sc, pan_y)
                rope.moveTo(px, py)
                rope.lineTo(px + 62.0 * sc, pan_y)
                draw_luminous_path(canvas, rope, pcol, base_width=1.6, alpha=0.72 * sa, scale=sc)

                pan_w_px, pan_h_px = 166.0 * sc, 78.0 * sc
                pan_layout = draw_studio_panel(
                    self.screen,
                    (px, pan_y + pan_h_px * 0.5),
                    (pan_w_px, pan_h_px),
                    variant="inset_row",
                    accent=pcol,
                    alpha=sa,
                    scale=sc,
                    pad_y=8.0,
                    return_layout=True,
                )
                with self.logical_canvas():
                    pan_layout.place_formula(frm, align="center", valign="center", optical=True)
                    frm.opacity = int(255 * sa)
                    frm.draw(self.screen, camera=None)

            canvas.restore()

    def _draw_beat3_curves(self, t_sec: float) -> None:
        """42.82s -> 65.73s: OPEN STAGE gridless LineGraph — axes establish first, curves trace, then callout pins land strictly on drawn segments."""
        sc = self.scale
        a_in = ease_out(sec_window(t_sec, self.t_b3, 0.55))
        a_out = 1.0 - ease_io(sec_window(t_sec, self.t_b4 - 0.55, 0.55))
        vis = a_in * a_out
        if vis <= 0.01:
            return

        self._draw_heading("LINEAR  vs  QUADRATIC", vis, color=STUDIO_INK_HERO, accent=STUDIO_AMBER if t_sec >= self.t_b3_quad_start else STUDIO_GLACIER)
        draw_studio_glow_circle(self.screen.canvas, self.pixel_cx, self.pixel_cy + 50.0 * sc, 340.0 * sc, STUDIO_SAPPHIRE, alpha=0.06 * vis)

        # 1. Establish coordinate axes smoothly right as Beat 3 enters (44.35s -> 45.70s)
        axes_u = ease_out(sec_window(t_sec, self.t_b3 + 0.10, 1.35))
        # 2. Sweep y = 2x left-to-right cleanly on "एक linear equation हमेशा सीधी line बनाती है" (49.65s -> 52.85s)
        lin_u = ease_io(sec_window(t_sec, self.t_b3_lin_start, 3.2))
        self.lin_x_max = lerp(-4.0, 4.0, lin_u) if t_sec >= self.t_b3_lin_start else -4.5
        # 3. Sweep y = x^2 left-to-right cleanly on "quadratic equation में x का square होता है" (58.55s -> 61.75s)
        quad_u = ease_io(sec_window(t_sec, self.t_b3_quad_start, 3.2))
        self.quad_x_max = lerp(-4.0, 4.0, quad_u) if t_sec >= self.t_b3_quad_start else -4.5

        self.graph.progress = clamp01(axes_u)
        with self.screen.save_layer_alpha(int(255 * vis)):
            self.graph.draw(self.screen, camera=self.gcam)

        canvas = self.screen.canvas
        # Luminous leading tracer bead while y = 2x sweeps across the axes
        if self.t_b3_lin_start <= t_sec <= self.t_b3_lin_start + 3.35 and -4.0 <= self.lin_x_max <= 4.0:
            tip_a = vis * (1.0 - ease_in(sec_window(t_sec, self.t_b3_lin_start + 3.05, 0.30)))
            twx, twy = self.graph.coords_to_world(self.lin_x_max, 2.0 * self.lin_x_max)
            tpx, tpy = self.gcam.transform(twx, twy)
            draw_studio_glow_circle(canvas, tpx, tpy, 26.0 * sc, STUDIO_GLACIER, alpha=0.85 * tip_a)
            canvas.drawCircle(tpx, tpy, 6.5 * sc, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_INK_HERO, int(255 * tip_a))))

        # Luminous leading tracer bead while y = x^2 sweeps across the axes
        if self.t_b3_quad_start <= t_sec <= self.t_b3_quad_start + 3.35 and -4.0 <= self.quad_x_max <= 4.0:
            tip_a = vis * (1.0 - ease_in(sec_window(t_sec, self.t_b3_quad_start + 3.05, 0.30)))
            twx, twy = self.graph.coords_to_world(self.quad_x_max, self.quad_x_max ** 2)
            tpx, tpy = self.gcam.transform(twx, twy)
            draw_studio_glow_circle(canvas, tpx, tpy, 26.0 * sc, STUDIO_AMBER, alpha=0.85 * tip_a)
            canvas.drawCircle(tpx, tpy, 6.5 * sc, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_INK_HERO, int(255 * tip_a))))

        # Doubling projection markers on Linear line aligned to "input बराबर बढ़ाने पर output भी एक fixed rate से बदलता है"
        if self.t_b3_rate_start <= t_sec <= self.t_b3_rate_end + 0.45 and self.lin_x_max >= 2.2:
            pr_in = ease_out(sec_window(t_sec, self.t_b3_rate_start, 0.45))
            pr_out = 1.0 - ease_in(sec_window(t_sec, self.t_b3_rate_end - 0.15, 0.60))
            pa = pr_in * pr_out * vis
            if pa > 0.01:
                for x_val, y_val, lbl, s_dir, s_h in (
                    (1.0, 2.0, "(1, 2)", "up", 24.0),
                    (2.0, 4.0, "(2, 4) — 2x", "up", 44.0),
                ):
                    wx, wy = self.graph.coords_to_world(x_val, y_val)
                    ox, _ = self.graph.coords_to_world(x_val, 0.0)
                    _, oy = self.graph.coords_to_world(0.0, y_val)
                    px, py = self.gcam.transform(wx, wy)
                    px0, py0 = self.gcam.transform(ox, oy)
                    lp = skia.Path()
                    lp.moveTo(px, py0)
                    lp.lineTo(px, py)
                    lp.lineTo(px0, py)
                    draw_luminous_path(canvas, lp, STUDIO_GLACIER, base_width=2.0, alpha=0.65 * pa, scale=sc)
                    draw_curve_callout_pill(
                        self, (wx, wy), lbl, color=STUDIO_GLACIER, font="Oswald", font_size=28.0,
                        stem_height=s_h, progress=pr_in, alpha=pa, camera=self.gcam, direction=s_dir,
                    )

        # Callout label for Linear curve only AFTER the line passes (-3.0, -6.0)
        if self.lin_x_max >= -2.5:
            l_a = ease_out(clamp01((self.lin_x_max + 2.5) / 0.8)) * vis
            wx, wy = self.graph.coords_to_world(-3.0, -6.0)
            draw_curve_callout_pill(
                self, (wx, wy), "y = 2x", color=STUDIO_GLACIER, font="Oswald", font_size=30.0,
                stem_height=22.0, progress=l_a, alpha=l_a, camera=self.gcam, direction="down",
            )

        # Callout label for Quadratic curve ONLY AFTER the parabola passes (2.8, 7.84)
        if self.quad_x_max >= 2.85:
            qa = ease_out(clamp01((self.quad_x_max - 2.85) / 0.65)) * vis
            wx_q, wy_q = self.graph.coords_to_world(2.8, 7.84)
            draw_curve_callout_pill(
                self, (wx_q, wy_q), "y = x²", color=STUDIO_AMBER, font="Oswald", font_size=30.0,
                progress=qa, alpha=qa, camera=self.gcam, direction="up",
            )

        # Ball gliding smoothly along quadratic parabola right on "हवा में फेंकी गई ball के रास्ते जैसा curved graph"
        if t_sec >= self.t_b3_ball_start and self.quad_x_max > -3.2:
            ball_a = ease_out(sec_window(t_sec, self.t_b3_ball_start, 0.35)) * vis
            ball_u = (t_sec - self.t_b3_ball_start) * 0.42
            bx_val = -3.4 + 6.8 * (0.5 - 0.5 * math.cos(ball_u * math.pi))
            if bx_val <= self.quad_x_max:
                bwx, bwy = self.graph.coords_to_world(bx_val, bx_val ** 2)
                box, _ = self.graph.coords_to_world(bx_val, 0.0)
                _, boy = self.graph.coords_to_world(0.0, bx_val ** 2)
                bpx, bpy = self.gcam.transform(bwx, bwy)
                bpx0, bpy0 = self.gcam.transform(box, boy)
                dash_eff = skia.DashPathEffect.Make([6.0 * sc, 6.0 * sc], 0.0)
                gp = skia.Path()
                gp.moveTo(bpx, bpy0)
                gp.lineTo(bpx, bpy)
                gp.lineTo(bpx0, bpy)
                canvas.drawPath(gp, skia.Paint(
                    AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=1.5 * sc,
                    Color=to_skia(STUDIO_AMBER, int(95 * ball_a)), PathEffect=dash_eff,
                ))
                draw_studio_glow_circle(canvas, bpx, bpy, 28.0 * sc, STUDIO_AMBER, alpha=0.80 * ball_a)
                canvas.drawCircle(bpx, bpy, 9.0 * sc, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_AMBER, int(255 * ball_a))))
                canvas.drawCircle(bpx, bpy, 4.0 * sc, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_INK_HERO, int(255 * ball_a))))

    def _draw_beat4_linear_algebra(self, t_sec: float, frame: int) -> None:
        """66.93s -> 93.73s: Multi-variable Anchor -> Centered Vector Space -> Linear Algebra Matrix & Shear."""
        sc = self.scale
        fps = max(1, int(self.fps))
        a_in = ease_out(sec_window(t_sec, self.t_b4, 0.55))
        a_out = 1.0 - ease_io(sec_window(t_sec, self.meta["duration_s"] - 0.15, 0.65))
        vis = a_in * a_out
        if vis <= 0.01:
            return

        canvas = self.screen.canvas

        # Phase 4A (66.93s -> 74.15s): Zero-Sparse-Span Centered Documentary Anchor + Flanking Variable Tokens
        t_space = self.t_b4_space
        if t_sec < t_space + 0.55:
            mv_in = ease_out(sec_window(t_sec, self.t_b4, 0.50))
            mv_out = 1.0 - ease_in(sec_window(t_sec, t_space - 0.15, 0.55))
            mva = vis * mv_in * mv_out
            if mva > 0.01:
                push_u = ease_io(sec_window(t_sec, self.t_b4, t_space - self.t_b4))
                cam_push = lerp(1.00, 1.045, push_u)
                self.anchor_char.x = self.CX
                self.anchor_char.y = 760.0
                self.anchor_char.animate_idle(t_sec, thinking_weight=0.0)
                self.anchor_char.set_yaw(head_yaw=0.0, body_yaw=0.0)
                self._apply_narration_expression(t_sec)
                self.anchor_char.speak_at(
                    t_sec, self.speech_track, intensity=0.98, gestures=True, nod=True, blink=True, yaw_sway=0.06, lock_lower_body=True
                )

                # True cinema lens push-in around presenter eye/chest line (character stays grounded at y=760)
                canvas.save()
                pivot_y_px = 375.0 * sc
                canvas.translate(self.pixel_cx, pivot_y_px)
                canvas.scale(cam_push, cam_push)
                canvas.translate(-self.pixel_cx, -pivot_y_px)

                draw_studio_glow_circle(canvas, self.pixel_cx, 450.0 * sc, 410.0 * sc, STUDIO_IRIS, alpha=0.09 * mva)
                draw_studio_glow_circle(canvas, self.pixel_cx, 375.0 * sc, 270.0 * sc, STUDIO_GLACIER, alpha=0.08 * mva)
                with self.logical_canvas():
                    draw_studio_composited_character(
                        self.anchor_char,
                        self.screen,
                        camera=None,
                        opacity=mva,
                        saturation=0.84,
                        exposure=0.92,
                        ambient_rgb=(12, 16, 26),
                        ambient_lift=0.22,
                        key_rim_color=STUDIO_GLACIER,
                        key_rim_alpha=102,
                        key_rim_offset=(2.8, -0.8),
                        fill_rim_color=STUDIO_IRIS,
                        fill_rim_alpha=52,
                        fill_rim_offset=(-2.4, -1.0),
                        bottom_fade_frac=0.16,
                        bottom_fade_alpha=175,
                        backdrop_shadow_alpha=110,
                        tint_rgb=(0.97, 0.99, 1.03),
                    )

                # Flanking subtle frosted glass chips timed to "कई सारे variables" (~68.6s)
                t_tok = 68.55
                tok_u = ease_out(sec_window(t_sec, t_tok, 0.55))
                if tok_u > 0.01:
                    ta = mva * tok_u
                    l_layout = draw_studio_panel(
                        self.screen,
                        (460.0 * sc, 485.0 * sc),
                        (235.0 * sc, 98.0 * sc),
                        variant="inset_row",
                        accent=STUDIO_GLACIER,
                        secondary_accent=STUDIO_CORAL,
                        alpha=ta,
                        scale=sc,
                        pad_y=10.0,
                        return_layout=True,
                    )
                    r_layout = draw_studio_panel(
                        self.screen,
                        (1460.0 * sc, 485.0 * sc),
                        (235.0 * sc, 98.0 * sc),
                        variant="inset_row",
                        accent=STUDIO_IRIS,
                        secondary_accent=STUDIO_AMBER,
                        alpha=ta,
                        scale=sc,
                        pad_y=10.0,
                        return_layout=True,
                    )
                    with self.logical_canvas():
                        l_layout.place_formula(self.f_mv_left, align="center", valign="center", optical=True)
                        self.f_mv_left.opacity = int(255 * ta)
                        self.f_mv_left.write(self.screen, frame, int(t_tok * fps), int(0.65 * fps), camera=None, animation_style="spark_trace")

                        r_layout.place_formula(self.f_mv_right, align="center", valign="center", optical=True)
                        self.f_mv_right.opacity = int(255 * ta)
                        self.f_mv_right.write(self.screen, frame, int((t_tok + 0.25) * fps), int(0.65 * fps), camera=None, animation_style="spark_trace")

                canvas.restore()

        # Phase 4B (74.15s -> 93.73s): Multi-Dimensional Space Opens -> Heading on "Linear Algebra" (~78.55s) ->
        # Matrix Opens on "matrices और vectors" (~81.55s) -> Space Shears on "exact transformations" (~86.50s -> 92.30s)
        if t_sec >= t_space:
            la_in = ease_out(sec_window(t_sec, t_space, 0.70))
            la = la_in * vis
            head_la = la * ease_out(sec_window(t_sec, self.t_b4_la_head, 0.55))
            self._draw_heading("LINEAR ALGEBRA", head_la, color=STUDIO_INK_HERO, accent=STUDIO_GLACIER)

            shift_u = ease_io(sec_window(t_sec, self.t_b4_mat_in - 0.15, 1.25))
            shear_u = ease_io(sec_window(t_sec, self.t_b4_shear_start, 5.75))

            shear_k = lerp(0.0, 1.0, shear_u)
            # Screen-space Y is inverted relative to math Y: (x, y_scr) -> (x - k*y_scr, y_scr) so +y_math shears RIGHT!
            self.v_field.matrix_transform = (1.0, -shear_k, 0.0, 1.0)

            # Open right-hand spatial VectorField with balanced studio gap even at full shear_k = 1.0
            v_shift_logical = lerp(0.0, -265.0, shift_u)
            field_cx_px = self.pixel_cx - v_shift_logical * sc
            field_cy_px = self.pixel_cy + 42.0 * sc
            field_cam = _FieldCam(self.pixel_cx, field_cy_px, v_shift_logical, sc)

            stage_zoom = self._stage_zoom_at(t_sec)
            canvas.save()
            if abs(stage_zoom - 1.0) > 1e-4:
                canvas.translate(self.pixel_cx, field_cy_px)
                canvas.scale(stage_zoom, stage_zoom)
                canvas.translate(-self.pixel_cx, -field_cy_px)

            draw_studio_glow_circle(canvas, field_cx_px, field_cy_px, 280.0 * sc, STUDIO_SAPPHIRE, alpha=0.10 * la)

            # Sheared holographic coordinate lattice (both vertical & horizontal basis lines, consistent sign!)
            y_lim = 176.0
            x_lim = 220.0
            for k in (-2, -1, 0, 1, 2):
                x_base = k * 88.0
                tx0, ty0 = field_cam.transform(x_base - shear_k * (-y_lim), -y_lim)
                tx1, ty1 = field_cam.transform(x_base - shear_k * y_lim, y_lim)
                col_l = STUDIO_GLACIER if k == 0 else STUDIO_AXIS
                al_l = (118 if k == 0 else 58) * la
                canvas.drawLine(tx0, ty0, tx1, ty1, skia.Paint(AntiAlias=True, Color=to_skia(col_l, int(al_l)), StrokeWidth=(2.0 if k == 0 else 1.2) * sc))
            for k in (-2, -1, 0, 1, 2):
                y_base = k * 80.0
                hx0, hy0 = field_cam.transform(-x_lim - shear_k * y_base, y_base)
                hx1, hy1 = field_cam.transform(x_lim - shear_k * y_base, y_base)
                col_h = STUDIO_AMBER if k == 0 else STUDIO_AXIS
                al_h = (95 if k == 0 else 52) * la
                canvas.drawLine(hx0, hy0, hx1, hy1, skia.Paint(AntiAlias=True, Color=to_skia(col_h, int(al_h)), StrokeWidth=(1.8 if k == 0 else 1.1) * sc))

            # Area-preserving unit parallelogram spanned by basis vectors i_hat=(1,0) & j_hat=(k,1)
            unit_px = 104.0
            p_o = field_cam.transform(0.0, 0.0)
            p_i = field_cam.transform(unit_px, 0.0)
            p_j = field_cam.transform(shear_k * unit_px, -unit_px)
            p_ij = field_cam.transform(unit_px + shear_k * unit_px, -unit_px)
            para_p = skia.Path()
            para_p.moveTo(p_o[0], p_o[1])
            para_p.lineTo(p_i[0], p_i[1])
            para_p.lineTo(p_ij[0], p_ij[1])
            para_p.lineTo(p_j[0], p_j[1])
            para_p.close()
            para_fill = skia.GradientShader.MakeLinear(
                points=[p_o, p_ij],
                colors=[to_skia(STUDIO_GLACIER, int(34 * la)), to_skia(STUDIO_AMBER, int(38 * la))],
                positions=[0.0, 1.0],
            )
            canvas.drawPath(para_p, skia.Paint(Shader=para_fill, AntiAlias=True, Style=skia.Paint.kFill_Style))
            draw_luminous_gradient_path(canvas, para_p, p_o, p_ij, (STUDIO_GLACIER, STUDIO_AMBER), base_width=1.8, alpha=0.68 * la, scale=sc)

            self.v_field.opacity = int(235 * la)
            self.v_field.draw(self.screen, camera=field_cam)

            # Distinct basis vector arrows (i_hat in Glacier, j_hat in Champagne Amber)
            def _draw_basis_arrow(p0, p1, col_rgb) -> None:
                dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                ln = math.hypot(dx, dy)
                if ln < 4.0:
                    return
                ux, uy = dx / ln, dy / ln
                nx, ny = -uy, ux
                hl, hw = 14.0 * sc, 6.8 * sc
                bx, by = p1[0] - ux * hl, p1[1] - uy * hl
                ap = skia.Path()
                ap.moveTo(p0[0], p0[1])
                ap.lineTo(bx, by)
                draw_luminous_path(canvas, ap, col_rgb, base_width=3.6, alpha=la, scale=sc)
                ah = skia.Path()
                ah.moveTo(p1[0], p1[1])
                ah.lineTo(bx + nx * hw, by + ny * hw)
                ah.lineTo(bx - nx * hw, by - ny * hw)
                ah.close()
                canvas.drawPath(ah, skia.Paint(AntiAlias=True, Color=to_skia(col_rgb, int(250 * la))))

            _draw_basis_arrow(p_o, p_i, STUDIO_GLACIER)
            _draw_basis_arrow(p_o, p_j, STUDIO_AMBER)
            canvas.drawCircle(p_o[0], p_o[1], 5.0 * sc, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_INK_HERO, int(245 * la))))

            with self.logical_canvas():
                self.f_basis_i.x = (p_i[0] / sc) - self.f_basis_i.get_width() * 0.5 + 8.0
                self.f_basis_i.y = (p_i[1] / sc) + 14.0
                self.f_basis_i.opacity = int(245 * la)
                self.f_basis_i.draw(self.screen, camera=None)

                self.f_basis_j.x = (p_j[0] / sc) - self.f_basis_j.get_width() - 14.0
                self.f_basis_j.y = (p_j[1] / sc) - self.f_basis_j.get_height() * 0.5 - 12.0
                self.f_basis_j.opacity = int(245 * la)
                self.f_basis_j.draw(self.screen, camera=None)

            # Focused Left Glass Card: Typst 2x2 Matrix morphing Identity [1,0;0,1] -> Shear [1,1;0,1] on "matrices"
            mat_u = ease_out(sec_window(t_sec, self.t_b4_mat_in, 0.65))
            if mat_u > 0.01:
                ma = mat_u * vis
                mat_cx_px = lerp(self.pixel_cx, 495.0 * sc, shift_u)
                mat_cy_px = field_cy_px
                mat_layout = draw_studio_panel(
                    self.screen,
                    (mat_cx_px, mat_cy_px),
                    (470.0 * sc, 480.0 * sc),
                    variant="glass_card",
                    accent=STUDIO_GLACIER,
                    secondary_accent=STUDIO_AMBER if t_sec >= self.t_b4_shear_start - 0.15 else STUDIO_IRIS,
                    eyebrow="LINEAR OPERATOR",
                    title="Transform Matrix",
                    header_align="left",
                    show_divider=True,
                    alpha=ma,
                    scale=sc,
                    pad_y=28.0,
                    return_layout=True,
                )
                t_swap = self.t_b4_shear_start - 0.15
                shear_swap = ease_io(sec_window(t_sec, t_swap, 0.65))
                with self.logical_canvas():
                    if shear_swap < 0.99:
                        mat_layout.place_formula(self.f_matrix_id, align="center", valign="center", optical=True)
                        self.f_matrix_id.opacity = int(255 * ma * (1.0 - shear_swap))
                        if t_sec < t_swap:
                            self.f_matrix_id.write(self.screen, frame, int((self.t_b4_mat_in + 0.15) * fps), int(0.85 * fps), camera=None, animation_style="spark_trace")
                        else:
                            self.f_matrix_id.draw(self.screen, camera=None)
                    if shear_swap > 0.01:
                        mat_layout.place_formula(self.f_matrix, align="center", valign="center", optical=True)
                        self.f_matrix.opacity = int(255 * ma * shear_swap)
                        self.f_matrix.draw(self.screen, camera=None)
                        pulse_m = 0.5 + 0.5 * math.sin((t_sec - t_swap) * 4.5)
                        self._draw_highlight_bracket(
                            self.f_matrix.x,
                            self.f_matrix.y,
                            self.b4_shear_bounds,
                            STUDIO_AMBER,
                            ma * shear_swap,
                            pulse=pulse_m * (1.0 - shear_u * 0.5),
                        )

            canvas.restore()

    def draw(self, frame: int) -> None:
        t_sec = frame / float(max(1, self.fps))
        self.micro_motion(frame)

        draw_void_backdrop(self.screen)
        self.bg_aurora.draw(self.screen, frame)

        if t_sec < self.t_b2:
            self._draw_beat1_unknowns(t_sec, frame)
        elif t_sec < self.t_b3:
            self._draw_beat2_balance_solve(t_sec, frame)
        elif t_sec < self.t_b4:
            self._draw_beat3_curves(t_sec)
        else:
            self._draw_beat4_linear_algebra(t_sec, frame)


if __name__ == "__main__":
    Scene3.run()
