"""Gridnum All of Maths (Phase 4) — Scene 7: Discrete Mathematics, Quantized Steps & Combinatorics."""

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
    draw_luminous_path,
    draw_studio_glow_circle,
    draw_void_backdrop,
    ease_io,
    ease_out,
    ease_overshoot,
    get_video_host_config,
    lerp,
    save_scene_cues,
    sec_window,
    setup_scene_narration,
)
from engine import GameScene
from engine.audio.speech_sync import SpeechSyncTrack
from engine.characters import PuppetCharacter, draw_studio_composited_character
from engine.graphs import BarChart, LineGraph, NetworkTree
from engine.typesetting import Formula
from engine.ui import (
    UIRenderer,
    draw_faded_divider,
    draw_studio_panel,
)


class _GraphCam:
    """Centered camera adapter mapping world origin to screen center at resolution scale."""

    def __init__(self, cx: float, cy: float, zoom: float, pan_x: float = 0.0, pan_y: float = 0.0):
        self.cx = float(cx)
        self.cy = float(cy)
        self.zoom = float(zoom)
        self.base_zoom = float(zoom)
        self.pan_x = float(pan_x)
        self.pan_y = float(pan_y)
        self.screen_w = int(round(cx * 2))
        self.screen_h = int(round(cy * 2))

    def transform(self, x: float, y: float):
        return self.cx + (float(x) - self.pan_x) * self.zoom, self.cy + (float(y) - self.pan_y) * self.zoom


def _cont_wave(t: float) -> float:
    """Smooth continuous analog wave for Discrete vs. Continuous contrast."""
    return 2.15 + 0.92 * math.sin(1.30 * t) + 0.42 * math.cos(2.15 * t)


class Scene7(GameScene):
    """Scene 7 — Discrete Mathematics (Continuous vs. Distinct Computer Steps) & Combinatorics."""

    def setup(self) -> None:
        self.meta = setup_scene_narration(self, scene_num=7, attach_audio=True, include_bridge_pad=True)
        self.enable_micro_motion(preset="cinematic", amplitude=0.65, pause_gain=0.80, camera_drift=False)

        self.ui = UIRenderer(self, use_gl=True)
        self.font_head = self.get_font("Oswald-Bold.ttf", 92)
        self.font_sub = self.get_font("Oswald-Bold.ttf", 44)
        self.font_card_title = self.get_font("Oswald-Bold.ttf", 36)
        self.font_badge = self.get_font("Inter_24pt-Bold.ttf", 26)
        self.font_label = self.get_font("Inter_24pt-Bold.ttf", 24)
        self.font_mono = self.get_font("FiraCode-Bold.ttf", 28)
        self.font_mono_sm = self.get_font("FiraCode-Bold.ttf", 23)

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

        self.depth_specks = [
            {
                "x0": ((i * 197 + 83) % 2100) - 90.0,
                "y0": ((i * 131 + 47) % 1080),
                "depth": 0.18 if (i % 3 == 0) else (0.30 if i % 3 == 1 else 0.44),
                "r": 1.6 + (i % 4) * 0.72,
                "alpha": 0.16 + (i % 5) * 0.04,
                "phase": i * 0.71,
                "col": (STUDIO_GLACIER, STUDIO_SAPPHIRE, STUDIO_INK_HERO, STUDIO_AMBER)[i % 4],
            }
            for i in range(56)
        ]

        # ── Canonical Gridnum Host (Locked Identity + Video Suit Wardrobe) ──
        self.speech_track = SpeechSyncTrack(
            audio_path=self.meta["wav_path"],
            transcript_json=self.meta["timeline_path"],
            fps=max(12, int(self.fps)),
            seed=107,
        )
        anchor_cfg = get_video_host_config(head_yaw=0.04, body_yaw=0.03, light_angle=-135.0)
        self.anchor_char = PuppetCharacter(scale_factor=640, config=anchor_cfg, use_gl=True)

        # ── Beat Anchors Locked to Verified WAV Silence Valleys & Spoken Audio ──
        self.timeline.schedule_on_phrase("b2_combinatorics", "इसी का एक", lead_sec=0.07, fallback_start=25.95)

        self.t_b1 = 0.0
        self.t_b2 = 25.95                     # Real WAV Beat 1->2 valley (25.10 -> 26.10s)
        self.t_end = self.meta["total_s"]     # 55.085s (54.535s + 0.55s pad)

        # Internal phrase cues verified directly against scene_7_clean.wav audio slices & PCM valleys
        self.t_b1_not_cont = 5.05             # "लेकिन हर चीज़ continuous नहीं होती" (4.30 -> 5.00s valley)
        self.t_b1_comp = 12.75                # "क्योंकि digital computers continuous curves को सीधे नहीं समझते" (12.15 -> 12.85s valley)
        self.t_b1_steps = 17.05               # "बल्कि वो information को अलग-अलग, distinct steps में process करते हैं" (16.55 -> 17.10s valley)
        self.t_b1_head = 22.65                # "और यहीं Discrete Mathematics सबसे ज़्यादा काम आती है" (21.75 -> 25.10s)

        self.t_b2_head = 28.05                # "Combinatorics" (~27.6 -> 28.50s)
        self.t_b2_count = 30.50               # "count (30.56s), arrange (31.00s), और combine (31.90s)"
        self.t_b2_tree = 35.35                # Holds complete triad until ~35.2s, then unfolds 3-ary tree over "हर possibility..."
        self.t_b2_pass = 42.90                # "unique passwords बन सकते हैं" (~43.20s)
        self.t_b2_outcomes = 47.90            # "total कितने possible outcomes हो सकते हैं" (~48.30s)

        self.gcam = _GraphCam(self.pixel_cx, self.pixel_cy, self.scale)

        # ── Beat 1: Continuous Wave vs. Quantized Discrete Steps ──
        self.b1_host_graph = LineGraph(
            x=325, y=76, width=520, height=285,
            x_min=0, x_max=5, y_min=0, y_max=4,
            x_step=1, y_step=1,
            xticks=[1, 2, 3, 4], yticks=[1, 2, 3],
            x_label="t", y_label="f(t)",
            label_font_size=26, tick_font_size=22,
            axis_width=3.2, axis_color=STUDIO_AXIS,
            series=[{
                "func": _cont_wave,
                "color": STUDIO_GLACIER, "line_width": 4.4, "fill": True, "fill_alpha": 0.16,
            }],
            resolution=220,
            show_formula=False,
        )

        self.b1_left_graph = LineGraph(
            x=-455, y=95, width=510, height=295,
            x_min=0, x_max=5, y_min=0, y_max=4,
            x_step=1, y_step=1,
            xticks=[1, 2, 3, 4], yticks=[1, 2, 3],
            x_label="t", y_label="f(t)",
            label_font_size=26, tick_font_size=22,
            axis_width=3.2, axis_color=STUDIO_AXIS,
            series=[{
                "func": _cont_wave,
                "color": STUDIO_GLACIER, "line_width": 4.4, "fill": True, "fill_alpha": 0.15,
            }],
            resolution=220,
            show_formula=False,
        )

        sample_xs = [0.25 + i * 0.42 for i in range(12)]
        sample_vals = [round(_cont_wave(xv), 2) for xv in sample_xs]
        self.b1_bar_chart = BarChart(
            x=440, y=42, width=510, height=176,
            values=sample_vals,
            labels=[str(i + 1) for i in range(len(sample_vals))],
            y_min=0.0, y_max=4.0,
            bar_gap=0.22,
            colors=[STUDIO_GLACIER if i % 2 == 0 else STUDIO_SAGE for i in range(len(sample_vals))],
            fill_alpha=0.52,
            show_values=False,
            show_labels=False,
            tick_font_size=20,
            axis_width=3.0,
            axis_color=STUDIO_AXIS,
            tick_color=STUDIO_AXIS,
            tick_label_color=STUDIO_INK_DIM,
        )
        self.b1_bit_rows = [
            f"{int(round(v * 14.0)):06b}" for v in sample_vals
        ]

        # ── Beat 2: Combinatorics Triad, N-ary Tree & Applications ──
        self.f_b2_fact = Formula(r"$n! = n \times (n - 1) \cdots 1$", font_size=28, color=STUDIO_GLACIER)
        self.f_b2_perm = Formula(r"$P(n, r) = \frac{n!}{(n - r)!}$", font_size=26, color=STUDIO_AMBER)
        self.f_b2_comb = Formula(r"$C(n, r) = \binom{n}{r}$", font_size=26, color=STUDIO_SAGE)

        self.comb_tree = NetworkTree.from_n_ary_tree(
            branches_per_level=[3, 3, 3],
            x=-340, y=68, width=810, height=380,
            node_radius=9.5,
            edge_width=2.5,
            node_color=[STUDIO_GLACIER, STUDIO_SAPPHIRE, STUDIO_IRIS, STUDIO_AMBER],
            edge_color=STUDIO_SAPPHIRE,
            directed_edges=False,
            glowing_nodes=True,
            show_signals=True,
            signal_speed=0.65,
            show_labels=False,
        )

        self.f_b2_app_perm = Formula(r"$P(n, r) = \frac{n!}{(n - r)!}$", font_size=24, color=STUDIO_AMBER)
        self.f_b2_app_out = Formula(r"$\text{Outcomes} = 3^3 = 27$", font_size=30, color=STUDIO_SAGE)

        # ── Passive Cue Sheet Logging ──
        self.timeline.log_cue(self.t_b1_not_cont, "sfx", "sfx_discrete_dots", label="Discrete sample points snap onto continuous wave")
        self.timeline.log_cue(self.t_b1_comp, "sfx", "sfx_analog_split", label="Continuous analog curve contrasts with digital processor")
        self.timeline.log_cue(self.t_b1_steps, "sfx", "sfx_quantize_bars", label="Discrete quantized bars and binary packets build")
        self.timeline.log_cue(self.t_b1_head, "sfx", "sfx_discrete_title", label="DISCRETE MATHEMATICS headline ignites")
        self.timeline.log_cue(self.t_b2_head, "sfx", "sfx_combinatorics_title", label="COMBINATORICS headline and counting triad appear")
        self.timeline.log_cue(self.t_b2_tree, "sfx", "sfx_tree_branch", label="3-ary branching tree unfolds 27 possibilities")
        self.timeline.log_cue(self.t_b2_pass, "sfx", "sfx_password_slots", label="Unique password permutation slots cycle")
        self.timeline.log_cue(self.t_b2_outcomes, "sfx", "sfx_outcomes_lock", label="Total possible outcomes counter locks at 27")
        save_scene_cues(self, scene_num=7)

    def _draw_studio_depth(self, t_sec: float) -> None:
        sc = self.scale
        canvas = self.screen.canvas
        w_wrap = 2100.0 * sc
        for spk in self.depth_specks:
            sx = (spk["x0"] * sc + t_sec * 16.0 * spk["depth"] * sc) % w_wrap - 90.0 * sc
            sy = spk["y0"] * sc + math.sin(t_sec * 0.55 + spk["phase"]) * 9.0 * sc
            twinkle = 0.70 + 0.30 * math.sin(t_sec * 1.45 + spk["phase"])
            r_px = spk["r"] * sc
            draw_studio_glow_circle(canvas, sx, sy, r_px * 4.5, spk["col"], alpha=spk["alpha"] * 0.48 * twinkle)
            canvas.drawCircle(sx, sy, r_px, skia.Paint(AntiAlias=True, Color=to_skia(spk["col"], int(255 * spk["alpha"] * twinkle))))

    def _draw_heading(self, title: str, alpha: float, color=STUDIO_INK_HERO, accent=STUDIO_GLACIER) -> None:
        if alpha <= 0.01:
            return
        a = clamp01(alpha)
        sc = self.scale
        cx, cy = int(self.pixel_cx), int(112 * sc)
        draw_studio_glow_circle(self.screen.canvas, cx, cy, 240.0 * sc, accent[:3], alpha=0.11 * a)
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
            cx - 210.0 * sc,
            cy + 52.0 * sc,
            cx + 210.0 * sc,
            color=accent,
            alpha=0.48 * a,
            width=max(1.2, 1.8 * sc),
            glow_color=accent,
        )

    def _draw_host(self, t_sec: float, hx_log: float, opacity: float, rim_color=STUDIO_GLACIER, push_zoom: float = 1.0) -> None:
        if opacity <= 0.01:
            return
        sc = self.scale
        canvas = self.screen.canvas
        expr_data = self.speech_track.sample_expression(t_sec)
        self.anchor_char.set_continuous_expression(
            weights=expr_data["weights"],
            smile_bias=expr_data["smile_bias"],
            lock_thinking_arm=True,
        )
        self.anchor_char.x = hx_log
        self.anchor_char.y = 760.0
        self.anchor_char.animate_idle(t_sec, thinking_weight=0.0)
        is_center = abs(hx_log - self.CX) < 24.0
        self.anchor_char.set_yaw(head_yaw=0.0 if is_center else 0.04, body_yaw=0.0 if is_center else 0.03)
        self.anchor_char.speak_at(
            t_sec,
            self.speech_track,
            intensity=0.96,
            gestures=True,
            nod=True,
            blink=True,
            yaw_sway=0.06,
            lock_lower_body=True,
        )
        draw_studio_glow_circle(canvas, hx_log * sc, 465.0 * sc, 375.0 * sc, STUDIO_SAPPHIRE, alpha=0.09 * opacity)
        draw_studio_glow_circle(canvas, (hx_log + 42.0) * sc, 385.0 * sc, 255.0 * sc, rim_color, alpha=0.075 * opacity)

        canvas.save()
        if abs(push_zoom - 1.0) > 1e-4:
            pivot_y = 375.0 * sc
            canvas.translate(hx_log * sc, pivot_y)
            canvas.scale(push_zoom, push_zoom)
            canvas.translate(-hx_log * sc, -pivot_y)
        with self.logical_canvas():
            draw_studio_composited_character(
                self.anchor_char,
                self.screen,
                camera=None,
                opacity=clamp01(opacity),
                saturation=0.84,
                exposure=0.92,
                ambient_rgb=(12, 16, 26),
                ambient_lift=0.22,
                key_rim_color=rim_color,
                key_rim_alpha=102,
                key_rim_offset=(3.0, -0.8) if hx_log < 900.0 else (2.6, -1.0),
                fill_rim_color=STUDIO_SAPPHIRE,
                fill_rim_alpha=48,
                fill_rim_offset=(-2.4, -1.0),
                bottom_fade_frac=0.16,
                bottom_fade_alpha=175,
                backdrop_shadow_alpha=110,
                tint_rgb=(0.97, 0.99, 1.03),
            )
        canvas.restore()

    def _draw_beat1_discrete(self, t_sec: float) -> None:
        """0.00s -> 25.95s: Continuous Curve -> Sampled Points -> Quantized Computer Steps -> Discrete Mathematics."""
        sc = self.scale
        canvas = self.screen.canvas

        a_in = ease_out(sec_window(t_sec, 0.0, 0.45))
        a_out = 1.0 - ease_io(sec_window(t_sec, 25.25, 0.65))
        vis = a_in * a_out
        if vis <= 0.01:
            return

        # Phase 1A (0.00s -> 13.00s): Host Left Anchor + Right Continuous Curve -> Discrete Sample Points
        if t_sec < self.t_b1_comp + 0.55:
            host_exit = ease_io(sec_window(t_sec, self.t_b1_comp - 0.30, 0.65))
            host_vis = vis * (1.0 - host_exit)
            if host_vis > 0.01:
                hx = lerp(405.0, 305.0, host_exit)
                rim = STUDIO_GLACIER if t_sec < self.t_b1_not_cont else STUDIO_AMBER
                self._draw_host(t_sec, hx, host_vis, rim_color=rim)

            card_out = 1.0 - ease_io(sec_window(t_sec, self.t_b1_comp - 0.15, 0.55))
            ca = vis * card_out
            if ca > 0.01:
                disc_u = ease_io(sec_window(t_sec, self.t_b1_not_cont, 1.35))
                accent_c = STUDIO_AMBER if disc_u > 0.35 else STUDIO_GLACIER
                host_lay = draw_studio_panel(
                    self.screen, (1305.0 * sc, 560.0 * sc), (820.0 * sc, 580.0 * sc),
                    variant="glass_card", accent=accent_c, secondary_accent=STUDIO_SAPPHIRE,
                    eyebrow="DISCRETE REALITY" if disc_u > 0.45 else "CONTINUOUS WORLD",
                    title="Distinct Sample Points" if disc_u > 0.45 else "Smooth Continuous Change",
                    header_align="center", show_divider=True, alpha=ca, scale=sc, pad_y=30.0, return_layout=True,
                )

                self.b1_host_graph.y = host_lay.stack_centers_logical([290.0])[0] - self.CY + 4.0
                self.b1_host_graph.axes_progress = ease_out(sec_window(t_sec, 0.15, 0.70))
                self.b1_host_graph.curve_progress = ease_io(sec_window(t_sec, 0.85, 1.35))
                self.b1_host_graph.opacity = 255
                with self.screen.save_layer_alpha(int(255 * ca * (1.0 - 0.45 * disc_u))):
                    self.b1_host_graph.draw(self.screen, camera=self.gcam)

                # Live tracer orb along continuous curve
                if self.b1_host_graph.curve_progress >= 0.99 and disc_u < 0.70:
                    xt = 0.4 + 4.3 * (0.5 - 0.5 * math.cos(max(0.0, t_sec - 2.15) * 1.1))
                    px_o, py_o = self.gcam.transform(*self.b1_host_graph.coords_to_world(xt, _cont_wave(xt)))
                    oa = ca * (1.0 - disc_u)
                    draw_studio_glow_circle(canvas, px_o, py_o, 24.0 * sc, STUDIO_GLACIER, alpha=0.80 * oa)
                    canvas.drawCircle(px_o, py_o, 6.5 * sc, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_INK_HERO, int(255 * oa))))

                # Discrete sample stems & glowing dots snap onto the wave on "हर चीज़ continuous नहीं होती"
                if disc_u > 0.02:
                    dash = skia.DashPathEffect.Make([5.0 * sc, 5.0 * sc], 0.0)
                    for i in range(9):
                        xv = 0.5 + i * 0.5
                        yv = _cont_wave(xv)
                        su = clamp01((disc_u * 1.35) - i * 0.07)
                        if su <= 0.01:
                            continue
                        sa = ca * ease_out(su)
                        px_b, py_b = self.gcam.transform(*self.b1_host_graph.coords_to_world(xv, 0.0))
                        px_t, py_t = self.gcam.transform(*self.b1_host_graph.coords_to_world(xv, yv))
                        stem = skia.Path()
                        stem.moveTo(px_b, py_b)
                        stem.lineTo(px_t, lerp(py_b, py_t, ease_out(su)))
                        draw_luminous_path(canvas, stem, STUDIO_AMBER, base_width=2.0, alpha=0.58 * sa, scale=sc, path_effect=dash)
                        if su > 0.55:
                            da = sa * clamp01((su - 0.55) / 0.45)
                            draw_studio_glow_circle(canvas, px_t, py_t, 18.0 * sc, STUDIO_AMBER, alpha=0.85 * da)
                            canvas.drawCircle(px_t, py_t, 6.0 * sc, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_INK_HERO, int(255 * da))))

        # Phase 1B (12.60s -> 25.95s): Full-Stage Continuous Analog vs. Digital Discrete BarChart + Binary Steps
        if t_sec >= self.t_b1_comp - 0.15:
            sp_in = ease_out(sec_window(t_sec, self.t_b1_comp - 0.15, 0.55))
            sa = vis * sp_in

            head_a = sa * ease_out(sec_window(t_sec, self.t_b1_head - 0.10, 0.55))
            self._draw_heading("DISCRETE MATHEMATICS", head_a, accent=STUDIO_SAGE)

            # Left Panel: Continuous Analog Wave
            left_lay = draw_studio_panel(
                self.screen, (520.0 * sc, 566.0 * sc), (780.0 * sc, 620.0 * sc),
                variant="glass_card", accent=STUDIO_GLACIER, eyebrow="ANALOG DOMAIN",
                title="Continuous Curve", header_align="center", show_divider=True, alpha=sa, scale=sc,
                pad_y=32.0, return_layout=True,
            )
            self.b1_left_graph.y = left_lay.stack_centers_logical([295.0])[0] - self.CY + 4.0
            self.b1_left_graph.axes_progress = ease_out(sec_window(t_sec, self.t_b1_comp, 0.60))
            self.b1_left_graph.curve_progress = ease_io(sec_window(t_sec, self.t_b1_comp + 0.60, 1.05))
            self.b1_left_graph.opacity = 255
            analog_dim = 1.0 - 0.32 * ease_io(sec_window(t_sec, self.t_b1_steps, 0.80))
            with self.screen.save_layer_alpha(int(255 * sa * analog_dim)):
                self.b1_left_graph.draw(self.screen, camera=self.gcam)

            # Constant-speed forward analog tracer (glides smoothly L->R along t without endpoint pauses)
            t_orb0 = self.t_b1_comp + 1.65
            if t_sec >= t_orb0:
                u_wrap = ((t_sec - t_orb0) / 3.80) % 1.0
                edge_a = min(clamp01(u_wrap / 0.08), clamp01((1.0 - u_wrap) / 0.08))
                xt = lerp(0.18, 4.88, u_wrap)
                px_s, py_s = self.gcam.transform(*self.b1_left_graph.coords_to_world(xt, _cont_wave(xt)))
                oa = sa * analog_dim * ease_out(sec_window(t_sec, t_orb0, 0.25)) * edge_a
                if oa > 0.01:
                    draw_studio_glow_circle(canvas, px_s, py_s, 22.0 * sc, STUDIO_GLACIER, alpha=0.82 * oa)
                    canvas.drawCircle(px_s, py_s, 6.0 * sc, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_INK_HERO, int(255 * oa))))

            # Right Panel: Digital Computer Discrete Steps (BarChart + Quantized Bit Stream)
            r_in = ease_out(sec_window(t_sec, self.t_b1_steps - 0.45, 0.55))
            ra = sa * r_in
            if ra > 0.01:
                right_lay = draw_studio_panel(
                    self.screen, (1400.0 * sc, 566.0 * sc), (780.0 * sc, 620.0 * sc),
                    variant="glass_card", accent=STUDIO_SAGE, secondary_accent=STUDIO_GLACIER,
                    eyebrow="DIGITAL COMPUTER", title="Distinct Discrete Steps",
                    header_align="center", show_divider=True, alpha=ra, scale=sc,
                    pad_y=32.0, return_layout=True,
                )
                bar_slot_cy, bit_box_cy = right_lay.stack_centers_logical([260.0, 84.0], gap=42.0, min_margin_y=20.0)
                self.b1_bar_chart.y = bar_slot_cy - self.CY + 6.0
                self.b1_bar_chart.axes_progress = ease_out(sec_window(t_sec, self.t_b1_steps - 0.35, 0.75))
                self.b1_bar_chart.graph_progress = ease_io(sec_window(t_sec, self.t_b1_steps + 0.40, 1.65))
                self.b1_bar_chart.opacity = 255
                with self.screen.save_layer_alpha(int(255 * ra)):
                    self.b1_bar_chart.draw(self.screen, camera=self.gcam)

                # Binary Packet Stream inset cleanly below BarChart with >= 42px vertical gap
                bit_u = ease_out(sec_window(t_sec, self.t_b1_steps + 1.05, 0.60))
                if bit_u > 0.01:
                    ba = ra * bit_u
                    draw_studio_panel(
                        self.screen, (1400.0 * sc, bit_box_cy * sc), (700.0 * sc, 84.0 * sc),
                        variant="inset_row", accent=STUDIO_SAGE, alpha=ba, scale=sc, pad_y=14.0,
                    )
                    step_shift = int(max(0.0, t_sec - self.t_b1_steps) * 3.0)
                    vis_bits = [self.b1_bit_rows[(k + step_shift) % len(self.b1_bit_rows)] for k in range(4)]
                    bit_line = "  ·  ".join(vis_bits)
                    self.screen.draw_text(
                        bit_line,
                        (int(1400.0 * sc), int(bit_box_cy * sc)),
                        font=self.font_mono_sm,
                        color=STUDIO_SAGE,
                        alpha=ba,
                        anchor="center",
                    )

    def _draw_beat2_combinatorics(self, t_sec: float, frame: int) -> None:
        """25.95s -> 55.085s: Host + Combinatorics Triad -> Branching Tree -> Passwords & Outcomes."""
        sc = self.scale
        fps = max(1, int(self.fps))
        canvas = self.screen.canvas

        a_in = ease_out(sec_window(t_sec, self.t_b2, 0.50))
        a_out = 1.0 - ease_io(sec_window(t_sec, self.meta["duration_s"] - 0.15, 0.65))
        vis = a_in * a_out
        if vis <= 0.01:
            return

        head_a = vis * ease_out(sec_window(t_sec, self.t_b2_head - 0.10, 0.55))
        self._draw_heading("COMBINATORICS", head_a, accent=STUDIO_AMBER)

        # Phase 2A (25.95s -> 35.10s): Left Presenter + Right Count / Arrange / Combine Triad
        if t_sec < self.t_b2_tree + 0.65:
            host_exit = ease_io(sec_window(t_sec, self.t_b2_tree - 0.30, 0.70))
            host_vis = vis * (1.0 - host_exit)
            if host_vis > 0.01:
                hx = lerp(405.0, 305.0, host_exit)
                self._draw_host(t_sec, hx, host_vis, rim_color=STUDIO_AMBER)

            card_in = ease_out(sec_window(t_sec, self.t_b2_head - 0.10, 0.55))
            card_out = 1.0 - ease_io(sec_window(t_sec, self.t_b2_tree - 0.15, 0.55))
            ca = vis * card_in * card_out
            if ca > 0.01:
                tri_lay = draw_studio_panel(
                    self.screen, (1305.0 * sc, 570.0 * sc), (780.0 * sc, 650.0 * sc),
                    variant="glass_card", accent=STUDIO_AMBER, secondary_accent=STUDIO_GLACIER,
                    eyebrow="SYSTEMATIC COUNTING", title="Three Core Operations",
                    header_align="center", show_divider=True, alpha=ca, scale=sc, pad_y=32.0, return_layout=True,
                )
                ys = tri_lay.stack_centers_logical([128.0, 128.0, 128.0], gap=28.0, min_margin_y=20.0)
                ops = [
                    ("01  COUNT", self.f_b2_fact, STUDIO_GLACIER, self.t_b2_count - 0.15),
                    ("02  ARRANGE", self.f_b2_perm, STUDIO_AMBER, self.t_b2_count + 0.40),
                    ("03  COMBINE", self.f_b2_comb, STUDIO_SAGE, self.t_b2_count + 1.28),
                ]
                for idx, (lbl_s, frm, col, st_s) in enumerate(ops):
                    iu = ease_overshoot(sec_window(t_sec, st_s, 0.42))
                    if iu <= 0.01:
                        continue
                    ra = ca * clamp01(iu)
                    cy_i = ys[idx]
                    draw_studio_panel(
                        self.screen, (1305.0 * sc, cy_i * sc), (690.0 * sc, 128.0 * sc),
                        variant="inset_row", accent=col, alpha=ra, scale=sc, pad_y=16.0,
                    )
                    self.screen.draw_text(
                        lbl_s,
                        (int(995.0 * sc), int(cy_i * sc)),
                        font=self.font_badge,
                        color=col,
                        alpha=ra,
                        anchor="midleft",
                    )
                    with self.logical_canvas():
                        fw = frm.get_width()
                        frm.x = 1615.0 - fw
                        frm.y = cy_i - frm.get_optical_center_y()
                        frm.opacity = int(255 * ra)
                        frm.write(self.screen, frame, int(st_s * fps), int(0.50 * fps), camera=None, animation_style="spark_trace")

        # Phase 2B (34.65s -> 55.085s): Branching NetworkTree + Passwords & Total Outcomes
        if t_sec >= self.t_b2_tree - 0.15:
            tr_in = ease_out(sec_window(t_sec, self.t_b2_tree - 0.15, 0.55))
            ta = vis * tr_in

            # Left Hero Card: Exponential N-ary Outcome Tree (1 -> 3 -> 9 -> 27)
            tree_lay = draw_studio_panel(
                self.screen, (620.0 * sc, 570.0 * sc), (960.0 * sc, 650.0 * sc),
                variant="glass_card", accent=STUDIO_GLACIER, secondary_accent=STUDIO_AMBER,
                eyebrow="BRANCHING TREE", title="1  →  3  →  9  →  27  Possibilities",
                header_align="center", show_divider=True, alpha=ta, scale=sc, pad_y=36.0, return_layout=True,
            )
            self.comb_tree.x = -340.0
            self.comb_tree.y = tree_lay.stack_centers_logical([380.0])[0] - self.CY
            self.comb_tree.progress = ease_io(sec_window(t_sec, self.t_b2_tree, 3.40))
            self.comb_tree.time = max(0.0, t_sec - self.t_b2_tree)
            self.comb_tree.opacity = 255
            with self.screen.save_layer_alpha(int(255 * ta)):
                self.comb_tree.draw(self.screen, camera=self.gcam)

            # Right Applications Card: Unique Passwords & Total Possible Outcomes
            app_cx, app_cy = 1465.0, 570.0
            app_lay = draw_studio_panel(
                self.screen, (app_cx * sc, app_cy * sc), (640.0 * sc, 650.0 * sc),
                variant="glass_card", accent=STUDIO_AMBER, secondary_accent=STUDIO_SAGE,
                eyebrow="APPLICATIONS", title="Exact Possibility Counting",
                header_align="center", show_divider=True, alpha=ta, scale=sc, pad_y=32.0, return_layout=True,
            )
            cy1, cy2 = app_lay.stack_centers_logical([222.0, 222.0], gap=28.0, min_margin_y=16.0)

            # Top Inset: Unique Passwords (4 animated permutation slot tiles + P(n,r))
            p_u = ease_out(sec_window(t_sec, self.t_b2_pass - 0.50, 0.55))
            if p_u > 0.01:
                pa = ta * p_u
                draw_studio_panel(
                    self.screen, (app_cx * sc, cy1 * sc), (566.0 * sc, 222.0 * sc),
                    variant="inset_row", accent=STUDIO_AMBER, alpha=pa, scale=sc, pad_y=20.0,
                )
                perms = [
                    ("A", "B", "C", "D"),
                    ("B", "D", "A", "C"),
                    ("C", "A", "D", "B"),
                    ("D", "C", "B", "A"),
                ]
                step_p = int(max(0.0, t_sec - self.t_b2_pass + 1.0) / 0.75) % len(perms)
                cur_letters = perms[step_p]
                slot_y = cy1 - 54.0
                for si, ch in enumerate(cur_letters):
                    sx = app_cx + (si - 1.5) * 68.0
                    draw_studio_panel(
                        self.screen, (sx * sc, slot_y * sc), (50.0 * sc, 50.0 * sc),
                        variant="callout_badge", accent=STUDIO_AMBER, alpha=pa, scale=sc, corner_radius=10.0,
                    )
                    self.screen.draw_text(ch, (int(sx * sc), int(slot_y * sc)), font=self.font_mono, color=STUDIO_INK_HERO, alpha=pa, anchor="center")

                with self.logical_canvas():
                    self.f_b2_app_perm.place_centered(app_cx, cy1 + 42.0, optical=True)
                    self.f_b2_app_perm.opacity = int(255 * pa)
                    self.f_b2_app_perm.write(self.screen, frame, int((self.t_b2_pass - 0.35) * fps), int(0.60 * fps), camera=None, animation_style="spark_trace")

            # Bottom Inset: Possible Outcomes (27 terminal branches counter + Outcomes = 3^3 = 27)
            o_u = ease_out(sec_window(t_sec, self.t_b2_outcomes - 0.45, 0.55))
            if o_u > 0.01:
                oa = ta * o_u
                draw_studio_panel(
                    self.screen, (app_cx * sc, cy2 * sc), (566.0 * sc, 222.0 * sc),
                    variant="inset_row", accent=STUDIO_SAGE, alpha=oa, scale=sc, pad_y=20.0,
                )
                cnt_val = int(round(lerp(1.0, 27.0, ease_out(sec_window(t_sec, self.t_b2_outcomes - 0.35, 1.35)))))
                self.screen.draw_text(
                    f"POSSIBLE OUTCOMES:  {cnt_val}",
                    (int(app_cx * sc), int((cy2 - 38.0) * sc)),
                    font=self.font_badge,
                    color=STUDIO_SAGE,
                    alpha=oa,
                    anchor="center",
                )
                with self.logical_canvas():
                    self.f_b2_app_out.place_centered(app_cx, cy2 + 36.0, optical=True)
                    self.f_b2_app_out.opacity = int(255 * oa)
                    self.f_b2_app_out.write(self.screen, frame, int((self.t_b2_outcomes - 0.20) * fps), int(0.60 * fps), camera=None, animation_style="spark_trace")

    def draw(self, frame: int) -> None:
        t_sec = frame / float(max(1, self.fps))
        self.micro_motion(frame)

        draw_void_backdrop(self.screen)
        self.bg_aurora.draw(self.screen, frame)
        self._draw_studio_depth(t_sec)

        if t_sec < self.t_b2:
            self._draw_beat1_discrete(t_sec)
        else:
            self._draw_beat2_combinatorics(t_sec, frame)


if __name__ == "__main__":
    Scene7.run()
