"""Gridnum All of Maths (Phase 4) — Scene 5: Calculus (Motion, Differential Slope & Integral Riemann Sums)."""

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
    draw_luminous_gradient_path,
    draw_luminous_path,
    draw_studio_glow_circle,
    draw_void_backdrop,
    ease_in,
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
from engine.geometry import AngleArc, Arrow
from engine.graphs import LineGraph, ProjectionLines, RiemannArea, Secant, Tangent
from engine.typesetting import Formula
from engine.ui import (
    UIRenderer,
    draw_curve_callout_pill,
    draw_faded_divider,
    draw_magnifying_loupe,
    draw_studio_panel,
)


class _GraphCam:
    """Centered camera adapter with optional world-pivot zoom and pan."""

    def __init__(self, cx: float, cy: float, base_scale: float, zoom_mul: float = 1.0, pan_x: float = 0.0, pan_y: float = 0.0):
        self.cx = float(cx)
        self.cy = float(cy)
        self.base_zoom = float(base_scale)
        self.zoom = float(base_scale) * float(zoom_mul)
        self.pan_x = float(pan_x)
        self.pan_y = float(pan_y)
        self.screen_w = int(round(cx * 2))
        self.screen_h = int(round(cy * 2))

    def transform(self, x: float, y: float):
        return self.cx + (float(x) - self.pan_x) * self.zoom, self.cy + (float(y) - self.pan_y) * self.zoom


def _s_curve(t: float) -> float:
    """Smooth accelerating distance curve s(t) for Differential Calculus."""
    return 0.26 * (t ** 2) + 0.45 * t + 0.5


def _ds_curve(t: float) -> float:
    """Analytical derivative ds/dt."""
    return 0.52 * t + 0.45


def _fx_cubic(x: float) -> float:
    """Smooth cubic function for gliding tangent rate visualization."""
    return 0.14 * ((x - 2.2) ** 3) + 0.95 * (x - 0.3) + 1.4


def _dfx_cubic(x: float) -> float:
    """Analytical derivative f'(x) of _fx_cubic."""
    return 0.42 * ((x - 2.2) ** 2) + 0.95


def _v_curve(t: float) -> float:
    """Smooth varying speed curve v(t) >= 0 for Integral Calculus & Riemann sums."""
    return 2.6 + 1.45 * math.sin(0.85 * t - 0.35) + 0.28 * t


class Scene5(GameScene):
    """Scene 5 — Calculus: Continuous Motion, Differential Derivative Zoom & Integral Riemann Sums."""

    def setup(self) -> None:
        self.meta = setup_scene_narration(self, scene_num=5, attach_audio=True, include_bridge_pad=True)
        self.enable_micro_motion(preset="cinematic", amplitude=0.65, pause_gain=0.80, camera_drift=False)

        self.ui = UIRenderer(self, use_gl=True)
        self.font_head = self.get_font("Oswald-Bold.ttf", 92)
        self.font_sub = self.get_font("Oswald-Bold.ttf", 44)
        self.font_card_title = self.get_font("Oswald-Bold.ttf", 38)
        self.font_badge = self.get_font("Inter_24pt-Bold.ttf", 26)
        self.font_label = self.get_font("Inter_24pt-Bold.ttf", 24)
        self.font_mono = self.get_font("FiraCode-Bold.ttf", 28)
        self.font_mono_lg = self.get_font("FiraCode-Bold.ttf", 34)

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
            seed=105,
        )
        anchor_cfg = get_video_host_config(head_yaw=0.04, body_yaw=0.03, light_angle=-135.0)
        self.anchor_char = PuppetCharacter(scale_factor=640, config=anchor_cfg, use_gl=True)

        # ── Beat Anchors Locked to scene_5_timeline.json ──
        b2_ev = self.timeline.schedule_on_phrase("b2_differential", "पहले सवाल का", lead_sec=0.07, fallback_start=32.07)
        b3_ev = self.timeline.schedule_on_phrase("b3_derivative_takeaway", "मतलब, derivative", lead_sec=0.07, fallback_start=58.87)
        b4_ev = self.timeline.schedule_on_phrase("b4_integral_area", "अब दूसरे सवाल", lead_sec=0.07, fallback_start=68.27)
        b5_ev = self.timeline.schedule_on_phrase("b5_riemann_infinity", "क्योंकि किसी curved", lead_sec=0.07, fallback_start=95.49)

        self.t_b1 = 0.0
        self.t_b2 = float(b2_ev.start_time)   # ~32.07s
        self.t_b3 = float(b3_ev.start_time)   # ~58.87s
        self.t_b4 = float(b4_ev.start_time)   # ~68.27s
        self.t_b5 = float(b5_ev.start_time)   # ~95.49s
        self.t_end = self.meta["total_s"]     # 119.647s (119.097s + 0.55s pad)

        # Internal phrase & word cues verified against scene_5_timeline.json
        self.t_b1_motion = 6.98               # "लेकिन हमारी physical world रुकी हुई नहीं है"
        self.t_b1_cont = 10.30                # "यहाँ हर चीज़ लगातार motion में है"
        self.t_b1_calc = 15.65                # "इसी बदलाव को समझने के लिए इंसान ने Calculus बनाया"
        self.t_b1_two_q = 20.26               # "ये दो खास सवालों का जवाब देता है"
        self.t_b1_q1 = 23.34                  # "पहला, किसी एक exact time पर change का rate क्या है"
        self.t_b1_q2 = 27.88                  # "और दूसरा, एक time period में total कितना change हुआ है?"

        self.t_b2_curve = 36.00               # "मान लो एक smooth curve..."
        self.t_b2_dist = 40.24                # "जैसे time के साथ cover की गई distance"
        self.t_b2_exact = 42.88               # "तो किसी एक exact time पर उसकी speed कैसे निकालेंगे?"
        self.t_b2_zoom = 47.44                # "इसके लिए हम उस curve पर तब तक zoom in करते हैं"
        self.t_b2_line = 51.20                # "...सीधी line जैसा न दिखने लगे"
        self.t_b2_slope = 53.80               # "और फिर उसका slope निकाल लेते हैं"
        self.t_b2_deriv = 56.34               # "बस, यही है derivative"

        self.t_b3_point = 63.10               # "एक खास point पर change का exact rate"

        self.t_b4_int_head = 74.28            # "तो इसका जवाब Integral Calculus देता है"
        self.t_b4_inv = 77.64                 # "अगर हमें किसी object की बदलती हुई speed पता हो, तो integration, derivative का ही उल्टा तरीका है"
        self.t_b4_dist = 85.26                # "जिससे हम ये निकालते हैं कि उसने total कितनी distance cover की"
        self.t_b4_area = 89.54                # "और इसके लिए हम बस उस curve के नीचे बने पूरे area को calculate कर लेते हैं"

        self.t_b5_gaps = 99.45                # "बीच में थोड़े gaps रह जाते हैं"
        self.t_b5_shrink = 101.80             # "इसलिए Calculus इन rectangles की width को छोटा करते-करते zero की तरफ ले जाता है"
        self.t_b5_inf = 107.10                # "जैसे-जैसे इन पतले rectangles की गिनती infinity की तरफ बढ़ती है"
        self.t_b5_cont = 112.19               # "इनका sum एक continuous integral बन जाता है"
        self.t_b5_exact = 114.90              # "जो इस rough estimate को बिल्कुल exact measurement में बदल देता है"

        self.gcam = _GraphCam(self.pixel_cx, self.pixel_cy, self.scale)

        # ── Beat 1 Formulas & Graphs ──
        self.f_b1_q1 = (
            Formula(r"$\left.\frac{ds}{dt}\right|_{t_0}$", font_size=38, color=STUDIO_INK_HERO)
            .set_symbol_color(0, STUDIO_GLACIER)
            .set_symbol_color(1, STUDIO_GLACIER)
            .set_symbol_color(3, STUDIO_AMBER)
            .set_symbol_color(4, STUDIO_AMBER)
        )
        self.f_b1_q2 = (
            Formula(r"$\int_{t_1}^{t_2} v(t)\,dt$", font_size=38, color=STUDIO_INK_HERO)
            .set_symbol_color(0, STUDIO_AMBER)
            .set_symbol_color(3, STUDIO_GLACIER)
        )
        self.b1_mini_q1 = LineGraph(
            x=-400, y=-50, width=420, height=178,
            x_min=0, x_max=4, y_min=0, y_max=6,
            series=[{"func": lambda x: 0.35 * x * x + 0.4, "color": STUDIO_GLACIER, "line_width": 3.6}],
            show_tick_labels=False, show_labels=False, axis_width=2.6, axis_color=STUDIO_AXIS,
            xticks=[1, 2, 3], yticks=[2, 4],
        )
        self.b1_mini_q2 = RiemannArea(
            func=lambda x: 1.5 + 0.55 * math.sin(1.2 * x) + 0.15 * x,
            a=0.0, b=4.0, n=10, evaluation="midpoint",
            x=400, y=-50, width=420, height=178,
            x_min=0, x_max=4, y_min=0, y_max=3.2,
            color=[STUDIO_AMBER, STUDIO_GLACIER], fill_opacity=140,
            outline_color=STUDIO_AMBER, outline_width=1.4,
            show_curve=True, curve_color=STUDIO_AMBER, curve_width=3.2,
            show_tick_labels=False, show_labels=False, axis_width=2.6, axis_color=STUDIO_AXIS,
            axis_extend_x_right=24,
            xticks=[1, 2, 3, 4], yticks=[1, 2],
        )

        # Full-stage Motion Curve for Beat 1 (15.65s -> 22.80s)
        self.b1_motion_graph = LineGraph(
            x=0, y=72, width=1060, height=540,
            x_min=0, x_max=5, y_min=0, y_max=10,
            x_step=1, y_step=2,
            xticks=[1, 2, 3, 4, 5], yticks=[2, 4, 6, 8],
            x_label="Time (t)", y_label="Change / Position",
            label_font_size=30, tick_font_size=24,
            axis_width=3.8, axis_color=STUDIO_AXIS,
            series=[{
                "func": _s_curve,
                "color": STUDIO_GLACIER, "line_width": 4.8, "fill": True, "fill_alpha": 0.16,
            }],
            resolution=320,
            show_formula=False,
        )

        # ── Beat 2: Differential Calculus Distance-Time Graph + Secant/Tangent ──
        self.b2_t0 = 2.6
        self.b2_secant = Secant(
            series_index=0, x1=self.b2_t0, x2=self.b2_t0 + 1.35,
            color=STUDIO_AMBER, line_width=3.2, dot_radius=6.0,
            show_triangle=True, triangle_color=STUDIO_SAGE, triangle_alpha=0.22,
            show_slope=False, show_dx_dy_labels=False,
        )
        self.b2_tangent = Tangent(
            series_index=0, x_target=self.b2_t0, length=290,
            color=STUDIO_AMBER, line_width=3.4, dot_radius=3.4, dot_color=STUDIO_INK_HERO,
            show_slope=False, show_projections=False,
        )
        self.b2_proj = ProjectionLines(
            series_index=0, x_target=self.b2_t0,
            color=STUDIO_GLACIER, line_width=2.0, dashed=True,
            show_dot=True, dot_radius=6.5, show_coordinates=False,
        )
        self.b2_graph = LineGraph(
            x=-40, y=76, width=1020, height=565,
            x_min=0, x_max=5, y_min=0, y_max=10,
            x_step=1, y_step=2,
            xticks=[1, 2, 3, 4, 5], yticks=[2, 4, 6, 8],
            x_label="Time (t)", y_label="Distance (s)",
            label_font_size=30, tick_font_size=24,
            axis_width=3.8, axis_color=STUDIO_AXIS,
            series=[{
                "func": _s_curve,
                "color": STUDIO_GLACIER, "line_width": 4.8, "fill": False,
            }],
            resolution=480,
            show_formula=False,
        )

        self.f_b2_deriv = (
            Formula(r"$\text{Derivative} \;=\; \lim_{\Delta t \to 0} \frac{\Delta s}{\Delta t} \;=\; \frac{ds}{dt}$", font_size=36, color=STUDIO_INK_HERO)
            .set_symbol_range(0, 10, STUDIO_AMBER)
            .set_symbol_range(24, 29, STUDIO_GLACIER)
        )
        self.f_b2_slope_dt = Formula(r"$dt$", font_size=34, color=STUDIO_GLACIER)
        self.f_b2_slope_ds = Formula(r"$ds$", font_size=34, color=STUDIO_SAGE)

        # ── Beat 3: Derivative Takeaway Smooth Function + Gliding Tangent Vector ──
        self.b3_tangent = Tangent(
            series_index=0, x_target=1.0, length=240,
            color=STUDIO_AMBER, line_width=3.8, dot_radius=7.5, dot_color=STUDIO_INK_HERO,
            show_slope=False, show_projections=True,
        )
        self.b3_graph = LineGraph(
            x=-255, y=74, width=850, height=555,
            x_min=0, x_max=5, y_min=0, y_max=10,
            x_step=1, y_step=2,
            xticks=[1, 2, 3, 4, 5], yticks=[2, 4, 6, 8],
            x_label="x", y_label="f(x)",
            label_font_size=30, tick_font_size=24,
            axis_width=3.8, axis_color=STUDIO_AXIS,
            series=[{
                "func": _fx_cubic,
                "color": STUDIO_GLACIER, "line_width": 4.8, "fill": False,
            }],
            tangents=[self.b3_tangent],
            resolution=360,
            show_formula=False,
        )
        self.f_b3_eq = (
            Formula(r"$f'(x) = \frac{df}{dx}$", font_size=46, color=STUDIO_INK_HERO)
            .set_symbol_color(0, STUDIO_AMBER)
            .set_symbol_color(1, STUDIO_AMBER)
        )

        # ── Beat 4: Integral Calculus (Inverse Bridge + Speed-vs-Time Area) ──
        self.f_b4_dist_box = Formula(r"$s(t)$", font_size=52, color=STUDIO_GLACIER)
        self.f_b4_spd_box = Formula(r"$v(t)$", font_size=52, color=STUDIO_AMBER)
        self.f_b4_ddt = Formula(r"$\frac{d}{dt}$", font_size=40, color=STUDIO_GLACIER)
        self.f_b4_intop = Formula(r"$\int (\cdot)\,dt$", font_size=40, color=STUDIO_AMBER)
        self.f_b4_area_eq = (
            Formula(r"$\text{Distance} = \int_{a}^{b} v(t)\,dt$", font_size=36, color=STUDIO_INK_HERO)
            .set_symbol_range(0, 8, STUDIO_SAGE)
            .set_symbol_color(9, STUDIO_AMBER)
        )

        self.b4_speed_graph = LineGraph(
            x=-255, y=76, width=860, height=555,
            x_min=0, x_max=5, y_min=0, y_max=6,
            x_step=1, y_step=1,
            xticks=[1, 2, 3, 4, 5], yticks=[1, 2, 3, 4, 5],
            x_label="Time (t)", y_label="Speed v(t)",
            label_font_size=30, tick_font_size=24,
            axis_width=3.8, axis_color=STUDIO_AXIS,
            axis_extend_x_right=34,
            series=[{
                "func": _v_curve,
                "color": STUDIO_AMBER, "line_width": 4.8, "fill": False,
            }],
            resolution=360,
            show_formula=False,
        )
        self.b4_riemann = RiemannArea(
            func=_v_curve, a=0.0, b=5.0, n=64, evaluation="midpoint",
            x=-255, y=76, width=860, height=555,
            x_min=0, x_max=5, y_min=0, y_max=6,
            x_step=1, y_step=1,
            xticks=[1, 2, 3, 4, 5], yticks=[1, 2, 3, 4, 5],
            x_label="Time (t)", y_label="Speed v(t)",
            label_font_size=30, tick_font_size=24,
            axis_width=3.8, axis_color=STUDIO_AXIS,
            axis_extend_x_right=34,
            color=[STUDIO_GLACIER, STUDIO_SAGE],
            fill_opacity=135,
            outline_color=None,
            continuous_progress=1.0,
            show_curve=True, curve_color=STUDIO_AMBER, curve_width=4.8,
            axes_duration=0.0, curve_duration=0.0, area_duration=0.6,
        )

        # ── Beat 5: Riemann Rectangles -> dx->0, N->inf -> Continuous Integral ──
        self.b5_riemann = RiemannArea(
            func=_v_curve, a=0.0, b=5.0, n=5, evaluation="left",
            x=-275, y=76, width=840, height=555,
            x_min=0, x_max=5, y_min=0, y_max=6,
            x_step=1, y_step=1,
            xticks=[1, 2, 3, 4, 5], yticks=[1, 2, 3, 4, 5],
            x_label="Time (t)", y_label="Speed v(t)",
            label_font_size=30, tick_font_size=24,
            axis_width=3.8, axis_color=STUDIO_AXIS,
            axis_extend_x_right=34,
            color=[STUDIO_GLACIER, STUDIO_SAPPHIRE],
            fill_opacity=130,
            outline_color=STUDIO_INK_PRIMARY,
            outline_width=1.8,
            show_curve=True, curve_color=STUDIO_AMBER, curve_width=4.8,
            axes_duration=0.3, curve_duration=0.4, area_duration=0.6,
        )
        self.f_b5_sum = (
            Formula(r"$\sum_{i=1}^{n} v(t_i)\,\Delta t$", font_size=38, color=STUDIO_INK_HERO)
            .set_symbol_color(0, STUDIO_GLACIER)
        )
        self.f_b5_int = (
            Formula(r"$\lim_{n \to \infty} \sum_{i=1}^{n} v(t_i)\,\Delta t = \int_{a}^{b} v(t)\,dt$", font_size=31, color=STUDIO_INK_HERO)
            .set_symbol_color(0, STUDIO_SAGE)
            .set_symbol_color(1, STUDIO_SAGE)
            .set_symbol_color(2, STUDIO_SAGE)
        )
        self.f_b5_exact = (
            Formula(r"$\text{Exact Area} = \int_{a}^{b} v(t)\,dt$", font_size=38, color=STUDIO_SAGE)
        )

        # ── Passive Cue Sheet Logging ──
        self.timeline.log_cue(self.t_b1_motion, "sfx", "sfx_motion_ignite", label="Static blueprint breaks into continuous orbital motion")
        self.timeline.log_cue(self.t_b1_calc, "sfx", "sfx_calculus_reveal", label="CALCULUS headline and live motion curve draw")
        self.timeline.log_cue(self.t_b1_q1, "sfx", "sfx_question_1", label="Question 01 card: Instantaneous Rate")
        self.timeline.log_cue(self.t_b1_q2, "sfx", "sfx_question_2", label="Question 02 card: Total Accumulated Change")
        self.timeline.log_cue(self.t_b2_curve, "sfx", "sfx_diff_curve", label="Differential Calculus distance-time curve draws")
        self.timeline.log_cue(self.t_b2_zoom, "sfx", "sfx_curve_zoom", label="Camera zooms onto curve until locally linear")
        self.timeline.log_cue(self.t_b2_deriv, "sfx", "sfx_derivative_lock", label="Derivative formula ds/dt locks in")
        self.timeline.log_cue(self.t_b3_point, "sfx", "sfx_tangent_glide", label="Normalized tangent vector glides along smooth function")
        self.timeline.log_cue(self.t_b4_int_head, "sfx", "sfx_integral_inverse", label="Integral Calculus inverse bridge to speed-vs-time")
        self.timeline.log_cue(self.t_b4_area, "sfx", "sfx_area_sweep", label="Continuous area sweeps under speed curve")
        self.timeline.log_cue(self.t_b5_gaps, "sfx", "sfx_riemann_gaps", label="Coarse Riemann rectangles highlight curved gaps")
        self.timeline.log_cue(self.t_b5_shrink, "sfx", "sfx_riemann_refine", label="Rectangles subdivide as width -> 0 and n -> infinity")
        self.timeline.log_cue(self.t_b5_exact, "sfx", "sfx_integral_exact", label="Discrete Riemann sum morphs into exact continuous integral")
        save_scene_cues(self, scene_num=5)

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

    def _draw_beat1_motion_and_questions(self, t_sec: float, frame: int) -> None:
        """0.00s -> 32.07s: Static Geometry Bridge -> Continuous Motion -> Calculus & Two Core Questions."""
        sc = self.scale
        fps = max(1, int(self.fps))
        canvas = self.screen.canvas

        a_in = ease_out(sec_window(t_sec, 0.0, 0.55))
        a_out = 1.0 - ease_io(sec_window(t_sec, self.t_b2 - 0.55, 0.55))
        vis = a_in * a_out
        if vis <= 0.01:
            return

        # Phase 1A (0.00s -> 15.65s): Left Presenter + Right Stage (Static Geometry -> Continuous Orbital Motion)
        if t_sec < self.t_b1_calc + 0.65:
            host_exit = ease_io(sec_window(t_sec, self.t_b1_calc - 0.35, 0.80))
            host_vis = vis * (1.0 - host_exit)
            if host_vis > 0.01:
                hx = lerp(405.0, 305.0, host_exit)
                rim = STUDIO_GLACIER if t_sec < self.t_b1_motion else STUDIO_AMBER
                self._draw_host(t_sec, hx, host_vis, rim_color=rim)

            stage_out = 1.0 - ease_io(sec_window(t_sec, self.t_b1_calc - 0.15, 0.60))
            sa = vis * stage_out
            if sa > 0.01:
                rcx, rcy = 1285.0 * sc, 535.0 * sc
                # Static blueprint fades as motion awakens (6.98s -> 9.0s)
                motion_u = ease_io(sec_window(t_sec, self.t_b1_motion, 1.80))
                static_a = sa * (1.0 - 0.84 * motion_u)
                draw_studio_glow_circle(canvas, rcx, rcy, 295.0 * sc, STUDIO_GLACIER if motion_u < 0.4 else STUDIO_AMBER, alpha=0.11 * sa)

                # Static Right Triangle + AngleArc from Scene 4
                tri_p = skia.Path()
                v0 = (rcx - 190.0 * sc, rcy - 135.0 * sc)
                v1 = (rcx - 190.0 * sc, rcy + 145.0 * sc)
                v2 = (rcx + 210.0 * sc, rcy + 145.0 * sc)
                tri_p.moveTo(*v0)
                tri_p.lineTo(*v1)
                tri_p.lineTo(*v2)
                tri_p.close()
                canvas.drawPath(tri_p, skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style, Color=to_skia(STUDIO_GLACIER, int(24 * static_a))))
                draw_luminous_path(canvas, tri_p, STUDIO_GLACIER, base_width=2.8, alpha=0.85 * static_a, scale=sc)
                arc_static = AngleArc.from_points(
                    vertex=(1285.0 + 210.0, 535.0 + 145.0),
                    p1=(1285.0 - 190.0, 535.0 + 145.0),
                    p2=(1285.0 - 190.0, 535.0 - 135.0),
                    radius=78.0, color=STUDIO_AMBER, stroke=3.0, progress=1.0, opacity=int(210 * static_a),
                )
                arc_static.draw(self.screen, camera=None)

                # Continuous Motion Trajectory Awakening on "physical world रुकी हुई नहीं है, लगातार motion में है"
                if motion_u > 0.01:
                    ma = sa * motion_u
                    orb_t = max(0.0, t_sec - self.t_b1_motion)
                    trail_p = skia.Path()
                    n_trail = 72
                    for ti in range(n_trail + 1):
                        dt_back = (1.0 - ti / float(n_trail)) * 2.6
                        tt = max(0.0, orb_t - dt_back)
                        ox = rcx + (235.0 * math.sin(tt * 1.45) + 45.0 * math.cos(tt * 2.3)) * sc
                        oy = rcy + (-135.0 * math.sin(tt * 2.1 + 0.4) + 35.0 * math.cos(tt * 1.1)) * sc
                        if ti == 0:
                            trail_p.moveTo(ox, oy)
                        else:
                            trail_p.lineTo(ox, oy)
                    draw_luminous_gradient_path(
                        canvas, trail_p, (rcx - 240.0 * sc, rcy), (rcx + 240.0 * sc, rcy),
                        (STUDIO_SAPPHIRE, STUDIO_GLACIER, STUDIO_AMBER), base_width=3.6, alpha=0.88 * ma, scale=sc,
                    )
                    head_x = rcx + (235.0 * math.sin(orb_t * 1.45) + 45.0 * math.cos(orb_t * 2.3)) * sc
                    head_y = rcy + (-135.0 * math.sin(orb_t * 2.1 + 0.4) + 35.0 * math.cos(orb_t * 1.1)) * sc
                    vx = (235.0 * 1.45 * math.cos(orb_t * 1.45) - 45.0 * 2.3 * math.sin(orb_t * 2.3))
                    vy = (-135.0 * 2.1 * math.cos(orb_t * 2.1 + 0.4) - 35.0 * 1.1 * math.sin(orb_t * 1.1))
                    v_norm = max(1e-3, math.hypot(vx, vy))
                    vec_end_x = head_x + (vx / v_norm) * 78.0 * sc
                    vec_end_y = head_y + (vy / v_norm) * 78.0 * sc
                    vp = skia.Path()
                    vp.moveTo(head_x, head_y)
                    vp.lineTo(vec_end_x, vec_end_y)
                    draw_luminous_path(canvas, vp, STUDIO_SAGE, base_width=3.0, alpha=0.90 * ma, scale=sc)
                    draw_studio_glow_circle(canvas, head_x, head_y, 32.0 * sc, STUDIO_AMBER, alpha=0.85 * ma)
                    canvas.drawCircle(head_x, head_y, 8.0 * sc, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_INK_HERO, int(255 * ma))))

        # Heading arrives cleanly on "Calculus बनाया" (15.65s)
        head_a = vis * ease_out(sec_window(t_sec, self.t_b1_calc, 0.55))
        self._draw_heading("CALCULUS", head_a, accent=STUDIO_GLACIER)

        # Phase 1B (15.65s -> 22.80s): Full-Stage Motion LineGraph (Axes -> Curve w/ Head Dot -> Oscillating Particle)
        if self.t_b1_calc <= t_sec < self.t_b1_q1 + 0.55:
            g_in = ease_out(sec_window(t_sec, self.t_b1_calc + 0.15, 0.55))
            g_out = 1.0 - ease_io(sec_window(t_sec, self.t_b1_q1 - 0.15, 0.50))
            ga = vis * g_in * g_out
            if ga > 0.01:
                axes_u = ease_out(sec_window(t_sec, self.t_b1_calc + 0.15, 0.55))
                draw_u = ease_io(sec_window(t_sec, self.t_b1_calc + 0.65, 1.50))
                self.b1_motion_graph.axes_progress = axes_u
                self.b1_motion_graph.curve_progress = draw_u
                with self.screen.save_layer_alpha(int(255 * ga)):
                    self.b1_motion_graph.draw(self.screen, camera=self.gcam)

                if draw_u >= 0.999:
                    t_orb = lerp(4.85, 0.35, 0.5 - 0.5 * math.cos(max(0.0, t_sec - (self.t_b1_calc + 2.15)) * 1.15))
                    wx_o, wy_o = self.b1_motion_graph.coords_to_world(t_orb, _s_curve(t_orb))
                    px_o, py_o = self.gcam.transform(wx_o, wy_o)
                    draw_studio_glow_circle(canvas, px_o, py_o, 28.0 * sc, STUDIO_AMBER, alpha=0.88 * ga)
                    canvas.drawCircle(px_o, py_o, 7.0 * sc, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_INK_HERO, int(255 * ga))))

        # Phase 1C (22.60s -> 32.07s): Two Core Questions Dual Studio Cards (Animated Mini Graphs + Typst Formulas)
        if t_sec >= self.t_b1_two_q + 0.90:
            q_in = ease_out(sec_window(t_sec, self.t_b1_two_q + 0.90, 0.55))
            qa = vis * q_in

            # Highlight emphasis shifts from Q1 ("पहला...") to Q2 ("और दूसरा...")
            q1_hi = 1.0 if t_sec < self.t_b1_q2 else 0.55
            q2_u = ease_overshoot(sec_window(t_sec, self.t_b1_q2 - 0.15, 0.55))
            q2_hi = 1.0 if t_sec >= self.t_b1_q2 else 0.45

            # Left Card: Question 01 — Instantaneous Rate
            q1_u = ease_overshoot(sec_window(t_sec, self.t_b1_q1 - 0.25, 0.55))
            if q1_u > 0.01:
                c1a = qa * clamp01(q1_u) * (0.65 + 0.35 * q1_hi)
                lay1 = draw_studio_panel(
                    self.screen, (560.0 * sc, 574.0 * sc), (680.0 * sc, 636.0 * sc),
                    variant="glass_card", accent=STUDIO_GLACIER, eyebrow="QUESTION 01",
                    title="Instantaneous Rate of Change", header_align="center", show_divider=True,
                    alpha=c1a, scale=sc, return_layout=True,
                )
                self.b1_mini_q1.x = -400.0
                self.b1_mini_q1.y = -50.0
                c1_axes_u = ease_out(sec_window(t_sec, self.t_b1_q1 - 0.20, 0.40))
                c1_curve_u = ease_io(sec_window(t_sec, self.t_b1_q1 + 0.15, 0.70))
                self.b1_mini_q1.axes_progress = c1_axes_u
                self.b1_mini_q1.curve_progress = c1_curve_u
                with self.screen.save_layer_alpha(int(255 * c1a)):
                    self.b1_mini_q1.draw(self.screen, camera=self.gcam)
                    # Tangent line appears strictly AFTER axes and curve complete
                    tan_u = ease_out(sec_window(t_sec, self.t_b1_q1 + 0.85, 0.35))
                    if tan_u > 0.01:
                        ta = c1a * tan_u
                        t_pt = 2.0 + 0.65 * math.sin(max(0.0, t_sec - (self.t_b1_q1 + 0.85)) * 1.4)
                        y_pt = 0.35 * t_pt * t_pt + 0.4
                        sl_m = 0.70 * t_pt
                        px_m, py_m = self.gcam.transform(*self.b1_mini_q1.coords_to_world(t_pt, y_pt))
                        px_m2, py_m2 = self.gcam.transform(*self.b1_mini_q1.coords_to_world(t_pt + 0.6, y_pt + sl_m * 0.6))
                        ang_m = math.atan2(py_m2 - py_m, px_m2 - px_m)
                        tp_path = skia.Path()
                        tp_path.moveTo(px_m - 68.0 * sc * tan_u * math.cos(ang_m), py_m - 68.0 * sc * tan_u * math.sin(ang_m))
                        tp_path.lineTo(px_m + 68.0 * sc * tan_u * math.cos(ang_m), py_m + 68.0 * sc * tan_u * math.sin(ang_m))
                        draw_luminous_path(canvas, tp_path, STUDIO_AMBER, base_width=3.2, alpha=ta, scale=sc)
                        draw_studio_glow_circle(canvas, px_m, py_m, 18.0 * sc, STUDIO_AMBER, alpha=0.85 * ta)
                        canvas.drawCircle(px_m, py_m, 5.5 * sc, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_INK_HERO, int(255 * ta))))

                # Formula row at bottom of Q1 card (symmetric padding around exact ink bounds)
                row1 = draw_studio_panel(
                    self.screen, (560.0 * sc, 738.0 * sc), (560.0 * sc, 216.0 * sc),
                    variant="inset_row", accent=STUDIO_GLACIER, alpha=c1a, scale=sc, pad_y=20.0, return_layout=True,
                )
                with self.logical_canvas():
                    row1.place_formula(self.f_b1_q1, align="center", valign="center", optical=False)
                    self.f_b1_q1.opacity = int(255 * c1a)
                    self.f_b1_q1.write(self.screen, frame, int(self.t_b1_q1 * fps), int(0.65 * fps), camera=None, animation_style="spark_trace")

            # Right Card: Question 02 — Total Accumulated Change
            if q2_u > 0.01:
                c2a = qa * clamp01(q2_u) * (0.65 + 0.35 * q2_hi)
                draw_studio_panel(
                    self.screen, (1360.0 * sc, 574.0 * sc), (680.0 * sc, 636.0 * sc),
                    variant="glass_card", accent=STUDIO_AMBER, eyebrow="QUESTION 02",
                    title="Total Change Over Time", header_align="center", show_divider=True,
                    alpha=c2a, scale=sc,
                )
                self.b1_mini_q2.x = 400.0
                self.b1_mini_q2.y = -50.0
                self.b1_mini_q2.progress = ease_out(sec_window(t_sec, self.t_b1_q2 - 0.05, 1.05))
                self.b1_mini_q2.n = int(lerp(6, 18, ease_io(sec_window(t_sec, self.t_b1_q2 + 0.6, 2.0))))
                with self.screen.save_layer_alpha(int(255 * c2a)):
                    self.b1_mini_q2.draw(self.screen, camera=self.gcam)

                row2 = draw_studio_panel(
                    self.screen, (1360.0 * sc, 738.0 * sc), (560.0 * sc, 216.0 * sc),
                    variant="inset_row", accent=STUDIO_AMBER, alpha=c2a, scale=sc, pad_y=20.0, return_layout=True,
                )
                with self.logical_canvas():
                    row2.place_formula(self.f_b1_q2, align="center", valign="center", optical=False)
                    self.f_b1_q2.opacity = int(255 * c2a)
                    self.f_b1_q2.write(self.screen, frame, int(self.t_b1_q2 * fps), int(0.65 * fps), camera=None, animation_style="spark_trace")

    def _draw_beat2_differential_zoom(self, t_sec: float, frame: int) -> None:
        """32.07s -> 58.87s: Differential Calculus — Distance Curve -> Zoom-In Straight Line -> Slope -> Derivative."""
        sc = self.scale
        fps = max(1, int(self.fps))
        canvas = self.screen.canvas

        a_in = ease_out(sec_window(t_sec, self.t_b2, 0.55))
        a_out = 1.0 - ease_io(sec_window(t_sec, self.t_b3 - 0.55, 0.55))
        vis = a_in * a_out
        if vis <= 0.01:
            return

        # Phase 2A (32.07s -> 36.15s): Host Left Anchor + Differential Calculus Title Reveal
        if t_sec < self.t_b2_curve + 0.20:
            host_exit = ease_io(sec_window(t_sec, self.t_b2_curve - 0.55, 0.70))
            host_vis = vis * (1.0 - host_exit)
            if host_vis > 0.01:
                hx = lerp(405.0, 305.0, host_exit)
                self._draw_host(t_sec, hx, host_vis, rim_color=STUDIO_GLACIER)

        # Graph stage appears on "smooth curve" (36.00s -> 58.87s) strictly after host clears
        if t_sec >= self.t_b2_curve:
            g_in = ease_out(sec_window(t_sec, self.t_b2_curve, 0.50))
            ga = vis * g_in

            axes_u = ease_out(sec_window(t_sec, self.t_b2_curve, 0.55))
            draw_u = ease_io(sec_window(t_sec, self.t_b2_curve + 0.50, 1.85))
            ov_u = ease_out(sec_window(t_sec, self.t_b2_exact, 0.45))

            # Real camera zoom centered strictly on (t0, s(t0)) inside clipped plot stage (never touches heading!)
            zoom_u = ease_io(sec_window(t_sec, self.t_b2_zoom + 0.50, 4.40))
            zoom_mul = lerp(1.0, 3.15, zoom_u)
            focus_wx, focus_wy = self.b2_graph.coords_to_world(self.b2_t0, _s_curve(self.b2_t0))
            pan_x = lerp(0.0, focus_wx, zoom_u)
            pan_y = lerp(0.0, focus_wy - 65.0, zoom_u)
            zcam = _GraphCam(self.pixel_cx, self.pixel_cy, self.scale, zoom_mul=zoom_mul, pan_x=pan_x, pan_y=pan_y)

            # Secant -> Tangent collapse (h: 1.35 -> 0.002 as zoom progresses)
            h_val = lerp(1.35, 0.002, ease_io(sec_window(t_sec, self.t_b2_zoom + 0.80, 3.80)))
            self.b2_secant.x1 = self.b2_t0
            self.b2_secant.x2 = self.b2_t0 + h_val
            self.b2_graph.secants = [self.b2_secant] if (self.t_b2_exact <= t_sec < self.t_b2_zoom + 4.30) else []
            self.b2_graph.tangents = [self.b2_tangent] if t_sec >= self.t_b2_zoom + 2.80 else []
            self.b2_graph.projections = [self.b2_proj] if (self.t_b2_exact <= t_sec < self.t_b2_zoom + 1.20) else []

            # Clip zoomed graph strictly below the sacred top heading zone (y >= 180px)
            canvas.save()
            canvas.clipRect(skia.Rect.MakeLTRB(0.0, 178.0 * sc, float(self.pixel_w), float(self.pixel_h)))
            self.b2_graph.axes_progress = axes_u
            self.b2_graph.curve_progress = draw_u
            self.b2_graph.overlay_progress = ov_u
            with self.screen.save_layer_alpha(int(255 * ga)):
                self.b2_graph.draw(self.screen, camera=zcam)

            # Callout pill on exact target time t0 before deep zoom obscures it
            if self.t_b2_exact <= t_sec < self.t_b2_zoom + 1.15:
                pill_a = ga * ease_out(sec_window(t_sec, self.t_b2_exact, 0.45)) * (1.0 - ease_in(sec_window(t_sec, self.t_b2_zoom + 0.65, 0.45)))
                draw_curve_callout_pill(
                    self, (focus_wx, focus_wy), "Exact Time  t = 2.6",
                    color=STUDIO_AMBER, font="Oswald", font_size=26.0, stem_height=28.0,
                    progress=pill_a, alpha=pill_a, camera=zcam, direction="up",
                )

            # Slope Right-Triangle (dt, ds) along the zoomed straight tangent on "slope निकाल लेते हैं" (53.80s)
            if t_sec >= self.t_b2_slope - 0.15:
                sl_u = ease_out(sec_window(t_sec, self.t_b2_slope - 0.15, 0.70))
                sa = ga * sl_u
                p_a = zcam.transform(*self.b2_graph.coords_to_world(self.b2_t0 - 0.36, _s_curve(self.b2_t0) - _ds_curve(self.b2_t0) * 0.36))
                p_b = zcam.transform(*self.b2_graph.coords_to_world(self.b2_t0 + 0.36, _s_curve(self.b2_t0) - _ds_curve(self.b2_t0) * 0.36))
                p_c = zcam.transform(*self.b2_graph.coords_to_world(self.b2_t0 + 0.36, _s_curve(self.b2_t0) + _ds_curve(self.b2_t0) * 0.36))

                # Horizontal dt leg
                dt_p = skia.Path()
                dt_p.moveTo(p_a[0], p_a[1])
                dt_p.lineTo(lerp(p_a[0], p_b[0], sl_u), p_b[1])
                draw_luminous_path(canvas, dt_p, STUDIO_GLACIER, base_width=3.6, alpha=sa, scale=sc)

                # Vertical ds leg
                ds_p = skia.Path()
                ds_p.moveTo(p_b[0], p_b[1])
                ds_p.lineTo(p_c[0], lerp(p_b[1], p_c[1], sl_u))
                draw_luminous_path(canvas, ds_p, STUDIO_SAGE, base_width=3.6, alpha=sa, scale=sc)

                # Right angle corner at p_b scaled proportionally to the drawn triangle legs
                leg_min_px = min(abs(p_b[0] - p_a[0]), abs(p_b[1] - p_c[1]))
                ra_sz = max(28.0 * sc, min(46.0 * sc, leg_min_px * 0.14)) * sl_u
                ra_p = skia.Path()
                ra_p.moveTo(p_b[0] - ra_sz, p_b[1])
                ra_p.lineTo(p_b[0] - ra_sz, p_b[1] - ra_sz)
                ra_p.lineTo(p_b[0], p_b[1] - ra_sz)
                draw_luminous_path(canvas, ra_p, STUDIO_INK_PRIMARY, base_width=2.2, alpha=0.85 * sa, scale=sc)

                with self.logical_canvas():
                    self.f_b2_slope_dt.place_centered((p_a[0] + p_b[0]) * 0.5 / sc, p_b[1] / sc + 34.0, optical=True)
                    self.f_b2_slope_dt.opacity = int(255 * sa)
                    self.f_b2_slope_dt.draw(self.screen, camera=None)

                    self.f_b2_slope_ds.place_centered(p_b[0] / sc + 42.0, (p_b[1] + p_c[1]) * 0.5 / sc, optical=True)
                    self.f_b2_slope_ds.opacity = int(255 * sa)
                    self.f_b2_slope_ds.draw(self.screen, camera=None)

            canvas.restore()

            # Derivative Formula Panel on "बस, यही है derivative" (56.34s) — fixed screen space clear of zoomed slope
            if t_sec >= self.t_b2_deriv - 0.15:
                da = ga * ease_out(sec_window(t_sec, self.t_b2_deriv - 0.15, 0.45))
                pw_log = max(700.0, self.f_b2_deriv.get_width() + 116.0)
                ph_log = max(188.0, self.f_b2_deriv.get_height() + 84.0)
                d_lay = draw_studio_panel(
                    self.screen, (530.0 * sc, 335.0 * sc), (pw_log * sc, ph_log * sc),
                    variant="inset_row", accent=STUDIO_AMBER, secondary_accent=STUDIO_GLACIER,
                    alpha=da, scale=sc, pad_y=20.0, return_layout=True,
                )
                with self.logical_canvas():
                    d_lay.place_formula(self.f_b2_deriv, align="center", valign="center", optical=False)
                    self.f_b2_deriv.opacity = int(255 * da)
                    self.f_b2_deriv.write(self.screen, frame, int(self.t_b2_deriv * fps), int(0.65 * fps), camera=None, animation_style="spark_trace")

        # Heading always rendered cleanly above clipped stage
        self._draw_heading("DIFFERENTIAL CALCULUS", vis, accent=STUDIO_GLACIER)

    def _draw_beat3_derivative_takeaway(self, t_sec: float, frame: int) -> None:
        """58.87s -> 68.27s: Gliding Tangent Vector & Instantaneous Rate Readout along Smooth Function."""
        sc = self.scale
        fps = max(1, int(self.fps))
        canvas = self.screen.canvas

        a_in = ease_out(sec_window(t_sec, self.t_b3, 0.55))
        a_out = 1.0 - ease_io(sec_window(t_sec, self.t_b4 - 0.55, 0.55))
        vis = a_in * a_out
        if vis <= 0.01:
            return

        self._draw_heading("DERIVATIVE", vis, accent=STUDIO_AMBER)

        # Strict 3-stage differentiation sequence: 1) Axes -> 2) Curve (w/ head dot) -> 3) Tangent & Vector
        b3_axes_u = ease_out(sec_window(t_sec, self.t_b3, 0.50))
        b3_curve_u = ease_io(sec_window(t_sec, self.t_b3 + 0.45, 1.15))
        b3_tan_u = ease_out(sec_window(t_sec, self.t_b3 + 1.58, 0.50))

        glide_u = ease_io(sec_window(t_sec, self.t_b3 + 2.00, 6.40))
        x_cur = lerp(0.85, 3.85, glide_u)
        y_cur = _fx_cubic(x_cur)
        slope_cur = _dfx_cubic(x_cur)
        self.b3_tangent.x_target = x_cur

        self.b3_graph.axes_progress = b3_axes_u
        self.b3_graph.curve_progress = b3_curve_u
        self.b3_graph.overlay_progress = b3_tan_u
        with self.screen.save_layer_alpha(int(255 * vis)):
            self.b3_graph.draw(self.screen, camera=self.gcam)

        if b3_tan_u > 0.01:
            tan_vis = vis * b3_tan_u
            # Normalized luminous tangent Arrow anchored cleanly at (x_cur, y_cur)
            wx_c, wy_c = self.b3_graph.coords_to_world(x_cur, y_cur)
            wx_2, wy_2 = self.b3_graph.coords_to_world(x_cur + 0.5, y_cur + slope_cur * 0.5)
            dx_w, dy_w = wx_2 - wx_c, wy_2 - wy_c
            dn = max(1e-3, math.hypot(dx_w, dy_w))
            arr_len = 135.0
            Arrow(
                tail=(wx_c, wy_c),
                tip=(wx_c + (dx_w / dn) * arr_len, wy_c + (dy_w / dn) * arr_len),
                color=STUDIO_SAGE, stroke=4.5, head_len=20, head_width=15,
                progress=b3_tan_u, opacity=int(255 * tan_vis),
            ).draw(self.screen, camera=self.gcam)

            draw_curve_callout_pill(
                self, (wx_c, wy_c), f"Rate  f'(x) = {slope_cur:.2f}",
                color=STUDIO_AMBER, font="Oswald", font_size=26.0, stem_height=30.0,
                progress=b3_tan_u, alpha=tan_vis, camera=self.gcam, direction="up",
            )

        # Right-Stage Glass Card: Instantaneous Rate Telemetry
        card_cx, card_cy = 1500.0, 565.0
        card_lay = draw_studio_panel(
            self.screen, (card_cx * sc, card_cy * sc), (560.0 * sc, 515.0 * sc),
            variant="glass_card", accent=STUDIO_AMBER, secondary_accent=STUDIO_GLACIER,
            eyebrow="INSTANTANEOUS RATE", title="Slope at Exact Point", header_align="center",
            show_divider=True, alpha=vis, scale=sc, return_layout=True,
        )
        cy1, cy2 = card_lay.stack_centers_logical([186.0, 120.0], gap=24.0, min_margin_y=20.0)

        row_eq = draw_studio_panel(
            self.screen, (card_cx * sc, cy1 * sc), (460.0 * sc, 186.0 * sc),
            variant="inset_row", accent=STUDIO_AMBER, alpha=vis, scale=sc, pad_y=18.0, return_layout=True,
        )
        with self.logical_canvas():
            row_eq.place_formula(self.f_b3_eq, align="center", valign="center", optical=False)
            self.f_b3_eq.opacity = int(255 * vis)
            self.f_b3_eq.write(self.screen, frame, int(self.t_b3 * fps), int(0.65 * fps), camera=None, animation_style="spark_trace")

        draw_studio_panel(
            self.screen, (card_cx * sc, cy2 * sc), (460.0 * sc, 120.0 * sc),
            variant="inset_row", accent=STUDIO_GLACIER, alpha=vis, scale=sc, pad_y=16.0,
        )
        self.screen.draw_text(
            f"x = {x_cur:.2f} | m = {slope_cur:.2f}",
            (int(card_cx * sc), int(cy2 * sc)),
            font=self.font_mono,
            color=STUDIO_INK_HERO,
            alpha=vis,
            anchor="center",
        )

    def _draw_beat4_integral_and_area(self, t_sec: float, frame: int) -> None:
        """68.27s -> 95.49s: Question 02 Bridge -> Inverse of Derivative -> Area Under Speed Curve."""
        sc = self.scale
        fps = max(1, int(self.fps))
        canvas = self.screen.canvas

        a_in = ease_out(sec_window(t_sec, self.t_b4, 0.55))
        a_out = 1.0 - ease_io(sec_window(t_sec, self.t_b5 - 0.55, 0.55))
        vis = a_in * a_out
        if vis <= 0.01:
            return

        # Phase 4A (68.27s -> 77.64s): Left Presenter + Right Stage Q2 Integral Emblem
        if t_sec < self.t_b4_inv + 0.60:
            host_exit = ease_io(sec_window(t_sec, self.t_b4_inv - 0.30, 0.80))
            host_vis = vis * (1.0 - host_exit)
            if host_vis > 0.01:
                hx = lerp(405.0, 305.0, host_exit)
                self._draw_host(t_sec, hx, host_vis, rim_color=STUDIO_AMBER)

            em_out = 1.0 - ease_io(sec_window(t_sec, self.t_b4_inv - 0.15, 0.55))
            ea = vis * em_out
            if ea > 0.01:
                ecx = lerp(1285.0, self.CX, ease_io(sec_window(t_sec, self.t_b4_inv - 0.25, 0.70)))
                draw_studio_panel(
                    self.screen, (ecx * sc, 570.0 * sc), (640.0 * sc, 620.0 * sc),
                    variant="glass_card", accent=STUDIO_AMBER, eyebrow="QUESTION 02",
                    title="Total Accumulated Change", header_align="center", show_divider=True,
                    alpha=ea, scale=sc,
                )
                self.b1_mini_q2.x = ecx - self.CX
                self.b1_mini_q2.y = -54.0
                self.b1_mini_q2.progress = 1.0
                self.b1_mini_q2.n = 24
                with self.screen.save_layer_alpha(int(255 * ea)):
                    self.b1_mini_q2.draw(self.screen, camera=self.gcam)

                r2 = draw_studio_panel(
                    self.screen, (ecx * sc, 734.0 * sc), (520.0 * sc, 216.0 * sc),
                    variant="inset_row", accent=STUDIO_AMBER, alpha=ea, scale=sc, pad_y=20.0, return_layout=True,
                )
                with self.logical_canvas():
                    r2.place_formula(self.f_b1_q2, align="center", valign="center", optical=False)
                    self.f_b1_q2.opacity = int(255 * ea)
                    self.f_b1_q2.write(self.screen, frame, int((self.t_b4 + 0.30) * fps), int(0.65 * fps), camera=None, animation_style="spark_trace")

        # Heading ignites on "Integral Calculus" (74.28s)
        head_a = vis * ease_out(sec_window(t_sec, self.t_b4_int_head, 0.55))
        self._draw_heading("INTEGRAL CALCULUS", head_a, accent=STUDIO_AMBER)

        # Phase 4B (77.64s -> 85.80s): Inverse Bridge Diagram (s(t) --d/dt--> v(t) --integral--> s(t))
        if self.t_b4_inv - 0.10 <= t_sec < self.t_b4_dist + 0.65:
            inv_in = ease_out(sec_window(t_sec, self.t_b4_inv - 0.10, 0.55))
            inv_out = 1.0 - ease_io(sec_window(t_sec, self.t_b4_dist - 0.10, 0.55))
            ia = vis * inv_in * inv_out
            if ia > 0.01:
                lx, rx, cy_b = 530.0, 1390.0, 540.0
                draw_studio_panel(
                    self.screen, (lx * sc, cy_b * sc), (420.0 * sc, 280.0 * sc),
                    variant="glass_card", accent=STUDIO_GLACIER, eyebrow="POSITION",
                    title="Total Distance", header_align="center", show_divider=True, alpha=ia, scale=sc,
                )
                with self.logical_canvas():
                    self.f_b4_dist_box.place_centered(lx, cy_b + 42.0, optical=True)
                    self.f_b4_dist_box.opacity = int(255 * ia)
                    self.f_b4_dist_box.draw(self.screen, camera=None)

                draw_studio_panel(
                    self.screen, (rx * sc, cy_b * sc), (420.0 * sc, 280.0 * sc),
                    variant="glass_card", accent=STUDIO_AMBER, eyebrow="RATE OF CHANGE",
                    title="Changing Speed", header_align="center", show_divider=True, alpha=ia, scale=sc,
                )
                with self.logical_canvas():
                    self.f_b4_spd_box.place_centered(rx, cy_b + 42.0, optical=True)
                    self.f_b4_spd_box.opacity = int(255 * ia)
                    self.f_b4_spd_box.draw(self.screen, camera=None)

                # Top forward arc: Derivative (s(t) -> v(t)) with exact tangent-aligned arrowhead
                top_u = ease_io(sec_window(t_sec, self.t_b4_inv + 0.35, 1.15))
                if top_u > 0.01:
                    arc_top = skia.Path()
                    arc_top.moveTo((lx + 215.0) * sc, (cy_b - 70.0) * sc)
                    arc_top.quadTo(self.pixel_cx, (cy_b - 190.0) * sc, (rx - 215.0) * sc, (cy_b - 70.0) * sc)
                    pm_t = skia.PathMeasure(arc_top, False)
                    t_dist = pm_t.getLength() * top_u
                    sub_t = skia.Path()
                    pm_t.getSegment(0.0, t_dist, sub_t, True)
                    draw_luminous_path(canvas, sub_t, STUDIO_GLACIER, base_width=4.0, alpha=ia, scale=sc)
                    if top_u > 0.08:
                        pos_t, tan_t = pm_t.getPosTan(t_dist)
                        tn = max(1e-4, math.hypot(tan_t.fX, tan_t.fY))
                        tx, ty = tan_t.fX / tn, tan_t.fY / tn
                        nx, ny = -ty, tx
                        hl, hw = 20.0 * sc, 11.5 * sc
                        ah = skia.Path()
                        ah.moveTo(pos_t.fX - hl * tx + hw * nx, pos_t.fY - hl * ty + hw * ny)
                        ah.lineTo(pos_t.fX, pos_t.fY)
                        ah.lineTo(pos_t.fX - hl * tx - hw * nx, pos_t.fY - hl * ty - hw * ny)
                        draw_luminous_path(canvas, ah, STUDIO_GLACIER, base_width=4.0, alpha=ia * clamp01(top_u / 0.25), scale=sc)
                    with self.logical_canvas():
                        self.f_b4_ddt.place_centered(self.CX, cy_b - 222.0, optical=True)
                        self.f_b4_ddt.opacity = int(255 * ia * top_u)
                        self.f_b4_ddt.draw(self.screen, camera=None)

                # Bottom reverse arc: Integration (v(t) -> s(t)) with exact tangent-aligned arrowhead
                bot_u = ease_io(sec_window(t_sec, 81.55, 1.35))
                if bot_u > 0.01:
                    arc_bot = skia.Path()
                    arc_bot.moveTo((rx - 215.0) * sc, (cy_b + 70.0) * sc)
                    arc_bot.quadTo(self.pixel_cx, (cy_b + 190.0) * sc, (lx + 215.0) * sc, (cy_b + 70.0) * sc)
                    pm_b = skia.PathMeasure(arc_bot, False)
                    b_dist = pm_b.getLength() * bot_u
                    sub_b = skia.Path()
                    pm_b.getSegment(0.0, b_dist, sub_b, True)
                    draw_luminous_path(canvas, sub_b, STUDIO_AMBER, base_width=4.4, alpha=ia, scale=sc)
                    if bot_u > 0.08:
                        pos_b, tan_b = pm_b.getPosTan(b_dist)
                        bn = max(1e-4, math.hypot(tan_b.fX, tan_b.fY))
                        tx, ty = tan_b.fX / bn, tan_b.fY / bn
                        nx, ny = -ty, tx
                        hl, hw = 21.0 * sc, 12.0 * sc
                        ah2 = skia.Path()
                        ah2.moveTo(pos_b.fX - hl * tx + hw * nx, pos_b.fY - hl * ty + hw * ny)
                        ah2.lineTo(pos_b.fX, pos_b.fY)
                        ah2.lineTo(pos_b.fX - hl * tx - hw * nx, pos_b.fY - hl * ty - hw * ny)
                        draw_luminous_path(canvas, ah2, STUDIO_AMBER, base_width=4.2, alpha=ia * clamp01(bot_u / 0.25), scale=sc)
                    with self.logical_canvas():
                        self.f_b4_intop.place_centered(self.CX, cy_b + 225.0, optical=True)
                        self.f_b4_intop.opacity = int(255 * ia * bot_u)
                        self.f_b4_intop.draw(self.screen, camera=None)

        # Phase 4C (85.15s -> 95.49s): Speed-vs-Time Curve + Continuous Area Sweep Under Curve
        if t_sec >= self.t_b4_dist - 0.10:
            sp_in = ease_out(sec_window(t_sec, self.t_b4_dist - 0.10, 0.55))
            sa = vis * sp_in

            axes_u = ease_out(sec_window(t_sec, self.t_b4_dist - 0.05, 0.55))
            draw_u = ease_io(sec_window(t_sec, self.t_b4_dist + 0.45, 1.75))

            area_u = ease_io(sec_window(t_sec, self.t_b4_area, 2.80))
            if area_u > 0.01:
                self.b4_riemann.progress = 1.0
                self.b4_riemann.height_progress = area_u
                self.b4_riemann.fill_opacity = int(145 * area_u)
                with self.screen.save_layer_alpha(int(255 * sa)):
                    self.b4_riemann.draw(self.screen, camera=self.gcam)
            else:
                self.b4_speed_graph.axes_progress = axes_u
                self.b4_speed_graph.curve_progress = draw_u
                with self.screen.save_layer_alpha(int(255 * sa)):
                    self.b4_speed_graph.draw(self.screen, camera=self.gcam)

            # Right Stage Glass Card: Total Distance = Integral v(t) dt
            if t_sec >= self.t_b4_area - 0.10:
                ca = sa * ease_out(sec_window(t_sec, self.t_b4_area - 0.10, 0.50))
                card_cx, card_cy = 1500.0, 560.0
                c_lay = draw_studio_panel(
                    self.screen, (card_cx * sc, card_cy * sc), (626.0 * sc, 445.0 * sc),
                    variant="glass_card", accent=STUDIO_SAGE, secondary_accent=STUDIO_AMBER,
                    eyebrow="AREA UNDER CURVE", title="Total Distance Covered", header_align="center",
                    show_divider=True, alpha=ca, scale=sc, return_layout=True,
                )
                [cy_eq] = c_lay.stack_centers_logical([204.0], min_margin_y=20.0)
                row_a = draw_studio_panel(
                    self.screen, (card_cx * sc, cy_eq * sc), (556.0 * sc, 204.0 * sc),
                    variant="inset_row", accent=STUDIO_AMBER, alpha=ca, scale=sc, pad_y=20.0, return_layout=True,
                )
                with self.logical_canvas():
                    row_a.place_formula(self.f_b4_area_eq, align="center", valign="center", optical=False)
                    self.f_b4_area_eq.opacity = int(255 * ca)
                    self.f_b4_area_eq.write(self.screen, frame, int(self.t_b4_area * fps), int(0.75 * fps), camera=None, animation_style="spark_trace")

    def _draw_riemann_gaps(self, canvas: skia.Canvas, n_bars: int, alpha: float) -> None:
        """Highlight curved approximation gaps between flat left-Riemann rectangles and v(t)."""
        if alpha <= 0.01 or n_bars < 1 or n_bars > 24:
            return
        sc = self.scale
        a, b = self.b5_riemann.a, self.b5_riemann.b
        dx = (b - a) / float(n_bars)
        gap_col = STUDIO_CORAL
        for i in range(n_bars):
            xi = a + i * dx
            xi_next = xi + dx
            yi = _v_curve(xi)
            poly = skia.Path()
            px0, py0 = self.gcam.transform(*self.b5_riemann.coords_to_world(xi, yi))
            poly.moveTo(px0, py0)
            steps = 12
            for k in range(1, steps + 1):
                xk = lerp(xi, xi_next, k / float(steps))
                pxk, pyk = self.gcam.transform(*self.b5_riemann.coords_to_world(xk, _v_curve(xk)))
                poly.lineTo(pxk, pyk)
            px_r, py_r = self.gcam.transform(*self.b5_riemann.coords_to_world(xi_next, yi))
            poly.lineTo(px_r, py_r)
            poly.close()
            canvas.drawPath(poly, skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style, Color=to_skia(gap_col, int(135 * alpha))))
            canvas.drawPath(poly, skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=1.8 * sc, Color=to_skia(gap_col, int(230 * alpha))))

    def _draw_beat5_riemann_infinity(self, t_sec: float, frame: int) -> None:
        """95.49s -> 119.65s: Flat Rectangles & Gaps -> Width->0, N->Infinity -> Exact Continuous Integral."""
        sc = self.scale
        fps = max(1, int(self.fps))
        canvas = self.screen.canvas

        a_in = ease_out(sec_window(t_sec, self.t_b5, 0.55))
        a_out = 1.0 - ease_io(sec_window(t_sec, self.meta["duration_s"] - 0.15, 0.65))
        vis = a_in * a_out
        if vis <= 0.01:
            return

        is_exact = t_sec >= self.t_b5_exact - 0.15
        head_title = "DEFINITE INTEGRAL" if t_sec >= self.t_b5_cont else "RIEMANN APPROXIMATION"
        self._draw_heading(head_title, vis, accent=STUDIO_SAGE if is_exact else STUDIO_AMBER)

        # Compute progressive Riemann rectangle count (5 -> 10 -> 20 -> 48 -> 120) & continuous morph
        if t_sec < self.t_b5_shrink:
            n_bars = 5
            cont_p = 0.0
        elif t_sec < self.t_b5_inf:
            u_sh = ease_io(sec_window(t_sec, self.t_b5_shrink, self.t_b5_inf - self.t_b5_shrink))
            n_bars = int(round(lerp(5, 22, u_sh)))
            cont_p = 0.0
        elif t_sec < self.t_b5_cont:
            u_inf = ease_in(sec_window(t_sec, self.t_b5_inf, self.t_b5_cont - self.t_b5_inf))
            n_bars = int(round(lerp(22, 128, u_inf)))
            cont_p = 0.0
        else:
            n_bars = 128
            cont_p = ease_io(sec_window(t_sec, self.t_b5_cont, 2.10))

        self.b5_riemann.n = n_bars
        self.b5_riemann.continuous_progress = cont_p
        self.b5_riemann.outline_opacity = 240.0 * (1.0 - cont_p)
        self.b5_riemann.progress = ease_out(sec_window(t_sec, self.t_b5, 0.90))
        if is_exact:
            self.b5_riemann.color = [STUDIO_SAGE, STUDIO_AMBER]
        else:
            self.b5_riemann.color = [STUDIO_GLACIER, STUDIO_SAPPHIRE]

        # Highlight middle slab while width shrinks
        if self.t_b5_shrink <= t_sec < self.t_b5_cont:
            self.b5_riemann.set_highlight(0.85, slice_index=max(0, n_bars // 2), color=STUDIO_AMBER)
        else:
            self.b5_riemann.set_highlight(0.0)

        with self.screen.save_layer_alpha(int(255 * vis)):
            self.b5_riemann.draw(self.screen, camera=self.gcam)

        # Coral gap fill highlighted when narrator says "बीच में थोड़े gaps रह जाते हैं"
        gap_fade_in = ease_out(sec_window(t_sec, self.t_b5 + 1.20, 0.70))
        gap_fade_out = 1.0 - ease_io(sec_window(t_sec, self.t_b5_shrink + 1.40, 1.40))
        gap_a = vis * gap_fade_in * gap_fade_out
        if gap_a > 0.01:
            self._draw_riemann_gaps(canvas, n_bars, gap_a)

        # Magnifying Loupe zooming into a rectangle gap (zoom > 1.35x, label=None, subtitle=None)
        if self.t_b5_gaps - 1.50 <= t_sec <= self.t_b5_shrink + 1.60:
            l_in = ease_out(sec_window(t_sec, self.t_b5_gaps - 1.50, 0.55))
            l_out = 1.0 - ease_io(sec_window(t_sec, self.t_b5_shrink + 1.00, 0.55))
            l_prog = l_in * l_out
            if l_prog > 0.02:
                # Focus on the steep left-side corner gap of bar #1 ([1.0, 2.0]) at x = 1.0
                gap_wx, gap_wy = self.b5_riemann.coords_to_world(1.0, _v_curve(1.0))
                gap_px, gap_py = self.gcam.transform(gap_wx, gap_wy)
                draw_magnifying_loupe(
                    canvas,
                    source_pos=(gap_px + 34.0 * sc, gap_py - 20.0 * sc),
                    center=(975.0 * sc, 325.0 * sc),
                    radius=84.0,
                    zoom=1.90,
                    source=self.screen,
                    progress=l_prog,
                    alpha=vis * l_prog,
                    handle=False,
                    reticle_color=STUDIO_CORAL,
                    label=None,
                    subtitle=None,
                )

        # Shrinking Delta-t Width Bracket under middle bar (101.8s -> 111.5s)
        if self.t_b5_shrink <= t_sec < self.t_b5_cont:
            br_a = vis * ease_out(sec_window(t_sec, self.t_b5_shrink, 0.45)) * (1.0 - ease_in(sec_window(t_sec, self.t_b5_cont - 0.60, 0.55)))
            if br_a > 0.01:
                dx = (self.b5_riemann.b - self.b5_riemann.a) / float(max(1, n_bars))
                mid_i = max(0, n_bars // 2)
                x_l = self.b5_riemann.a + mid_i * dx
                x_r = x_l + dx
                px_l, py_b = self.gcam.transform(*self.b5_riemann.coords_to_world(x_l, 0.0))
                px_r, _ = self.gcam.transform(*self.b5_riemann.coords_to_world(x_r, 0.0))
                by = py_b + 54.0 * sc
                bp = skia.Path()
                bp.moveTo(px_l, by - 10.0 * sc)
                bp.lineTo(px_l, by)
                bp.lineTo(px_r, by)
                bp.lineTo(px_r, by - 10.0 * sc)
                draw_luminous_path(canvas, bp, STUDIO_AMBER, base_width=2.6, alpha=br_a, scale=sc)
                self.screen.draw_text(
                    f"Δt = {dx:.3f} -> 0",
                    (int((px_l + px_r) * 0.5), int(by + 24.0 * sc)),
                    font=self.font_label,
                    color=STUDIO_AMBER,
                    alpha=br_a,
                    anchor="center",
                )

        # Right Stage Telemetry & Exact Integral Card
        card_cx, card_cy = 1500.0, 565.0
        card_accent = STUDIO_SAGE if is_exact else (STUDIO_AMBER if t_sec >= self.t_b5_cont else STUDIO_GLACIER)
        card_title = "Exact Measurement" if is_exact else ("Continuous Integral" if t_sec >= self.t_b5_cont else "Riemann Rectangles")
        c_lay = draw_studio_panel(
            self.screen, (card_cx * sc, card_cy * sc), (660.0 * sc, 565.0 * sc),
            variant="glass_card", accent=card_accent, secondary_accent=STUDIO_AMBER,
            eyebrow="LIMIT OF SUMS", title=card_title, header_align="center",
            show_divider=True, alpha=vis, scale=sc, return_layout=True,
        )
        cy_top, cy_bot = c_lay.stack_centers_logical([208.0, 144.0], gap=24.0, min_margin_y=20.0)

        row_top = draw_studio_panel(
            self.screen, (card_cx * sc, cy_top * sc), (600.0 * sc, 208.0 * sc),
            variant="inset_row", accent=card_accent, alpha=vis, scale=sc, pad_y=20.0, return_layout=True,
        )
        with self.logical_canvas():
            if t_sec < self.t_b5_cont:
                row_top.place_formula(self.f_b5_sum, align="center", valign="center", optical=False)
                self.f_b5_sum.opacity = int(255 * vis)
                self.f_b5_sum.write(self.screen, frame, int(self.t_b5 * fps), int(0.65 * fps), camera=None, animation_style="spark_trace")
            else:
                row_top.place_formula(self.f_b5_int, align="center", valign="center", optical=False)
                self.f_b5_int.opacity = int(255 * vis)
                self.f_b5_int.write(self.screen, frame, int(self.t_b5_cont * fps), int(0.75 * fps), camera=None, animation_style="spark_trace")

        # Bottom Live Counter / Exact Area Row
        dx_cur = (self.b5_riemann.b - self.b5_riemann.a) / float(max(1, n_bars))
        exact_val = self.b5_riemann.compute_exact_integral()
        approx_val = self.b5_riemann.compute_approx_integral() if cont_p < 0.99 else exact_val
        err_val = abs(exact_val - approx_val)

        draw_studio_panel(
            self.screen, (card_cx * sc, cy_bot * sc), (600.0 * sc, 144.0 * sc),
            variant="inset_row", accent=STUDIO_SAGE if is_exact else STUDIO_CORAL, alpha=vis, scale=sc, pad_y=18.0,
        )
        if cont_p < 0.95:
            status_line = f"n = {n_bars} | Δt = {dx_cur:.2f}"
            err_line = f"Gap Error = {err_val:.3f}"
            self.screen.draw_text(status_line, (int(card_cx * sc), int((cy_bot - 26.0) * sc)), font=self.font_mono, color=STUDIO_INK_HERO, alpha=vis, anchor="center")
            self.screen.draw_text(err_line, (int(card_cx * sc), int((cy_bot + 28.0) * sc)), font=self.font_label, color=STUDIO_CORAL if err_val > 0.15 else STUDIO_AMBER, alpha=vis, anchor="center")
        else:
            self.screen.draw_text(f"n -> inf | Area = {exact_val:.2f}", (int(card_cx * sc), int((cy_bot - 26.0) * sc)), font=self.font_mono, color=STUDIO_SAGE, alpha=vis, anchor="center")
            self.screen.draw_text("Error = 0.000  (Exact)", (int(card_cx * sc), int((cy_bot + 28.0) * sc)), font=self.font_label, color=STUDIO_INK_HERO, alpha=vis, anchor="center")

    def draw(self, frame: int) -> None:
        t_sec = frame / float(max(1, self.fps))
        self.micro_motion(frame)

        draw_void_backdrop(self.screen)
        self.bg_aurora.draw(self.screen, frame)
        self._draw_studio_depth(t_sec)

        if t_sec < self.t_b2:
            self._draw_beat1_motion_and_questions(t_sec, frame)
        elif t_sec < self.t_b3:
            self._draw_beat2_differential_zoom(t_sec, frame)
        elif t_sec < self.t_b4:
            self._draw_beat3_derivative_takeaway(t_sec, frame)
        elif t_sec < self.t_b5:
            self._draw_beat4_integral_and_area(t_sec, frame)
        else:
            self._draw_beat5_riemann_infinity(t_sec, frame)


if __name__ == "__main__":
    Scene5.run()
