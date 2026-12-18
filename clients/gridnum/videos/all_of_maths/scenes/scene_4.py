"""Gridnum All of Maths (Phase 4) — Scene 4: Geometry (2D Area, 3D Volume), Coordinate Geometry & Trigonometry."""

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
from engine.geometry import AngleArc
from engine.geometry.three_d import Cuboid3D, GL3DCamera, GL3DLight, GL3DScene, Sphere3D
from engine.geometry.two_d import Circle2D, Rect2D, RegularPolygon2D, RightTriangle2D
from engine.geometry.two_d._geom_helpers import resolve_right_angle_size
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


class Scene4(GameScene):
    """Scene 4 — Geometry (2D Blueprints & 3D Volume), Coordinate Geometry & Trigonometry."""

    def setup(self) -> None:
        self.meta = setup_scene_narration(self, scene_num=4, attach_audio=True, include_bridge_pad=True)
        self.enable_micro_motion(preset="cinematic", amplitude=0.65, pause_gain=0.80, camera_drift=False)

        self.ui = UIRenderer(self, use_gl=True)
        self.font_head = self.get_font("Oswald-Bold.ttf", 92)
        self.font_sub = self.get_font("Oswald-Bold.ttf", 44)
        self.font_card_title = self.get_font("Oswald-Bold.ttf", 38)
        self.font_badge = self.get_font("Inter_24pt-Bold.ttf", 26)
        self.font_label = self.get_font("Inter_24pt-Bold.ttf", 24)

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

        # Deterministic studio bokeh particles unifying diagrams with the aurora studio room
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
            seed=104,
        )
        anchor_cfg = get_video_host_config(head_yaw=0.04, body_yaw=0.03, light_angle=-135.0)
        self.anchor_char = PuppetCharacter(scale_factor=640, config=anchor_cfg, use_gl=True)

        # ── Beat Anchors Locked to scene_4_timeline.json + WAV Silence Valleys ──
        b2_ev = self.timeline.schedule_on_phrase("b2_3d_volume", "लेकिन हमारी दुनिया", lead_sec=0.07, fallback_start=21.71)
        b3_ev = self.timeline.schedule_on_phrase("b3_coord_geom", "Geometry की असली", lead_sec=0.07, fallback_start=38.87)
        b4_ev = self.timeline.schedule_on_phrase("b4_trig_intro", "Geometry से ही", lead_sec=0.07, fallback_start=64.59)
        b5_ev = self.timeline.schedule_on_phrase("b5_trig_ratios", "इसके तीन main", lead_sec=0.07, fallback_start=80.03)

        self.t_b1 = 0.0
        self.t_b2 = float(b2_ev.start_time)   # ~21.71s
        self.t_b3 = float(b3_ev.start_time)   # ~38.87s
        self.t_b4 = float(b4_ev.start_time)   # ~64.59s
        self.t_b5 = float(b5_ev.start_time)   # ~80.03s
        self.t_end = self.meta["total_s"]     # 100.575s (100.025s + 0.55s pad)

        # Internal phrase & word cues verified against scene_4_timeline.json
        self.t_b1_canvas = 4.76               # "लेकिन हमारी physical world को सीधे नापने..."
        self.t_b1_geom = 11.24                # "Geometry"
        self.t_b1_2d = 12.56                  # "इसकी शुरुआत simple 2D shapes से होती है"
        self.t_b1_blueprint = 15.80           # "ज़मीन बाँटने या buildings के blueprints"
        self.t_b1_area = 19.20                # "exact area निकाल सकते हैं"

        self.t_b2_3d = 26.40                  # "इसलिए Geometry आगे बढ़कर 3D में जाती है"
        self.t_b2_vol = 28.80                 # "जहाँ हम volume निकालते हैं"
        self.t_b2_box = 35.15                 # "जैसे एक box"
        self.t_b2_sphere = 35.85              # "या sphere, कितनी जगह घेरता है"

        self.t_b3_alg = 42.65                 # "...Algebra के साथ जोड़ देते हैं"
        self.t_b3_coord = 46.15               # "यहीं आती है Coordinate Geometry"
        self.t_b3_grid = 48.95                # "numbered grid पर रख देती है"
        self.t_b3_point = 51.90               # "यहाँ हर point का अपना एक X और Y coordinate"
        self.t_b3_sh2eq = 56.40               # "geometric shapes को exact equations में लिख सकते हो"
        self.t_b3_eq2sh = 60.10               # "और equations को visual shapes की तरह draw"

        self.t_b4_trig = 68.35                # "Trigonometry"
        self.t_b4_drop = 69.95                # "complex shapes को छोड़कर right triangles को अपना base बनाता है"
        self.t_b4_ang = 74.75                 # "उनके angles"
        self.t_b4_sides = 75.50               # "और sides की लंबाई"
        self.t_b4_rel = 77.05                 # "exact relationship को समझता है"

        self.t_b5_sin = 81.95                 # "sine"
        self.t_b5_cos = 83.00                 # "cosine"
        self.t_b5_tan = 84.00                 # "और tangent"
        self.t_b5_survey = 85.20              # "इनका use करके हमें हर दूरी को खुद जाकर नापने की ज़रूरत नहीं पड़ती"
        self.t_b5_angle = 91.10               # "एक acute angle"
        self.t_b5_side = 92.20                # "और एक side की लंबाई पता हो"
        self.t_b5_reach = 94.15               # "बिना वहाँ पहुँचे भी"
        self.t_b5_calc = 96.10                # "बहुत बड़ी unknown distances आसानी से calculate"

        # ── Beat 1: 2D Shapes & Blueprint Area MObjects + Formulas ──
        self.b1_circle = Circle2D(x=540, y=505, radius=96, color=STUDIO_GLACIER, stroke_color=STUDIO_GLACIER, fill=True, fill_color=STUDIO_GLACIER, fill_opacity=0.14, stroke_width=4.2)
        self.b1_rect = Rect2D(x=960, y=505, width=210, height=168, color=STUDIO_SAGE, stroke_color=STUDIO_SAGE, fill=True, fill_color=STUDIO_SAGE, fill_opacity=0.14, stroke_width=4.2)
        self.b1_tri = RegularPolygon2D(x=1380, y=505, sides=3, circumradius=112, start_angle=90.0, color=STUDIO_AMBER, stroke_color=STUDIO_AMBER, fill=True, fill_color=STUDIO_AMBER, fill_opacity=0.14, stroke_width=4.2)

        self.bp_rect = Rect2D(x=840, y=495, width=480, height=300, color=STUDIO_GLACIER, stroke_color=STUDIO_GLACIER, fill=True, fill_color=STUDIO_GLACIER, fill_opacity=0.10, stroke_width=4.0)
        self.bp_tri = RightTriangle2D(x=1200, y=495, base=240, height=300, orientation=0.0, color=STUDIO_AMBER, stroke_color=STUDIO_AMBER, fill=True, fill_color=STUDIO_AMBER, fill_opacity=0.10, stroke_width=4.0, show_right_angle=True)
        self.f_b1_w = Formula(r"$12\,\text{m}$", font_size=34, color=STUDIO_GLACIER)
        self.f_b1_h = Formula(r"$8\,\text{m}$", font_size=34, color=STUDIO_INK_PRIMARY)
        self.f_b1_t = Formula(r"$6\,\text{m}$", font_size=34, color=STUDIO_AMBER)
        self.f_b1_area = (
            Formula(r"$\text{Area} = (12 \times 8) + \frac{1}{2}(6 \times 8) = 120\,\text{m}^2$", font_size=38, color=STUDIO_INK_HERO)
            .set_symbol_range(0, 4, STUDIO_SAGE)
        )

        # ── Beat 2: ModernGL 3D Volume Scene (Cuboid3D & Sphere3D) ──
        # Note: camera at z=-820 looking toward +z puts +x on screen LEFT and -x on screen RIGHT.
        self.cam3d = GL3DCamera(pos=(0.0, 112.0, -830.0), look_at=(0.0, -28.0, 0.0), fov=45.0)
        self.lights3d = [
            GL3DLight(kind="directional", direction=(0.52, 0.88, -0.78), color=(1.0, 0.96, 0.90), intensity=1.18),
            GL3DLight(kind="directional", direction=(-0.70, 0.35, 0.60), color=(0.45, 0.78, 1.0), intensity=0.68),
        ]
        self.gl3d_scene = GL3DScene(
            width=self.pixel_w,
            height=self.pixel_h,
            camera=self.cam3d,
            lights=self.lights3d,
            contact_shadow=True,
            ground_y=-120.0,
            contact_shadow_alpha=0.45,
        )
        wire_px = max(1.6, 2.4 * self.scale)
        self.box_outer = Cuboid3D(
            width=225, height=180, depth=180,
            pos3d=(240.0, 12.0, 0.0),
            edge_color=STUDIO_GLACIER,
            stroke_width=wire_px,
            edge_alpha=240,
            show_wireframe=True,
        ).as_glass(STUDIO_GLACIER, opacity=0.22, roughness=0.10)
        self.box_inner = Cuboid3D(
            width=188, height=150, depth=150,
            pos3d=(240.0, 12.0, 0.0),
            show_wireframe=False,
        ).as_ceramic(STUDIO_GLACIER, roughness=0.24)
        self.sphere_outer = Sphere3D(
            radius=120, lat_div=24, lon_div=48,
            lat_step=4, lon_step=6,
            pos3d=(-240.0, 12.0, 0.0),
            show_wireframe=True,
            grid_color=STUDIO_AMBER,
            grid_alpha=185,
            grid_width=max(1.1, 1.5 * self.scale),
        ).as_glass(STUDIO_AMBER, opacity=0.18, roughness=0.08)
        self.sphere_outer.back_wire_alpha = 0.22
        self.sphere_inner = Sphere3D(
            radius=96, lat_div=24, lon_div=48,
            pos3d=(-240.0, 12.0, 0.0),
            show_wireframe=False,
        ).as_ceramic(STUDIO_AMBER, roughness=0.22)
        self.gl3d_scene.add(self.box_inner, self.box_outer, self.sphere_inner, self.sphere_outer)

        self.f_b2_box = Formula(r"$V = l \times w \times h$", font_size=44, color=STUDIO_GLACIER)
        self.f_b2_sphere = Formula(r"$V = \frac{4}{3}\pi r^3$", font_size=42, color=STUDIO_AMBER)

        # ── Beat 3: Coordinate Geometry (Gridless LineGraph + Bridge Panel) ──
        self.f_b3_alg_tok = Formula(r"$x^2 + y^2 = r^2$", font_size=44, color=STUDIO_AMBER)
        self.f_b3_pt = Formula(r"$P = (3, 2)$", font_size=42, color=STUDIO_INK_HERO)
        self.f_b3_eq1 = Formula(r"$x^2 + y^2 = 3^2$", font_size=42, color=STUDIO_GLACIER)
        self.f_b3_eq2 = Formula(r"$y = 0.4 x^2 - 2$", font_size=42, color=STUDIO_AMBER)

        self.para_x_max = -10.0
        self.coord_graph = LineGraph(
            x=-315,
            y=48,
            width=540,
            height=540,
            series=[
                {
                    "func": lambda x: (0.4 * (x ** 2) - 2.0) if x <= self.para_x_max else float("nan"),
                    "color": STUDIO_AMBER,
                    "name": "Parabola",
                    "fill": False,
                    "formula": "",
                },
            ],
            x_min=-5,
            x_max=5,
            y_min=-5,
            y_max=5,
            x_step=1,
            y_step=1,
            xticks=[-4, -2, 0, 2, 4],
            yticks=[-4, -2, 0, 2, 4],
            axis_width=3.8,
            axis_color=STUDIO_AXIS,
            line_width=4.6,
            tick_font_size=26,
            show_formula=False,
        )
        self.gcam = _GraphCam(self.pixel_cx, self.pixel_cy, self.scale)

        # ── Beat 4: Trigonometry Foundation (Complex Polygon -> Right Triangle) ──
        self.b4_hex = RegularPolygon2D(
            x=960, y=545, sides=6, circumradius=235, start_angle=30.0,
            color=STUDIO_IRIS, stroke_color=STUDIO_IRIS, fill=True, fill_color=STUDIO_SAPPHIRE, fill_opacity=0.08, stroke_width=3.2,
        )
        self.b4_tri_base = RightTriangle2D(
            x=960, y=535, base=490, height=300, orientation=0.0,
            color=STUDIO_GLACIER, stroke_color=STUDIO_GLACIER, fill=True, fill_color=STUDIO_GLACIER, fill_opacity=0.09,
            stroke_width=4.4, show_right_angle=True,
        )
        self.f_b4_theta = Formula(r"$\theta$", font_size=40, color=STUDIO_AMBER)
        self.f_b4_opp = Formula(r"$\text{Opposite } (a)$", font_size=34, color=STUDIO_GLACIER)
        self.f_b4_adj = Formula(r"$\text{Adjacent } (b)$", font_size=34, color=STUDIO_SAGE)
        self.f_b4_hyp = Formula(r"$\text{Hypotenuse } (c)$", font_size=34, color=STUDIO_AMBER)
        self.f_b4_rel = (
            Formula(r"$a^2 + b^2 = c^2 \quad \longleftrightarrow \quad \theta$", font_size=40, color=STUDIO_INK_HERO)
            .set_symbol_color(0, STUDIO_GLACIER)
            .set_symbol_color(3, STUDIO_SAGE)
            .set_symbol_color(6, STUDIO_AMBER)
            .set_symbol_color(9, STUDIO_AMBER)
        )

        # ── Beat 5: Sine / Cosine / Tangent Cards + Telemetry Unknown Distance ──
        self.f_b5_sin = (
            Formula(r"$\sin\theta = \frac{\text{Opp}}{\text{Hyp}}$", font_size=38, color=STUDIO_INK_HERO)
            .set_symbol_color(1, STUDIO_GLACIER)
            .set_symbol_color(3, STUDIO_GLACIER)
            .set_symbol_color(5, STUDIO_GLACIER)
            .set_symbol_color(6, STUDIO_GLACIER)
            .set_symbol_color(9, STUDIO_AMBER)
            .set_symbol_color(10, STUDIO_AMBER)
            .set_symbol_color(11, STUDIO_AMBER)
        )
        self.f_b5_cos = (
            Formula(r"$\cos\theta = \frac{\text{Adj}}{\text{Hyp}}$", font_size=38, color=STUDIO_INK_HERO)
            .set_symbol_color(3, STUDIO_SAGE)
            .set_symbol_color(5, STUDIO_SAGE)
            .set_symbol_color(7, STUDIO_SAGE)
            .set_symbol_color(8, STUDIO_SAGE)
            .set_symbol_color(9, STUDIO_AMBER)
            .set_symbol_color(10, STUDIO_AMBER)
            .set_symbol_color(11, STUDIO_AMBER)
        )
        self.f_b5_tan = (
            Formula(r"$\tan\theta = \frac{\text{Opp}}{\text{Adj}}$", font_size=38, color=STUDIO_INK_HERO)
            .set_symbol_color(1, STUDIO_AMBER)
            .set_symbol_color(3, STUDIO_GLACIER)
            .set_symbol_color(5, STUDIO_GLACIER)
            .set_symbol_color(6, STUDIO_GLACIER)
            .set_symbol_color(9, STUDIO_SAGE)
            .set_symbol_color(10, STUDIO_SAGE)
            .set_symbol_color(11, STUDIO_SAGE)
        )

        self.f_b5_theta = Formula(r"$\theta = 35^\circ$", font_size=38, color=STUDIO_GLACIER)
        self.f_b5_dist = Formula(r"$d = 500\,\text{m}$", font_size=38, color=STUDIO_SAGE)
        self.f_b5_hq = Formula(r"$H = \text{?}$", font_size=44, color=STUDIO_CORAL)
        self.f_b5_eq = (
            Formula(r"$\tan(35^\circ) = \frac{H}{500}$", font_size=36, color=STUDIO_INK_HERO)
            .set_symbol_color(4, STUDIO_GLACIER)
            .set_symbol_color(5, STUDIO_GLACIER)
            .set_symbol_color(6, STUDIO_GLACIER)
            .set_symbol_color(10, STUDIO_AMBER)
            .set_symbol_color(11, STUDIO_SAGE)
            .set_symbol_color(12, STUDIO_SAGE)
            .set_symbol_color(13, STUDIO_SAGE)
        )
        self.f_b5_sol = (
            Formula(r"$H = 500 \cdot \tan(35^\circ) \approx 350\,\text{m}$", font_size=36, color=STUDIO_INK_HERO)
            .set_symbol_color(0, STUDIO_AMBER)
            .set_symbol_color(2, STUDIO_SAGE)
            .set_symbol_color(3, STUDIO_SAGE)
            .set_symbol_color(4, STUDIO_SAGE)
            .set_symbol_color(10, STUDIO_GLACIER)
            .set_symbol_color(11, STUDIO_GLACIER)
            .set_symbol_color(12, STUDIO_GLACIER)
            .set_symbol_color(15, STUDIO_AMBER)
            .set_symbol_color(16, STUDIO_AMBER)
            .set_symbol_color(17, STUDIO_AMBER)
            .set_symbol_color(18, STUDIO_AMBER)
        )

        # ── Passive Cue Sheet Logging ──
        self.timeline.log_cue(self.t_b1_canvas, "sfx", "sfx_blueprint_snap", label="Sheared lattice snaps into physical blueprint frame")
        self.timeline.log_cue(self.t_b1_geom, "sfx", "sfx_geometry_reveal", label="GEOMETRY headline and 2D shapes draw")
        self.timeline.log_cue(self.t_b1_area, "sfx", "sfx_area_sweep", label="Blueprint exact area sweep and formula")
        self.timeline.log_cue(self.t_b2_3d, "sfx", "sfx_3d_extrude", label="2D plane rises into 3D Cuboid and Sphere")
        self.timeline.log_cue(self.t_b2_vol, "sfx", "sfx_volume_fill", label="Volumetric interiors rise inside Box and Sphere")
        self.timeline.log_cue(self.t_b3_coord, "sfx", "sfx_coord_axes", label="Coordinate Geometry axes and numbered grid")
        self.timeline.log_cue(self.t_b3_point, "sfx", "sfx_point_plot", label="Point (3, 2) projections lock on grid")
        self.timeline.log_cue(self.t_b3_sh2eq, "sfx", "sfx_circle_equation", label="Circle maps to x^2 + y^2 = 3^2")
        self.timeline.log_cue(self.t_b3_eq2sh, "sfx", "sfx_equation_parabola", label="Equation plots parabola on grid")
        self.timeline.log_cue(self.t_b4_trig, "sfx", "sfx_trig_triangle", label="Complex polygon distills into Right Triangle")
        self.timeline.log_cue(self.t_b5_sin, "sfx", "sfx_trig_triad", label="Sine, Cosine, Tangent cards reveal")
        self.timeline.log_cue(self.t_b5_survey, "sfx", "sfx_survey_beam", label="Line-of-sight laser calculates unknown tower height")
        save_scene_cues(self, scene_num=4)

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
            cx - 185.0 * sc,
            cy + 52.0 * sc,
            cx + 185.0 * sc,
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

    def _draw_beat1_geometry_2d(self, t_sec: float, frame: int) -> None:
        """0.00s -> 21.71s: Linear Algebra Bridge -> Physical Blueprint Canvas -> 2D Shapes & Exact Area."""
        sc = self.scale
        fps = max(1, int(self.fps))
        canvas = self.screen.canvas

        a_in = ease_out(sec_window(t_sec, 0.0, 0.55))
        a_out = 1.0 - ease_io(sec_window(t_sec, self.t_b2 - 0.55, 0.55))
        vis = a_in * a_out
        if vis <= 0.01:
            return

        # Phase 1A: Studio Host on Left (0.00s -> 11.40s) + Right Stage Lattice->Blueprint Snap
        host_exit = ease_io(sec_window(t_sec, 10.65, 0.85))
        host_vis = vis * (1.0 - host_exit)
        if host_vis > 0.01:
            hx = lerp(405.0, 310.0, host_exit)
            rim = STUDIO_IRIS if t_sec < self.t_b1_canvas else STUDIO_GLACIER
            self._draw_host(t_sec, hx, host_vis, rim_color=rim)

        # Heading arrives cleanly on "Geometry" (~11.24s)
        head_a = vis * ease_out(sec_window(t_sec, self.t_b1_geom - 0.15, 0.55))
        self._draw_heading("GEOMETRY", head_a, accent=STUDIO_GLACIER)

        # Right-stage Bridge Lattice -> Physical Blueprint Canvas (0.00s -> 12.60s)
        bridge_out = 1.0 - ease_io(sec_window(t_sec, self.t_b1_2d - 0.20, 0.55))
        bridge_a = vis * bridge_out
        if bridge_a > 0.01:
            bcx = lerp(1285.0, self.CX, ease_io(sec_window(t_sec, 10.75, 0.85))) * sc
            bcy = 530.0 * sc
            snap_u = ease_io(sec_window(t_sec, self.t_b1_canvas, 0.90))
            shear_k = lerp(0.58, 0.0, snap_u)
            half_w = lerp(185.0, 250.0, snap_u) * sc
            half_h = lerp(165.0, 175.0, snap_u) * sc

            draw_studio_glow_circle(canvas, bcx, bcy, 290.0 * sc, STUDIO_GLACIER if snap_u > 0.4 else STUDIO_IRIS, alpha=0.11 * bridge_a)

            # Holographic 4x4 grid snapping from sheared abstract space -> orthogonal blueprint frame
            grid_col = STUDIO_GLACIER if snap_u > 0.45 else STUDIO_IRIS
            for idx_k in range(-2, 3):
                u = idx_k / 2.0
                vx0, vy0 = bcx + u * half_w - shear_k * (-half_h), bcy - half_h
                vx1, vy1 = bcx + u * half_w - shear_k * half_h, bcy + half_h
                canvas.drawLine(vx0, vy0, vx1, vy1, skia.Paint(AntiAlias=True, StrokeWidth=(2.0 if abs(idx_k) == 2 else 1.2) * sc, Color=to_skia(grid_col, int((150 if abs(idx_k) == 2 else 65) * bridge_a))))
                hy0 = bcy + u * half_h
                hx0, hx1 = bcx - half_w - shear_k * (u * half_h), bcx + half_w - shear_k * (u * half_h)
                canvas.drawLine(hx0, hy0, hx1, hy0, skia.Paint(AntiAlias=True, StrokeWidth=(2.0 if abs(idx_k) == 2 else 1.2) * sc, Color=to_skia(grid_col, int((150 if abs(idx_k) == 2 else 65) * bridge_a))))

            # Physical measurement depiction after lattice snaps orthogonal: triangle geometry + 90° marker + W/H dimension calipers
            if snap_u > 0.25:
                cal_a = bridge_a * ease_out((snap_u - 0.25) / 0.75)
                shape_u = ease_io(sec_window(t_sec, self.t_b1_canvas + 0.30, 1.05))
                if shape_u > 0.02:
                    tri_w = half_w * 1.16
                    tri_h = half_h * 1.12
                    v_top = (bcx - tri_w * 0.45, bcy - tri_h * 0.50)
                    v_90 = (bcx - tri_w * 0.45, bcy + tri_h * 0.50)
                    v_rgt = (bcx + tri_w * 0.55, bcy + tri_h * 0.50)
                    tri_full = skia.Path()
                    tri_full.moveTo(*v_90)
                    tri_full.lineTo(*v_rgt)
                    tri_full.lineTo(*v_top)
                    tri_full.close()
                    if shape_u > 0.55:
                        fill_u = clamp01((shape_u - 0.55) / 0.45)
                        canvas.drawPath(tri_full, skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style, Color=to_skia(STUDIO_AMBER, int(36 * cal_a * fill_u))))
                    pm_t = skia.PathMeasure(tri_full, False)
                    tri_sub = skia.Path()
                    pm_t.getSegment(0.0, pm_t.getLength() * clamp01(shape_u), tri_sub, True)
                    draw_luminous_path(canvas, tri_sub, STUDIO_AMBER, base_width=2.8, alpha=0.92 * cal_a, scale=sc)
                    if shape_u > 0.65:
                        ra_u = clamp01((shape_u - 0.65) / 0.35)
                        ra_s = resolve_right_angle_size(min(tri_w, tri_h), sc)
                        ra_sq = skia.Path()
                        ra_sq.moveTo(v_90[0], v_90[1] - ra_s)
                        ra_sq.lineTo(v_90[0] + ra_s, v_90[1] - ra_s)
                        ra_sq.lineTo(v_90[0] + ra_s, v_90[1])
                        draw_luminous_path(canvas, ra_sq, STUDIO_AMBER, base_width=2.0, alpha=0.88 * cal_a * ra_u, scale=sc)

                # Bottom horizontal caliper + end-stop ticks & Left vertical caliper (measuring physical distance)
                cal_u = ease_out(sec_window(t_sec, self.t_b1_canvas + 0.45, 0.80))
                if cal_u > 0.02:
                    dim_y = bcy + half_h + 26.0 * sc
                    tk_h = 8.0 * sc
                    x_end = lerp(bcx - half_w, bcx + half_w, cal_u)
                    dp = skia.Path()
                    dp.moveTo(bcx - half_w, dim_y)
                    dp.lineTo(x_end, dim_y)
                    dp.moveTo(bcx - half_w, dim_y - tk_h)
                    dp.lineTo(bcx - half_w, dim_y + tk_h)
                    dp.moveTo(x_end, dim_y - tk_h)
                    dp.lineTo(x_end, dim_y + tk_h)
                    # Left vertical height caliper
                    dim_x = bcx - half_w - 26.0 * sc
                    y_end = lerp(bcy + half_h, bcy - half_h, cal_u)
                    dp.moveTo(dim_x, bcy + half_h)
                    dp.lineTo(dim_x, y_end)
                    dp.moveTo(dim_x - tk_h, bcy + half_h)
                    dp.lineTo(dim_x + tk_h, bcy + half_h)
                    dp.moveTo(dim_x - tk_h, y_end)
                    dp.lineTo(dim_x + tk_h, y_end)
                    draw_luminous_path(canvas, dp, STUDIO_GLACIER, base_width=1.8, alpha=0.80 * cal_a, scale=sc)

        # Phase 1B-1: Three Sequential 2D Shapes (12.56s -> 15.80s)
        shapes_out = 1.0 - ease_io(sec_window(t_sec, self.t_b1_blueprint - 0.15, 0.50))
        shapes_vis = vis * ease_out(sec_window(t_sec, self.t_b1_2d, 0.35)) * shapes_out
        if shapes_vis > 0.01 and t_sec >= self.t_b1_2d:
            shape_items = (
                (self.b1_circle, 540.0, STUDIO_GLACIER, 0.00),
                (self.b1_rect, 960.0, STUDIO_SAGE, 0.30),
                (self.b1_tri, 1380.0, STUDIO_AMBER, 0.60),
            )
            for idx_s, (shp, sx_log, scol, delay) in enumerate(shape_items):
                prog = ease_out(sec_window(t_sec, self.t_b1_2d + delay, 0.72))
                if prog <= 0.01:
                    continue
                bob = math.sin((t_sec - self.t_b1_2d) * 1.8 + idx_s * 1.4) * 4.0
                draw_studio_glow_circle(canvas, sx_log * sc, (505.0 + bob) * sc, 175.0 * sc, scol, alpha=0.14 * shapes_vis * prog)
                shp.y = 505.0 + bob
                shp.progress = prog
                shp.opacity = int(255 * shapes_vis)
                shp.draw(self.screen, camera=None)

        # Phase 1B-2: Architectural Blueprint Floorplan + Land Partition + Exact Area (15.70s -> 21.71s)
        if t_sec >= self.t_b1_blueprint - 0.10:
            bp_in = ease_out(sec_window(t_sec, self.t_b1_blueprint - 0.10, 0.55))
            bp_a = vis * bp_in
            bp_zoom = 1.0 + 0.035 * ease_io(sec_window(t_sec, self.t_b1_blueprint, 5.2))
            canvas.save()
            canvas.translate(self.pixel_cx, 505.0 * sc)
            canvas.scale(bp_zoom, bp_zoom)
            canvas.translate(-self.pixel_cx, -505.0 * sc)

            draw_studio_glow_circle(canvas, self.pixel_cx, 495.0 * sc, 360.0 * sc, STUDIO_GLACIER, alpha=0.10 * bp_a)

            area_u = ease_io(sec_window(t_sec, self.t_b1_area, 0.95))
            scan_x_log = lerp(600.0, 1320.0, area_u)

            # Progressive left-to-right area fill reveal strictly trailing the height-matched scanner
            if area_u > 0.01:
                fill_rect_u = clamp01((scan_x_log - 600.0) / 480.0)
                fill_tri_u = clamp01((scan_x_log - 1080.0) / 240.0)
                if fill_rect_u > 0.01:
                    canvas.save()
                    canvas.clipRect(skia.Rect.MakeLTRB(600.0 * sc, 345.0 * sc, min(1080.0, scan_x_log) * sc, 645.0 * sc))
                    canvas.drawRect(
                        skia.Rect.MakeLTRB(600.0 * sc, 345.0 * sc, 1080.0 * sc, 645.0 * sc),
                        skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_GLACIER, int(46 * bp_a))),
                    )
                    canvas.restore()
                if fill_tri_u > 0.01:
                    tri_fill_p = skia.Path()
                    tri_fill_p.moveTo(1080.0 * sc, 345.0 * sc)
                    tri_fill_p.lineTo(1320.0 * sc, 645.0 * sc)
                    tri_fill_p.lineTo(1080.0 * sc, 645.0 * sc)
                    tri_fill_p.close()
                    canvas.save()
                    canvas.clipPath(tri_fill_p, doAntiAlias=True)
                    canvas.clipRect(skia.Rect.MakeLTRB(1080.0 * sc, 345.0 * sc, scan_x_log * sc, 645.0 * sc))
                    canvas.drawPath(tri_fill_p, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_AMBER, int(52 * bp_a))))
                    canvas.restore()

            self.bp_rect.progress = ease_out(sec_window(t_sec, self.t_b1_blueprint - 0.05, 0.75))
            self.bp_rect.fill_opacity = 0.10
            self.bp_rect.opacity = int(255 * bp_a)
            self.bp_rect.draw(self.screen, camera=None)

            self.bp_tri.progress = ease_out(sec_window(t_sec, self.t_b1_blueprint + 0.25, 0.75))
            self.bp_tri.fill_opacity = 0.10
            self.bp_tri.opacity = int(255 * bp_a)
            self.bp_tri.draw(self.screen, camera=None)

            # Luminous partition seam & shape-matched vertical area scanline (locks to rectangle height, then glides down triangle hypotenuse)
            part_u = ease_out(sec_window(t_sec, self.t_b1_blueprint + 0.15, 0.60))
            if part_u > 0.01:
                px_wall = 1080.0 * sc
                py0 = 345.0 * sc
                py1 = lerp(345.0, 645.0, part_u) * sc
                pp = skia.Path()
                pp.moveTo(px_wall, py0)
                pp.lineTo(px_wall, py1)
                draw_luminous_path(canvas, pp, STUDIO_SAGE, base_width=3.2, alpha=0.90 * bp_a, scale=sc)

            if 0.01 < area_u < 0.99:
                if scan_x_log <= 1080.0:
                    scan_top_y = 345.0
                    scan_col = STUDIO_GLACIER
                else:
                    scan_top_y = lerp(345.0, 645.0, clamp01((scan_x_log - 1080.0) / 240.0))
                    scan_col = STUDIO_AMBER
                scan_bot_y = 645.0
                if scan_bot_y - scan_top_y > 2.0:
                    scan_x = scan_x_log * sc
                    sp_path = skia.Path()
                    sp_path.moveTo(scan_x, scan_top_y * sc)
                    sp_path.lineTo(scan_x, scan_bot_y * sc)
                    scan_a = clamp01(math.sin(area_u * math.pi) * 1.35) * bp_a
                    draw_luminous_path(canvas, sp_path, scan_col, base_width=2.8, alpha=0.92 * scan_a, scale=sc)
                    draw_studio_glow_circle(canvas, scan_x, scan_top_y * sc, 15.0 * sc, scan_col, alpha=0.80 * scan_a)
                    canvas.drawCircle(scan_x, scan_top_y * sc, 4.2 * sc, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_INK_HERO, int(255 * scan_a))))

            # Clean Architectural Dimension Callouts outside blueprint walls
            dim_a = bp_a * ease_out(sec_window(t_sec, self.t_b1_blueprint + 0.55, 0.45))
            if dim_a > 0.01:
                with self.logical_canvas():
                    self.f_b1_w.place_centered(840.0, 682.0, optical=True)
                    self.f_b1_w.opacity = int(245 * dim_a)
                    self.f_b1_w.draw(self.screen, camera=None)

                    self.f_b1_t.place_centered(1200.0, 682.0, optical=True)
                    self.f_b1_t.opacity = int(245 * dim_a)
                    self.f_b1_t.draw(self.screen, camera=None)

                    self.f_b1_h.place_centered(548.0, 495.0, optical=True)
                    self.f_b1_h.opacity = int(245 * dim_a)
                    self.f_b1_h.draw(self.screen, camera=None)

            canvas.restore()

            # Exact Area Readout Bar (19.20s -> 21.71s) with generous horizontal and vertical padding
            if t_sec >= self.t_b1_area:
                eq_a = bp_a * ease_out(sec_window(t_sec, self.t_b1_area, 0.45))
                panel_w_log = max(940.0, self.f_b1_area.get_width() + 130.0)
                panel_h_log = max(156.0, self.f_b1_area.get_height() + 54.0)
                panel_layout = draw_studio_panel(
                    self.screen,
                    (self.pixel_cx, 848.0 * sc),
                    (panel_w_log * sc, panel_h_log * sc),
                    variant="inset_row",
                    accent=STUDIO_SAGE,
                    secondary_accent=STUDIO_AMBER,
                    alpha=eq_a,
                    scale=sc,
                    pad_y=18.0,
                    return_layout=True,
                )
                with self.logical_canvas():
                    panel_layout.place_formula(self.f_b1_area, align="center", valign="center", optical=True)
                    self.f_b1_area.opacity = int(255 * eq_a)
                    self.f_b1_area.write(self.screen, frame, int(self.t_b1_area * fps), int(0.85 * fps), camera=None, animation_style="spark_trace")

    def _draw_beat2_3d_volume(self, t_sec: float, frame: int) -> None:
        """21.71s -> 38.87s: Host Flat-World Pivot -> Full-Stage ModernGL 3D Cuboid & Sphere Volume."""
        sc = self.scale
        fps = max(1, int(self.fps))
        canvas = self.screen.canvas

        a_in = ease_out(sec_window(t_sec, self.t_b2, 0.55))
        a_out = 1.0 - ease_io(sec_window(t_sec, self.t_b3 - 0.55, 0.55))
        vis = a_in * a_out
        if vis <= 0.01:
            return

        # Phase 2A: Host Left + Flat 2D Plane Tilting into 3D (21.71s -> 26.85s)
        host_exit = ease_io(sec_window(t_sec, self.t_b2_3d - 0.35, 0.85))
        host_vis = vis * (1.0 - host_exit)
        if host_vis > 0.01:
            hx = lerp(405.0, 310.0, host_exit)
            self._draw_host(t_sec, hx, host_vis, rim_color=STUDIO_AMBER)

        flat_out = 1.0 - ease_io(sec_window(t_sec, self.t_b2_3d + 0.10, 0.55))
        flat_vis = vis * flat_out
        if flat_vis > 0.01:
            fcx = lerp(1285.0, self.CX, ease_io(sec_window(t_sec, self.t_b2_3d - 0.25, 0.80))) * sc
            fcy = 535.0 * sc
            tilt_u = ease_io(sec_window(t_sec, 24.70, 1.85))
            draw_studio_glow_circle(canvas, fcx, fcy, 250.0 * sc, STUDIO_GLACIER, alpha=0.10 * flat_vis)
            hw = 175.0 * sc
            hh = lerp(175.0, 68.0, tilt_u) * sc
            skew = lerp(0.0, 58.0, tilt_u) * sc
            quad = skia.Path()
            quad.moveTo(fcx - hw + skew, fcy - hh)
            quad.lineTo(fcx + hw + skew, fcy - hh)
            quad.lineTo(fcx + hw - skew, fcy + hh)
            quad.lineTo(fcx - hw - skew, fcy + hh)
            quad.close()
            canvas.drawPath(quad, skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style, Color=to_skia(STUDIO_GLACIER, int(34 * flat_vis))))
            draw_luminous_path(canvas, quad, STUDIO_GLACIER, base_width=3.2, alpha=flat_vis, scale=sc)

        # Phase 2B: Full-Stage ModernGL 3D Geometry & Volume (26.35s -> 38.87s)
        head_a = vis * ease_out(sec_window(t_sec, self.t_b2_3d, 0.55))
        self._draw_heading("3D GEOMETRY", head_a, accent=STUDIO_AMBER)

        if t_sec >= self.t_b2_3d - 0.05:
            s3d_in = ease_out(sec_window(t_sec, self.t_b2_3d - 0.05, 0.70))
            s3d_vis = vis * s3d_in

            # Continuous camera orbit for tactile 3D parallax
            orbit_t = t_sec - self.t_b2_3d
            cam_ang = 0.28 * math.sin(orbit_t * 0.42)
            self.cam3d.pos = (830.0 * math.sin(cam_ang), 132.0 + 16.0 * math.cos(orbit_t * 0.55), -830.0 * math.cos(cam_ang))
            self.cam3d.look_at = (0.0, -28.0, 0.0)

            # Volumetric fill expand uniformly from the exact center inside Box & Sphere
            vol_u = ease_io(sec_window(t_sec, self.t_b2_vol, 3.8))
            box_fill = lerp(0.08, 1.0, vol_u)
            sph_fill = lerp(0.08, 1.0, ease_io(sec_window(t_sec, self.t_b2_vol + 0.35, 3.8)))

            # Emphasis pulse when narrator names "box" and "sphere"
            box_focus = 1.0 + 0.055 * math.sin(math.pi * sec_window(t_sec, self.t_b2_box, 1.15))
            sph_focus = 1.0 + 0.055 * math.sin(math.pi * sec_window(t_sec, self.t_b2_sphere, 1.15))

            rot_y = orbit_t * 22.0
            self.box_outer.set_rotation(rx=-14.0, ry=rot_y + 24.0, rz=0.0)
            self.box_outer.set_scale(box_focus)
            self.box_outer.opacity = int(255 * s3d_vis)

            self.box_inner.set_rotation(rx=-14.0, ry=rot_y + 24.0, rz=0.0)
            self.box_inner.set_pos3d(240.0, 12.0, 0.0)
            self.box_inner.set_scale(box_focus * box_fill)
            self.box_inner.opacity = int(235 * s3d_vis * clamp01(vol_u * 2.4 + 0.15))

            self.sphere_outer.set_rotation(rx=12.0, ry=-rot_y * 0.85, rz=0.0)
            self.sphere_outer.set_scale(sph_focus)
            self.sphere_outer.opacity = int(255 * s3d_vis)

            self.sphere_inner.set_rotation(rx=12.0, ry=-rot_y * 0.85, rz=0.0)
            self.sphere_inner.set_pos3d(-240.0, 12.0, 0.0)
            self.sphere_inner.set_scale(sph_focus * sph_fill)
            self.sphere_inner.opacity = int(235 * s3d_vis * clamp01(vol_u * 2.4 + 0.15))

            draw_studio_glow_circle(canvas, 610.0 * sc, 480.0 * sc, 250.0 * sc, STUDIO_GLACIER, alpha=0.11 * s3d_vis)
            draw_studio_glow_circle(canvas, 1310.0 * sc, 480.0 * sc, 250.0 * sc, STUDIO_AMBER, alpha=0.11 * s3d_vis)

            self.gl3d_scene.opacity = int(255 * s3d_vis)
            self.gl3d_scene.draw(self.screen)

            # Volume Formula Pills below Box (LEFT) & Sphere (RIGHT) with generous padding for fractions
            b2_pill_w = max(500.0, self.f_b2_box.get_width() + 130.0)
            b2_pill_h = max(178.0, self.f_b2_sphere.get_height() + 58.0)
            if t_sec >= self.t_b2_box:
                b_a = s3d_vis * ease_out(sec_window(t_sec, self.t_b2_box, 0.45))
                box_layout = draw_studio_panel(
                    self.screen,
                    (610.0 * sc, 855.0 * sc),
                    (b2_pill_w * sc, b2_pill_h * sc),
                    variant="inset_row",
                    accent=STUDIO_GLACIER,
                    alpha=b_a,
                    scale=sc,
                    pad_y=20.0,
                    return_layout=True,
                )
                with self.logical_canvas():
                    box_layout.place_formula(self.f_b2_box, align="center", valign="center", optical=True)
                    self.f_b2_box.opacity = int(255 * b_a)
                    self.f_b2_box.write(self.screen, frame, int(self.t_b2_box * fps), int(0.65 * fps), camera=None, animation_style="spark_trace")

            if t_sec >= self.t_b2_sphere:
                s_a = s3d_vis * ease_out(sec_window(t_sec, self.t_b2_sphere, 0.45))
                sph_layout = draw_studio_panel(
                    self.screen,
                    (1310.0 * sc, 855.0 * sc),
                    (b2_pill_w * sc, b2_pill_h * sc),
                    variant="inset_row",
                    accent=STUDIO_AMBER,
                    alpha=s_a,
                    scale=sc,
                    pad_y=20.0,
                    return_layout=True,
                )
                with self.logical_canvas():
                    sph_layout.place_formula(self.f_b2_sphere, align="center", valign="center", optical=True)
                    self.f_b2_sphere.opacity = int(255 * s_a)
                    self.f_b2_sphere.write(self.screen, frame, int(self.t_b2_sphere * fps), int(0.65 * fps), camera=None, animation_style="spark_trace")

    def _draw_beat3_coordinate_geometry(self, t_sec: float, frame: int) -> None:
        """38.87s -> 64.59s: Center Host Fusion Intro -> Coordinate Plane, Point (3,2), Circle<->Equation & Equation<->Parabola."""
        sc = self.scale
        fps = max(1, int(self.fps))
        canvas = self.screen.canvas

        a_in = ease_out(sec_window(t_sec, self.t_b3, 0.55))
        a_out = 1.0 - ease_io(sec_window(t_sec, self.t_b4 - 0.55, 0.55))
        vis = a_in * a_out
        if vis <= 0.01:
            return

        # Phase 3A: Studio Left Presenter + Right-Stage GEOMETRY + ALGEBRA Fusion Tree (38.87s -> 46.15s)
        if t_sec < self.t_b3_coord + 0.55:
            f_in = ease_out(sec_window(t_sec, self.t_b3, 0.50))
            f_out = 1.0 - ease_in(sec_window(t_sec, self.t_b3_coord - 0.10, 0.55))
            fa = vis * f_in * f_out
            if fa > 0.01:
                host_exit = ease_io(sec_window(t_sec, self.t_b3_coord - 0.45, 0.70))
                hx = lerp(405.0, 310.0, host_exit)
                push_u = ease_io(sec_window(t_sec, self.t_b3, self.t_b3_coord - self.t_b3))
                self._draw_host(t_sec, hx, fa * (1.0 - host_exit * 0.4), rim_color=STUDIO_GLACIER, push_zoom=lerp(1.00, 1.03, push_u))

                # Right-stage card geometry (completely clear of left presenter x=405)
                geom_cx, cards_cy = 1015.0, 585.0
                alg_cx = 1565.0
                alg_w_log = max(405.0, self.f_b3_alg_tok.get_width() + 100.0)
                geom_w_log = 385.0
                card_h_log = 152.0

                # Left-of-stage GEOMETRY card (39.15s)
                geom_u = ease_out(sec_window(t_sec, self.t_b3 + 0.25, 0.55))
                if geom_u > 0.01:
                    ga = fa * geom_u
                    draw_studio_panel(
                        self.screen, (geom_cx * sc, cards_cy * sc), (geom_w_log * sc, card_h_log * sc),
                        variant="inset_row", accent=STUDIO_GLACIER, alpha=ga, scale=sc, pad_y=16.0,
                    )
                    tcx, tcy = (geom_cx - 102.0) * sc, cards_cy * sc
                    tri_p = skia.Path()
                    tri_p.moveTo(tcx, tcy - 24.0 * sc)
                    tri_p.lineTo(tcx - 26.0 * sc, tcy + 20.0 * sc)
                    tri_p.lineTo(tcx + 26.0 * sc, tcy + 20.0 * sc)
                    tri_p.close()
                    draw_luminous_path(canvas, tri_p, STUDIO_GLACIER, base_width=2.4, alpha=ga, scale=sc)
                    self.screen.draw_text("GEOMETRY", (int((geom_cx + 38.0) * sc), int(cards_cy * sc)), font=self.font_badge, color=STUDIO_INK_HERO, alpha=ga, anchor="center")

                # Right-of-stage ALGEBRA card (on "Algebra" ~42.65s)
                alg_u = ease_out(sec_window(t_sec, self.t_b3_alg - 0.10, 0.50))
                if alg_u > 0.01:
                    aa = fa * alg_u
                    r_lay = draw_studio_panel(
                        self.screen, (alg_cx * sc, cards_cy * sc), (alg_w_log * sc, card_h_log * sc),
                        variant="inset_row", accent=STUDIO_AMBER, alpha=aa, scale=sc, pad_y=16.0, return_layout=True,
                    )
                    with self.logical_canvas():
                        r_lay.place_formula(self.f_b3_alg_tok, align="center", valign="center", optical=True)
                        self.f_b3_alg_tok.opacity = int(255 * aa)
                        self.f_b3_alg_tok.write(self.screen, frame, int((self.t_b3_alg - 0.10) * fps), int(0.60 * fps), camera=None, animation_style="spark_trace")

                    # Subtle '+' operator between GEOMETRY and ALGEBRA cards
                    mid_x = (geom_cx + geom_w_log * 0.5 + alg_cx - alg_w_log * 0.5) * 0.5 * sc
                    plus_r = 14.0 * sc * ease_out(alg_u)
                    plus_p = skia.Path()
                    plus_p.moveTo(mid_x - plus_r, cards_cy * sc)
                    plus_p.lineTo(mid_x + plus_r, cards_cy * sc)
                    plus_p.moveTo(mid_x, cards_cy * sc - plus_r)
                    plus_p.lineTo(mid_x, cards_cy * sc + plus_r)
                    draw_luminous_path(canvas, plus_p, STUDIO_INK_HERO, base_width=2.6, alpha=0.85 * aa, scale=sc)

                # Upward Bezier fusion tree into Coordinate Axes node on "जोड़ देते हैं" (~43.75s)
                join_u = ease_io(sec_window(t_sec, 43.75, 1.15))
                if join_u > 0.01:
                    ja = fa * join_u
                    node_cx_log, node_cy_log = 1285.0, 315.0
                    node_r_log = 63.0
                    top_y_cards = (cards_cy - card_h_log * 0.5) * sc
                    bot_y_node = (node_cy_log + node_r_log) * sc

                    for sx_log, scol in ((geom_cx, STUDIO_GLACIER), (alg_cx, STUDIO_AMBER)):
                        p_arc = skia.Path()
                        p_arc.moveTo(sx_log * sc, top_y_cards)
                        c1y = lerp(top_y_cards, bot_y_node, 0.55)
                        c2x = lerp(sx_log * sc, node_cx_log * sc, 0.72)
                        p_arc.cubicTo(sx_log * sc, c1y, c2x, bot_y_node + 22.0 * sc, node_cx_log * sc, bot_y_node)
                        # Trim progressive draw cleanly with Skia PathMeasure
                        pm = skia.PathMeasure(p_arc, False)
                        sub_p = skia.Path()
                        pm.getSegment(0.0, pm.getLength() * clamp01(join_u), sub_p, True)
                        draw_luminous_path(canvas, sub_p, scol, base_width=2.8, alpha=0.88 * ja, scale=sc)

                    # Coordinate Geometry Emblem (arrowed X/Y axes + ticks + plotted parabola) blooms at apex (1285, 315)
                    node_u = ease_overshoot(sec_window(t_sec, 44.30, 0.65))
                    if node_u > 0.01:
                        na = fa * clamp01(node_u)
                        draw_studio_glow_circle(canvas, node_cx_log * sc, node_cy_log * sc, 136.0 * sc, STUDIO_GLACIER, alpha=0.22 * na)
                        draw_studio_panel(
                            self.screen, (node_cx_log * sc, node_cy_log * sc), (168.0 * sc, 126.0 * sc),
                            variant="callout_badge", accent=STUDIO_GLACIER, secondary_accent=STUDIO_AMBER, alpha=na, scale=sc,
                        )
                        nx_px, ny_px = node_cx_log * sc, (node_cy_log + 4.0) * sc
                        ax_x, ax_y = 50.0 * sc, 39.0 * sc
                        ah_l, ah_w = 7.0 * sc, 4.2 * sc
                        tk = 3.2 * sc
                        ax_p = skia.Path()
                        # Horizontal X-axis + ticks + arrowheads
                        ax_p.moveTo(nx_px - ax_x, ny_px)
                        ax_p.lineTo(nx_px + ax_x, ny_px)
                        ax_p.moveTo(nx_px - ax_x + ah_l, ny_px - ah_w)
                        ax_p.lineTo(nx_px - ax_x, ny_px)
                        ax_p.lineTo(nx_px - ax_x + ah_l, ny_px + ah_w)
                        ax_p.moveTo(nx_px + ax_x - ah_l, ny_px - ah_w)
                        ax_p.lineTo(nx_px + ax_x, ny_px)
                        ax_p.lineTo(nx_px + ax_x - ah_l, ny_px + ah_w)
                        for sgn in (-1.0, 1.0):
                            ax_p.moveTo(nx_px + sgn * 22.0 * sc, ny_px - tk)
                            ax_p.lineTo(nx_px + sgn * 22.0 * sc, ny_px + tk)
                        # Vertical Y-axis + ticks + arrowheads
                        ax_p.moveTo(nx_px, ny_px + ax_y)
                        ax_p.lineTo(nx_px, ny_px - ax_y)
                        ax_p.moveTo(nx_px - ah_w, ny_px - ax_y + ah_l)
                        ax_p.lineTo(nx_px, ny_px - ax_y)
                        ax_p.lineTo(nx_px + ah_w, ny_px - ax_y + ah_l)
                        ax_p.moveTo(nx_px - ah_w, ny_px + ax_y - ah_l)
                        ax_p.lineTo(nx_px, ny_px + ax_y)
                        ax_p.lineTo(nx_px + ah_w, ny_px + ax_y - ah_l)
                        for sgn in (-1.0, 1.0):
                            ax_p.moveTo(nx_px - tk, ny_px + sgn * 18.0 * sc)
                            ax_p.lineTo(nx_px + tk, ny_px + sgn * 18.0 * sc)
                        draw_luminous_path(canvas, ax_p, STUDIO_AXIS, base_width=2.0, alpha=0.90 * na, scale=sc)

                        # Smooth sweeping parabola plotted across the arrowed axes
                        crv_u = ease_io(clamp01((node_u - 0.18) / 0.82))
                        if crv_u > 0.02:
                            crv_p = skia.Path()
                            c_steps = max(4, int(28 * crv_u))
                            for ci in range(c_steps + 1):
                                frac = (ci / float(c_steps)) * crv_u
                                dx_c = lerp(-34.0, 34.0, frac)
                                dy_c = 16.0 - 0.038 * (dx_c ** 2)
                                px_c, py_c = nx_px + dx_c * sc, ny_px + dy_c * sc
                                if ci == 0:
                                    crv_p.moveTo(px_c, py_c)
                                else:
                                    crv_p.lineTo(px_c, py_c)
                            draw_luminous_gradient_path(
                                canvas, crv_p, (nx_px - 34.0 * sc, ny_px), (nx_px + 34.0 * sc, ny_px),
                                (STUDIO_GLACIER, STUDIO_INK_HERO, STUDIO_AMBER), base_width=2.8, alpha=0.96 * na, scale=sc,
                            )

        # Phase 3B: Coordinate Geometry Stage (46.15s -> 64.59s)
        if t_sec >= self.t_b3_coord:
            ca = vis * ease_out(sec_window(t_sec, self.t_b3_coord, 0.55))
            self._draw_heading("COORDINATE GEOMETRY", ca, accent=STUDIO_GLACIER)

            # Establish axes cleanly first (46.3s -> 47.6s), then reveal parabola at 60.85s
            axes_u = ease_out(sec_window(t_sec, self.t_b3_coord + 0.15, 1.25))
            para_u = ease_io(sec_window(t_sec, self.t_b3_eq2sh + 0.75, 2.25))
            self.para_x_max = lerp(-3.8, 3.8, para_u) if t_sec >= self.t_b3_eq2sh + 0.75 else -10.0

            # Gentle continuous optical push-in scoped strictly to the left Coordinate Graph stage (centered at graph origin 645, 588)
            stage_push = 1.0 + 0.032 * ease_io(sec_window(t_sec, self.t_b3_coord, 17.5))
            canvas.save()
            canvas.translate(645.0 * sc, 588.0 * sc)
            canvas.scale(stage_push, stage_push)
            canvas.translate(-645.0 * sc, -588.0 * sc)

            # Requested "numbered grid" (explicitly spoken at 48.95s): subtle clipped coordinate lattice
            grid_u = ease_out(sec_window(t_sec, self.t_b3_grid, 0.85))
            if grid_u > 0.01:
                ga = ca * grid_u
                wx0, wy0 = self.coord_graph.coords_to_world(-5.0, 5.0)
                wx1, wy1 = self.coord_graph.coords_to_world(5.0, -5.0)
                px0, py0 = self.gcam.transform(wx0, wy0)
                px1, py1 = self.gcam.transform(wx1, wy1)
                canvas.save()
                canvas.clipRect(skia.Rect.MakeLTRB(px0, py0, px1, py1))
                for k in range(-4, 5):
                    if k == 0:
                        continue
                    gx, _ = self.gcam.transform(*self.coord_graph.coords_to_world(float(k), 0.0))
                    _, gy = self.gcam.transform(*self.coord_graph.coords_to_world(0.0, float(k)))
                    canvas.drawLine(gx, py0, gx, py1, skia.Paint(AntiAlias=True, StrokeWidth=1.0 * sc, Color=to_skia(STUDIO_AXIS, int(42 * ga))))
                    canvas.drawLine(px0, gy, px1, gy, skia.Paint(AntiAlias=True, StrokeWidth=1.0 * sc, Color=to_skia(STUDIO_AXIS, int(42 * ga))))
                canvas.restore()

            self.coord_graph.progress = clamp01(axes_u)
            with self.screen.save_layer_alpha(int(255 * ca)):
                self.coord_graph.draw(self.screen, camera=self.gcam)

            # Leading tracer bead on Parabola draw (60.85s -> 63.10s)
            if self.t_b3_eq2sh + 0.75 <= t_sec <= self.t_b3_eq2sh + 3.15 and -3.8 <= self.para_x_max <= 3.8:
                tip_a = ca * (1.0 - ease_in(sec_window(t_sec, self.t_b3_eq2sh + 2.85, 0.30)))
                twx, twy = self.coord_graph.coords_to_world(self.para_x_max, 0.4 * (self.para_x_max ** 2) - 2.0)
                tpx, tpy = self.gcam.transform(twx, twy)
                draw_studio_glow_circle(canvas, tpx, tpy, 26.0 * sc, STUDIO_AMBER, alpha=0.85 * tip_a)
                canvas.drawCircle(tpx, tpy, 6.5 * sc, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_INK_HERO, int(255 * tip_a))))

            # Step 1 (51.90s): Point (3, 2) + Dashed Projection Lines + Callout Pill
            if t_sec >= self.t_b3_point:
                pt_u = ease_out(sec_window(t_sec, self.t_b3_point, 0.65))
                pa = ca * pt_u
                wx_p, wy_p = self.coord_graph.coords_to_world(3.0, 2.0)
                wx_x0, wy_x0 = self.coord_graph.coords_to_world(3.0, 0.0)
                wx_y0, wy_y0 = self.coord_graph.coords_to_world(0.0, 2.0)
                px_p, py_p = self.gcam.transform(wx_p, wy_p)
                px_x0, py_x0 = self.gcam.transform(wx_x0, wy_x0)
                px_y0, py_y0 = self.gcam.transform(wx_y0, wy_y0)

                dash_eff = skia.DashPathEffect.Make([6.0 * sc, 6.0 * sc], 0.0)
                proj_x = skia.Path()
                proj_x.moveTo(px_x0, py_x0)
                proj_x.lineTo(px_p, lerp(py_x0, py_p, pt_u))
                canvas.drawPath(proj_x, skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=2.2 * sc, Color=to_skia(STUDIO_GLACIER, int(190 * pa)), PathEffect=dash_eff))

                proj_y = skia.Path()
                proj_y.moveTo(px_y0, py_y0)
                proj_y.lineTo(lerp(px_y0, px_p, pt_u), py_p)
                canvas.drawPath(proj_y, skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=2.2 * sc, Color=to_skia(STUDIO_AMBER, int(190 * pa)), PathEffect=dash_eff))

                draw_studio_glow_circle(canvas, px_p, py_p, (24.0 + 6.0 * math.sin(t_sec * 3.4)) * sc, STUDIO_SAGE, alpha=0.82 * pa)
                canvas.drawCircle(px_p, py_p, 7.5 * sc, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_INK_HERO, int(255 * pa))))
                draw_curve_callout_pill(
                    self, (wx_p, wy_p), "(3, 2)", color=STUDIO_SAGE, font="Oswald", font_size=26.0,
                    stem_height=28.0, progress=pt_u, alpha=pa, camera=self.gcam, direction="up",
                )

            # Step 2 (56.40s): Circle of radius 3 sweeps out on grid -> maps to x^2 + y^2 = 3^2
            if t_sec >= self.t_b3_sh2eq:
                circ_u = ease_io(sec_window(t_sec, self.t_b3_sh2eq, 1.55))
                ocx, ocy = self.gcam.transform(*self.coord_graph.coords_to_world(0.0, 0.0))
                rx_px, _ = self.gcam.transform(*self.coord_graph.coords_to_world(3.0, 0.0))
                _, ry_px = self.gcam.transform(*self.coord_graph.coords_to_world(0.0, 3.0))
                r_x = abs(rx_px - ocx)
                r_y = abs(ocy - ry_px)
                c_path = skia.Path()
                steps_c = max(4, int(90 * circ_u))
                for si in range(steps_c + 1):
                    ang = 2.0 * math.pi * (si / 90.0)
                    px_c = ocx + r_x * math.cos(ang)
                    py_c = ocy - r_y * math.sin(ang)
                    if si == 0:
                        c_path.moveTo(px_c, py_c)
                    else:
                        c_path.lineTo(px_c, py_c)
                draw_luminous_path(canvas, c_path, STUDIO_GLACIER, base_width=4.0, alpha=ca, scale=sc)
                if circ_u < 0.98:
                    ang_tip = 2.0 * math.pi * circ_u
                    draw_studio_glow_circle(canvas, ocx + r_x * math.cos(ang_tip), ocy - r_y * math.sin(ang_tip), 24.0 * sc, STUDIO_GLACIER, alpha=0.85 * ca)

            # Step 3 Parabola Callout Pill once curve passes (3.0, 1.6)
            if self.para_x_max >= 3.05:
                pq_a = ease_out(clamp01((self.para_x_max - 3.05) / 0.60)) * ca
                wx_pq, wy_pq = self.coord_graph.coords_to_world(-3.0, 1.6)
                draw_curve_callout_pill(
                    self, (wx_pq, wy_pq), "y = 0.4x² - 2", color=STUDIO_AMBER, font="Oswald", font_size=26.0,
                    stem_height=24.0, progress=pq_a, alpha=pq_a, camera=self.gcam, direction="up",
                )

            canvas.restore()

            # Right Stage: Fixed Screen-Space Glassmorphic Bridge Card ("SHAPE <-> EQUATION") — outside stage_push zoom
            card_cx_log, card_cy_log = 1390.0, 576.0
            card_layout = draw_studio_panel(
                self.screen,
                (card_cx_log * sc, card_cy_log * sc),
                (590.0 * sc, 565.0 * sc),
                variant="glass_card",
                accent=STUDIO_AMBER if t_sec >= self.t_b3_eq2sh else STUDIO_GLACIER,
                secondary_accent=STUDIO_IRIS,
                eyebrow="COORDINATE BRIDGE",
                title="Shape  <->  Equation",
                header_align="left",
                show_divider=True,
                alpha=ca,
                scale=sc,
                return_layout=True,
            )
            cy_r1, cy_r2, cy_r3 = card_layout.stack_centers_logical([106.0, 106.0, 106.0], gap=26.0, min_margin_y=16.0)

            rows_spec = (
                (self.t_b3_point, self.f_b3_pt, STUDIO_SAGE, cy_r1),
                (self.t_b3_sh2eq + 0.55, self.f_b3_eq1, STUDIO_GLACIER, cy_r2),
                (self.t_b3_eq2sh, self.f_b3_eq2, STUDIO_AMBER, cy_r3),
            )
            for t_row, frm, rcol, rcy in rows_spec:
                if t_sec < t_row:
                    continue
                ra = ca * ease_out(sec_window(t_sec, t_row, 0.40))
                row_lay = draw_studio_panel(
                    self.screen,
                    (card_cx_log * sc, rcy * sc),
                    (492.0 * sc, 106.0 * sc),
                    variant="inset_row",
                    accent=rcol,
                    alpha=ra,
                    scale=sc,
                    pad_y=14.0,
                    return_layout=True,
                )
                with self.logical_canvas():
                    row_lay.place_formula(frm, align="center", valign="center", optical=True)
                    frm.opacity = int(255 * ra)
                    frm.write(self.screen, frame, int(t_row * fps), int(0.65 * fps), camera=None, animation_style="spark_trace")

    def _draw_beat4_trigonometry_base(self, t_sec: float, frame: int) -> None:
        """64.59s -> 80.03s: Complex Polygon -> Right Triangle Foundation & Live Angle-Side Relationship."""
        sc = self.scale
        fps = max(1, int(self.fps))
        canvas = self.screen.canvas

        a_in = ease_out(sec_window(t_sec, self.t_b4, 0.55))
        a_out = 1.0 - ease_io(sec_window(t_sec, self.t_b5 - 0.55, 0.55))
        vis = a_in * a_out
        if vis <= 0.01:
            return

        # Heading reveals on "Trigonometry" (68.35s)
        head_a = vis * ease_out(sec_window(t_sec, self.t_b4_trig - 0.15, 0.50))
        self._draw_heading("TRIGONOMETRY", head_a, accent=STUDIO_AMBER)

        # Phase 4A: Complex Multi-Diagonal Hexagon (64.65s -> 71.50s) dissolving out on "complex shapes को छोड़कर"
        hex_out = 1.0 - ease_io(sec_window(t_sec, self.t_b4_drop, 1.15))
        hex_vis = vis * ease_out(sec_window(t_sec, self.t_b4 + 0.15, 0.70)) * hex_out
        if hex_vis > 0.01:
            draw_studio_glow_circle(canvas, self.pixel_cx, 545.0 * sc, 290.0 * sc, STUDIO_IRIS, alpha=0.10 * hex_vis)
            self.b4_hex.progress = ease_out(sec_window(t_sec, self.t_b4 + 0.15, 1.35))
            self.b4_hex.rotation = (t_sec - self.t_b4) * 8.0
            self.b4_hex.opacity = int(235 * hex_vis)
            self.b4_hex.draw(self.screen, camera=None)
            # Internal diagonals emphasizing geometric complexity
            verts_h = self.b4_hex.get_vertices()
            diag_p = skia.Path()
            for i in range(len(verts_h)):
                for j in range(i + 2, len(verts_h)):
                    if i == 0 and j == len(verts_h) - 1:
                        continue
                    diag_p.moveTo(verts_h[i][0] * sc, verts_h[i][1] * sc)
                    diag_p.lineTo(verts_h[j][0] * sc, verts_h[j][1] * sc)
            draw_luminous_path(canvas, diag_p, STUDIO_IRIS, base_width=1.4, alpha=0.45 * hex_vis, scale=sc)

        # Phase 4B: Hero Right Triangle (70.85s -> 80.03s) with Dynamic Angle <-> Side Length Flex
        if t_sec >= self.t_b4_drop + 0.85:
            t_tri0 = self.t_b4_drop + 0.85
            tri_in = ease_out(sec_window(t_sec, t_tri0, 0.85))
            ta = vis * tri_in

            # Gentle angle-side relationship flex during "exact relationship" (76.2s -> 79.8s)
            flex_u = sec_window(t_sec, self.t_b4_rel - 0.80, 3.60)
            h_dyn = 300.0 + (62.0 * math.sin(flex_u * math.tau) if 0.0 < flex_u < 1.0 else 0.0)
            b_dyn = 490.0
            cx_t, cy_t = self.CX, 535.0
            # Vertices: top-left (p0), bottom-left right angle (p1), bottom-right theta (p2)
            p0 = (cx_t - b_dyn * 0.5, cy_t + 150.0 - h_dyn)
            p1 = (cx_t - b_dyn * 0.5, cy_t + 150.0)
            p2 = (cx_t + b_dyn * 0.5, cy_t + 150.0)

            draw_studio_glow_circle(canvas, self.pixel_cx, cy_t * sc, 310.0 * sc, STUDIO_GLACIER, alpha=0.09 * ta)

            # Unified RightTriangle2D across reveal and dynamic flex (proportional right-angle sign from engine)
            self.b4_tri_base.height = h_dyn
            self.b4_tri_base.y = cy_t + 150.0 - h_dyn * 0.5
            self.b4_tri_base.progress = tri_in
            self.b4_tri_base.opacity = int(230 * ta)
            self.b4_tri_base.draw(self.screen, camera=None)

            # Highlighted AngleArc at theta (p2) on "angles" (74.75s)
            ang_u = ease_out(sec_window(t_sec, self.t_b4_ang, 0.55))
            if ang_u > 0.01:
                arc_th = AngleArc.from_points(
                    vertex=p2, p1=p1, p2=p0, radius=82.0,
                    color=STUDIO_AMBER, stroke=3.8, progress=ang_u, opacity=int(255 * ta),
                )
                arc_th.draw(self.screen, camera=None)
                with self.logical_canvas():
                    self.f_b4_theta.place_centered(p2[0] - 118.0, p2[1] - 32.0, optical=True)
                    self.f_b4_theta.opacity = int(255 * ta * ang_u)
                    self.f_b4_theta.draw(self.screen, camera=None)

            # Color-coded side glows & labels aligned parallel to and centered on each side (75.50s)
            sides_u = ease_out(sec_window(t_sec, self.t_b4_sides, 0.65))
            if sides_u > 0.01:
                sa = ta * sides_u
                hyp_dx, hyp_dy = p2[0] - p0[0], p2[1] - p0[1]
                hyp_len = max(1.0, math.hypot(hyp_dx, hyp_dy))
                hyp_ang_deg = math.degrees(math.atan2(hyp_dy, hyp_dx))
                hyp_nx, hyp_ny = hyp_dy / hyp_len, -hyp_dx / hyp_len
                side_gap = 44.0
                side_specs = (
                    (p0, p1, STUDIO_GLACIER, self.f_b4_opp, p1[0] - side_gap, (p0[1] + p1[1]) * 0.5, -90.0),
                    (p1, p2, STUDIO_SAGE, self.f_b4_adj, (p1[0] + p2[0]) * 0.5, p1[1] + side_gap, 0.0),
                    (p0, p2, STUDIO_AMBER, self.f_b4_hyp, (p0[0] + p2[0]) * 0.5 + hyp_nx * side_gap, (p0[1] + p2[1]) * 0.5 + hyp_ny * side_gap, hyp_ang_deg),
                )
                for sp0, sp1, scol, sfrm, lx_s, ly_s, rot_deg in side_specs:
                    sp = skia.Path()
                    sp.moveTo(sp0[0] * sc, sp0[1] * sc)
                    sp.lineTo(lerp(sp0[0], sp1[0], sides_u) * sc, lerp(sp0[1], sp1[1], sides_u) * sc)
                    draw_luminous_path(canvas, sp, scol, base_width=4.2, alpha=sa, scale=sc)
                    with self.logical_canvas():
                        sfrm.place_centered(lx_s, ly_s, optical=False)
                        sfrm.rotation = rot_deg
                        sfrm.opacity = int(255 * sa)
                        sfrm.draw(self.screen, camera=None)

            # Bottom Relationship Pill on "exact relationship" (77.05s)
            if t_sec >= self.t_b4_rel:
                ra = ta * ease_out(sec_window(t_sec, self.t_b4_rel, 0.45))
                rel_w_log = max(620.0, self.f_b4_rel.get_width() + 120.0)
                rel_lay = draw_studio_panel(
                    self.screen,
                    (self.pixel_cx, 855.0 * sc),
                    (rel_w_log * sc, 114.0 * sc),
                    variant="inset_row",
                    accent=STUDIO_AMBER,
                    secondary_accent=STUDIO_GLACIER,
                    alpha=ra,
                    scale=sc,
                    pad_y=16.0,
                    return_layout=True,
                )
                with self.logical_canvas():
                    rel_lay.place_formula(self.f_b4_rel, align="center", valign="center", optical=True)
                    self.f_b4_rel.opacity = int(255 * ra)
                    self.f_b4_rel.write(self.screen, frame, int(self.t_b4_rel * fps), int(0.65 * fps), camera=None, animation_style="spark_trace")

    def _draw_beat5_ratios_and_distance(self, t_sec: float, frame: int) -> None:
        """80.03s -> 100.58s: Sine/Cosine/Tangent Triad -> Unknown Tower Distance Survey."""
        sc = self.scale
        fps = max(1, int(self.fps))
        canvas = self.screen.canvas

        a_in = ease_out(sec_window(t_sec, self.t_b5, 0.55))
        a_out = 1.0 - ease_io(sec_window(t_sec, self.meta["duration_s"] - 0.15, 0.65))
        vis = a_in * a_out
        if vis <= 0.01:
            return

        self._draw_heading("TRIGONOMETRY", vis, accent=STUDIO_GLACIER if t_sec >= self.t_b5_survey else STUDIO_AMBER)

        # Phase 5A: Sine, Cosine, Tangent Triad Cards (80.03s -> 85.75s)
        triad_out = 1.0 - ease_io(sec_window(t_sec, self.t_b5_survey, 0.55))
        triad_vis = vis * triad_out
        if triad_vis > 0.01:
            cards_spec = (
                ("SINE", self.f_b5_sin, STUDIO_GLACIER, 425.0, self.t_b5_sin, "opp_hyp"),
                ("COSINE", self.f_b5_cos, STUDIO_SAGE, 960.0, self.t_b5_cos, "adj_hyp"),
                ("TANGENT", self.f_b5_tan, STUDIO_AMBER, 1495.0, self.t_b5_tan, "opp_adj"),
            )
            for cname, cfrm, ccol, ccx_log, t_start, mode in cards_spec:
                cu = ease_overshoot(sec_window(t_sec, t_start - 0.14, 0.46))
                if cu <= 0.01:
                    continue
                ca = triad_vis * clamp01(cu)
                ccy_log = 552.0 + (1.0 - clamp01(cu)) * 22.0
                draw_studio_panel(
                    self.screen,
                    (ccx_log * sc, ccy_log * sc),
                    (475.0 * sc, 545.0 * sc),
                    variant="glass_card",
                    accent=ccol,
                    eyebrow="TRIG FUNCTION",
                    title=cname,
                    header_align="center",
                    show_divider=True,
                    alpha=ca,
                    scale=sc,
                )
                # Mini highlighted right triangle centered cleanly in upper body zone (y ~ 432..562)
                tx0, ty0 = (ccx_log - 95.0) * sc, (ccy_log - 115.0) * sc
                tx1, ty1 = (ccx_log - 95.0) * sc, (ccy_log + 15.0) * sc
                tx2, ty2 = (ccx_log + 95.0) * sc, (ccy_log + 15.0) * sc
                base_tri = skia.Path()
                base_tri.moveTo(tx0, ty0)
                base_tri.lineTo(tx1, ty1)
                base_tri.lineTo(tx2, ty2)
                base_tri.close()
                canvas.drawPath(base_tri, skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=2.0 * sc, Color=to_skia(STUDIO_AXIS, int(115 * ca))))

                hi_edges = (
                    ((tx0, ty0, tx1, ty1), STUDIO_GLACIER),
                    ((tx0, ty0, tx2, ty2), STUDIO_AMBER),
                ) if mode == "opp_hyp" else (
                    ((tx1, ty1, tx2, ty2), STUDIO_SAGE),
                    ((tx0, ty0, tx2, ty2), STUDIO_AMBER),
                ) if mode == "adj_hyp" else (
                    ((tx0, ty0, tx1, ty1), STUDIO_GLACIER),
                    ((tx1, ty1, tx2, ty2), STUDIO_SAGE),
                )
                for (ex0, ey0, ex1, ey1), ecol in hi_edges:
                    ep = skia.Path()
                    ep.moveTo(ex0, ey0)
                    ep.lineTo(ex1, ey1)
                    draw_luminous_path(canvas, ep, ecol, base_width=4.0, alpha=ca, scale=sc)

                # Dedicated inset_row container for the trig ratio formula with generous padding
                row_lay = draw_studio_panel(
                    self.screen,
                    (ccx_log * sc, (ccy_log + 144.0) * sc),
                    (395.0 * sc, 162.0 * sc),
                    variant="inset_row",
                    accent=ccol,
                    alpha=ca,
                    scale=sc,
                    pad_y=16.0,
                    return_layout=True,
                )
                with self.logical_canvas():
                    row_lay.place_formula(cfrm, align="center", valign="center", optical=True)
                    cfrm.opacity = int(255 * ca)
                    cfrm.write(self.screen, frame, int((t_start - 0.10) * fps), int(0.40 * fps), camera=None, animation_style="spark_trace")

        # Phase 5B: Telemetry Unknown Distance Survey (85.25s -> 100.58s)
        if t_sec >= self.t_b5_survey:
            su_in = ease_out(sec_window(t_sec, self.t_b5_survey, 0.65))
            sa = vis * su_in

            # Gentle continuous optical push-in across the valley panorama
            survey_zoom = 1.0 + 0.036 * ease_io(sec_window(t_sec, self.t_b5_survey, 14.5))
            canvas.save()
            canvas.translate(self.pixel_cx, 540.0 * sc)
            canvas.scale(survey_zoom, survey_zoom)
            canvas.translate(-self.pixel_cx, -540.0 * sc)

            # Survey coordinates in 1080p logical space
            st_x, base_y = 410.0, 745.0
            pk_x = 1430.0
            mtn_rise = ease_out(sec_window(t_sec, self.t_b5_survey + 0.15, 1.50))
            pk_y = lerp(base_y, 305.0, mtn_rise)

            # Soft terrain horizon ground & luminous datum baseline
            floor_sh = skia.GradientShader.MakeLinear(
                points=[(0.0, (base_y - 60.0) * sc), (0.0, float(self.pixel_h))],
                colors=[to_skia((16, 22, 34), 0), to_skia((22, 30, 46), int(75 * sa)), to_skia((10, 12, 18), int(145 * sa))],
                positions=[0.0, 0.45, 1.0],
            )
            canvas.drawRect(skia.Rect.MakeLTRB(0.0, (base_y - 60.0) * sc, float(self.pixel_w), float(self.pixel_h)), skia.Paint(Shader=floor_sh, AntiAlias=True))

            # Distant Mountain / Spire Silhouette rising smoothly on the right (1430, 305)
            mtn_p = skia.Path()
            mtn_p.moveTo(1235.0 * sc, base_y * sc)
            mtn_p.lineTo(1355.0 * sc, lerp(base_y, 485.0, mtn_rise) * sc)
            mtn_p.lineTo(pk_x * sc, pk_y * sc)
            mtn_p.lineTo(1545.0 * sc, lerp(base_y, 520.0, mtn_rise) * sc)
            mtn_p.lineTo(1640.0 * sc, base_y * sc)
            mtn_p.close()
            mtn_fill = skia.GradientShader.MakeLinear(
                points=[(pk_x * sc, pk_y * sc), (pk_x * sc, base_y * sc)],
                colors=[to_skia((34, 46, 68), int(210 * sa)), to_skia((16, 20, 30), int(185 * sa))],
                positions=[0.0, 1.0],
            )
            canvas.drawPath(mtn_p, skia.Paint(Shader=mtn_fill, AntiAlias=True))
            draw_luminous_path(canvas, mtn_p, STUDIO_SAPPHIRE, base_width=2.2, alpha=0.65 * sa, scale=sc)
            draw_studio_glow_circle(canvas, pk_x * sc, pk_y * sc, (34.0 + 10.0 * math.sin(t_sec * 3.2)) * sc, STUDIO_AMBER, alpha=0.60 * sa * mtn_rise)
            canvas.drawCircle(pk_x * sc, pk_y * sc, 5.5 * sc, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_INK_HERO, int(255 * sa * mtn_rise))))

            # Left Observation Theodolite Station (410, 745) + Radar Sweep before laser lock (86.6s -> 91.2s)
            draw_studio_glow_circle(canvas, st_x * sc, base_y * sc, 44.0 * sc, STUDIO_GLACIER, alpha=0.45 * sa)
            canvas.drawCircle(st_x * sc, base_y * sc, 8.0 * sc, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_GLACIER, int(255 * sa))))
            canvas.drawCircle(st_x * sc, base_y * sc, 3.6 * sc, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_INK_HERO, int(255 * sa))))
            if self.t_b5_survey + 1.0 <= t_sec < self.t_b5_angle + 0.5:
                sw_fade = 1.0 - ease_in(sec_window(t_sec, self.t_b5_angle, 0.45))
                ring_u = ((t_sec - self.t_b5_survey - 1.0) * 0.55) % 1.0
                ring_r = lerp(24.0, 260.0, ring_u) * sc
                arc_rad = skia.Path()
                arc_rad.addArc(skia.Rect.MakeLTRB(st_x * sc - ring_r, base_y * sc - ring_r, st_x * sc + ring_r, base_y * sc + ring_r), -55.0, 55.0)
                draw_luminous_path(canvas, arc_rad, STUDIO_GLACIER, base_width=2.0, alpha=(1.0 - ring_u) * 0.72 * sa * sw_fade, scale=sc)

            # Ground baseline datum
            canvas.drawLine(280.0 * sc, base_y * sc, 1660.0 * sc, base_y * sc, skia.Paint(AntiAlias=True, StrokeWidth=2.0 * sc, Color=to_skia(STUDIO_AXIS, int(130 * sa))))

            # Known Side Length d = 500 m (92.20s)
            side_u = ease_out(sec_window(t_sec, self.t_b5_side - 0.15, 0.70))
            base_seg = skia.Path()
            base_seg.moveTo(st_x * sc, base_y * sc)
            base_seg.lineTo(lerp(st_x, pk_x, side_u if side_u > 0 else 0.0) * sc, base_y * sc)
            if side_u > 0.01:
                draw_luminous_path(canvas, base_seg, STUDIO_SAGE, base_width=4.2, alpha=sa * side_u, scale=sc)
                with self.logical_canvas():
                    self.f_b5_dist.place_centered((st_x + pk_x) * 0.5, base_y + 44.0, optical=True)
                    self.f_b5_dist.opacity = int(255 * sa * side_u)
                    self.f_b5_dist.draw(self.screen, camera=None)

            # Acute Angle + Laser Line-of-Sight Ray (91.10s)
            ray_u = ease_io(sec_window(t_sec, self.t_b5_angle - 0.10, 0.90))
            if ray_u > 0.01:
                rx_end = lerp(st_x, pk_x, ray_u)
                ry_end = lerp(base_y, pk_y, ray_u)
                ray_p = skia.Path()
                ray_p.moveTo(st_x * sc, base_y * sc)
                ray_p.lineTo(rx_end * sc, ry_end * sc)
                draw_luminous_gradient_path(
                    canvas, ray_p, (st_x * sc, base_y * sc), (pk_x * sc, pk_y * sc),
                    (STUDIO_GLACIER, STUDIO_INK_HERO, STUDIO_AMBER), base_width=3.6, alpha=sa, scale=sc,
                )

                # AngleArc at station (410, 745) rendered cleanly in screen space (camera=None)
                arc_s = AngleArc.from_points(
                    vertex=(st_x, base_y), p1=(pk_x, base_y), p2=(pk_x, pk_y),
                    radius=118.0, color=STUDIO_GLACIER, stroke=3.4, progress=ray_u, opacity=int(255 * sa),
                )
                arc_s.draw(self.screen, camera=None)
                with self.logical_canvas():
                    self.f_b5_theta.place_centered(st_x + 205.0, base_y - 36.0, optical=True)
                    self.f_b5_theta.opacity = int(255 * sa * ray_u)
                    self.f_b5_theta.draw(self.screen, camera=None)

            # Telemetry Pulse traveling from station to summit without crossing ("बिना वहाँ पहुँचे भी", 94.15s)
            if t_sec >= self.t_b5_reach:
                p_cyc = ((t_sec - self.t_b5_reach) * 0.72) % 1.0
                px_pul = lerp(st_x, pk_x, p_cyc) * sc
                py_pul = lerp(base_y, pk_y, p_cyc) * sc
                draw_studio_glow_circle(canvas, px_pul, py_pul, 26.0 * sc, STUDIO_GLACIER, alpha=0.88 * sa)
                canvas.drawCircle(px_pul, py_pul, 5.5 * sc, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_INK_HERO, int(255 * sa))))

            # Vertical Unknown Height H (dashed initially, locks solid Amber + solved on "unknown distances आसानी से calculate", 96.10s)
            h_line_u = ease_out(sec_window(t_sec, self.t_b5_survey + 1.25, 0.75))
            sol_u = ease_out(sec_window(t_sec, self.t_b5_calc, 0.55))
            if h_line_u > 0.01:
                # 90-degree square at peak base (1430, 745) scaled proportionally to active survey legs
                ra_sz = resolve_right_angle_size(min(pk_x - st_x, max(0.0, (base_y - pk_y) * h_line_u)) * sc, sc)
                if ra_sz > 1.0:
                    ra_p = skia.Path()
                    ra_p.moveTo(pk_x * sc - ra_sz, base_y * sc)
                    ra_p.lineTo(pk_x * sc - ra_sz, base_y * sc - ra_sz)
                    ra_p.lineTo(pk_x * sc, base_y * sc - ra_sz)
                    draw_luminous_path(canvas, ra_p, STUDIO_SAGE, base_width=2.0, alpha=0.75 * sa * h_line_u, scale=sc)

                hp = skia.Path()
                hp.moveTo(pk_x * sc, base_y * sc)
                hp.lineTo(pk_x * sc, lerp(base_y, pk_y, h_line_u) * sc)
                if sol_u > 0.01:
                    draw_luminous_path(canvas, hp, STUDIO_AMBER, base_width=4.0, alpha=sa * sol_u, scale=sc)
                if sol_u < 0.99:
                    dash_h = skia.DashPathEffect.Make([9.0 * sc, 7.0 * sc], 0.0)
                    canvas.drawPath(hp, skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=3.0 * sc, Color=to_skia(STUDIO_CORAL, int(220 * sa * (1.0 - sol_u) * h_line_u)), PathEffect=dash_h))

                # H = ? positioned cleanly outside the mountain slope
                if sol_u < 0.98:
                    with self.logical_canvas():
                        self.f_b5_hq.place_centered(pk_x + 215.0, (base_y + pk_y) * 0.5 - 32.0, optical=True)
                        self.f_b5_hq.opacity = int(255 * sa * h_line_u * (1.0 - sol_u))
                        self.f_b5_hq.draw(self.screen, camera=None)

            canvas.restore()

            # Solved Calculation Glass Card in Upper-Left Clear Zone (cx=495, cy=368) with generous width & 36px multi-line gap
            if t_sec >= self.t_b5_calc - 0.10:
                calc_a = sa * ease_out(sec_window(t_sec, self.t_b5_calc - 0.10, 0.45))
                calc_w_log = max(720.0, self.f_b5_sol.get_width() + 140.0)
                calc_h_log = 326.0
                calc_lay = draw_studio_panel(
                    self.screen,
                    (495.0 * sc, 368.0 * sc),
                    (calc_w_log * sc, calc_h_log * sc),
                    variant="glass_card",
                    accent=STUDIO_AMBER,
                    secondary_accent=STUDIO_GLACIER,
                    eyebrow="TRIG SURVEY",
                    show_divider=True,
                    alpha=calc_a,
                    scale=sc,
                    pad_y=28.0,
                    return_layout=True,
                )
                cy_c1, cy_c2 = calc_lay.stack_centers_logical(
                    [self.f_b5_eq.get_size()[1], self.f_b5_sol.get_size()[1]],
                    gap=36.0,
                    min_margin_y=18.0,
                )
                with self.logical_canvas():
                    calc_lay.place_formula(self.f_b5_eq, align="center", cy_logical=cy_c1, optical=True)
                    self.f_b5_eq.opacity = int(255 * calc_a)
                    self.f_b5_eq.write(self.screen, frame, int(self.t_b5_calc * fps), int(0.55 * fps), camera=None, animation_style="spark_trace")

                    calc_lay.place_formula(self.f_b5_sol, align="center", cy_logical=cy_c2, optical=True)
                    self.f_b5_sol.opacity = int(255 * calc_a)
                    self.f_b5_sol.write(self.screen, frame, int((self.t_b5_calc + 0.45) * fps), int(0.70 * fps), camera=None, animation_style="spark_trace")

    def draw(self, frame: int) -> None:
        t_sec = frame / float(max(1, self.fps))
        self.micro_motion(frame)

        draw_void_backdrop(self.screen)
        self.bg_aurora.draw(self.screen, frame)
        self._draw_studio_depth(t_sec)

        if t_sec < self.t_b2:
            self._draw_beat1_geometry_2d(t_sec, frame)
        elif t_sec < self.t_b3:
            self._draw_beat2_3d_volume(t_sec, frame)
        elif t_sec < self.t_b4:
            self._draw_beat3_coordinate_geometry(t_sec, frame)
        elif t_sec < self.t_b5:
            self._draw_beat4_trigonometry_base(t_sec, frame)
        else:
            self._draw_beat5_ratios_and_distance(t_sec, frame)


if __name__ == "__main__":
    Scene4.run()
