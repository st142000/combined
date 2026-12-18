"""Gridnum All of Maths (Phase 4) — Scene 8: Topology (Connectivity, No-Tear/No-Glue Rules & Genus Homeomorphism)."""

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
    ease_io,
    ease_out,
    ease_overshoot,
    get_video_host_config,
    lerp,
    lerp_color,
    save_scene_cues,
    sec_window,
    setup_scene_narration,
)
from engine import GameScene
from engine.audio.speech_sync import SpeechSyncTrack
from engine.characters import PuppetCharacter, draw_studio_composited_character
from engine.geometry import AngleArc
from engine.geometry.three_d import GL3DCamera, GL3DLight, GL3DScene, ParametricSurface3D, Sphere3D
from engine.geometry.two_d import RightTriangle2D
from engine.geometry.two_d._geom_helpers import (
    compute_edge_label_angle_deg,
    compute_label_pos,
    compute_polygon_area,
    get_outward_edge_normal,
)
from engine.typesetting import Formula
from engine.ui import (
    UIRenderer,
    draw_faded_divider,
    draw_studio_panel,
)


def _sample_loop_points(
    cx: float,
    cy: float,
    radius: float,
    p_exp: float = 2.0,
    sx: float = 1.0,
    sy: float = 1.0,
    wave_amp: float = 0.0,
    wave_phase: float = 0.0,
    twist_u: float = 0.0,
    bend_u: float = 0.0,
    n_pts: int = 220,
    max_half_w: float = 0.0,
    max_half_h: float = 0.0,
):
    """Samples a smooth closed topological loop bounded cleanly inside ``(max_half_w, max_half_h)``."""
    p = max(1.4, float(p_exp))
    inv_p = -1.0 / p
    offsets = []
    for i in range(n_pts):
        th = (i / float(n_pts)) * math.tau
        ca = abs(math.cos(th))
        sa = abs(math.sin(th))
        r_super = (ca ** p + sa ** p) ** inv_p
        ripple = (
            math.sin(th * 5.0 + wave_phase) * wave_amp
            + math.sin(th * 3.0 - wave_phase * 0.7) * (wave_amp * 0.42)
        )
        r_eff = radius * r_super + ripple
        lx = r_eff * math.cos(th) * sx
        ly = r_eff * math.sin(th) * sy

        # Continuous topological twist (pinched bowtie/figure torsion without self-gluing)
        if twist_u > 0.001:
            lx_t = lx * (1.0 - 0.14 * twist_u)
            ly_t = ly * (0.42 + 0.58 * math.cos(th * 2.0) * twist_u + (1.0 - twist_u) * 0.58)
            lx_t += twist_u * 26.0 * math.sin(2.0 * th + wave_phase * 0.5)
            lx, ly = lx_t, ly_t

        # Continuous parabolic arch bend
        if bend_u > 0.001:
            norm_x = lx / max(1.0, radius * sx)
            ly += bend_u * (78.0 * (norm_x ** 2) - 28.0)

        offsets.append((lx, ly))

    # Recenter vertical excursion during asymmetric bends and enforce hard diagram sub-rect bounds
    if bend_u > 0.001 and offsets:
        ys = [oy for _, oy in offsets]
        y_mid = 0.5 * (min(ys) + max(ys))
        offsets = [(ox, oy - y_mid) for ox, oy in offsets]

    fit_s = 1.0
    if max_half_w > 0.0 and offsets:
        mx_x = max(abs(ox) for ox, _ in offsets)
        if mx_x > max_half_w:
            fit_s = min(fit_s, max_half_w / mx_x)
    if max_half_h > 0.0 and offsets:
        mx_y = max(abs(oy) for _, oy in offsets)
        if mx_y > max_half_h:
            fit_s = min(fit_s, max_half_h / mx_y)

    return [(cx + ox * fit_s, cy + oy * fit_s) for ox, oy in offsets]


def _points_to_closed_path(pts) -> skia.Path:
    """Converts sampled loop points into a closed Skia path."""
    path = skia.Path()
    for i, (px, py) in enumerate(pts):
        if i == 0:
            path.moveTo(float(px), float(py))
        else:
            path.lineTo(float(px), float(py))
    path.close()
    return path


def _build_loop_path(
    cx: float,
    cy: float,
    radius: float,
    p_exp: float = 2.0,
    sx: float = 1.0,
    sy: float = 1.0,
    wave_amp: float = 0.0,
    wave_phase: float = 0.0,
    twist_u: float = 0.0,
    bend_u: float = 0.0,
    n_pts: int = 220,
    max_half_w: float = 0.0,
    max_half_h: float = 0.0,
) -> skia.Path:
    """Builds a smooth closed topological loop with superellipse, stretch, twist, and bend deformations."""
    return _points_to_closed_path(
        _sample_loop_points(
            cx, cy, radius,
            p_exp=p_exp, sx=sx, sy=sy,
            wave_amp=wave_amp, wave_phase=wave_phase,
            twist_u=twist_u, bend_u=bend_u,
            n_pts=n_pts, max_half_w=max_half_w, max_half_h=max_half_h,
        )
    )


class Scene8(GameScene):
    """Scene 8 — Topology: Measurement-Free Connectivity, No-Tear/No-Glue Rules & Genus Homeomorphism."""

    def setup(self) -> None:
        self.meta = setup_scene_narration(self, scene_num=8, attach_audio=True, include_bridge_pad=True)
        self.enable_micro_motion(preset="cinematic", amplitude=0.65, pause_gain=0.80, camera_drift=False)

        self.ui = UIRenderer(self, use_gl=True)
        self.font_head = self.get_font("Oswald-Bold.ttf", 92)
        self.font_sub = self.get_font("Oswald-Bold.ttf", 44)
        self.font_card_title = self.get_font("Oswald-Bold.ttf", 36)
        self.font_badge = self.get_font("Inter_24pt-Bold.ttf", 26)
        self.font_badge_sm = self.get_font("Inter_24pt-Bold.ttf", 22)
        self.font_label = self.get_font("Inter_24pt-Bold.ttf", 24)
        self.font_mono = self.get_font("FiraCode-Bold.ttf", 28)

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
            seed=108,
        )
        anchor_cfg = get_video_host_config(head_yaw=0.04, body_yaw=0.03, light_angle=-135.0)
        self.anchor_char = PuppetCharacter(scale_factor=640, config=anchor_cfg, use_gl=True)

        # ── Beat Anchors Locked to scene_8_timeline.json & WAV Silence Valleys ──
        b2_ev = self.timeline.schedule_on_phrase("b2_two_rules", "यहाँ बस दो", lead_sec=0.07, fallback_start=22.61)
        b3_ev = self.timeline.schedule_on_phrase("b3_mug_donut_sphere", "क्योंकि Topology", lead_sec=0.07, fallback_start=45.79)

        self.t_b1 = 0.0
        self.t_b2 = float(b2_ev.start_time)     # ~22.61s (gap 22.42 -> 22.68s)
        self.t_b3 = float(b3_ev.start_time)     # ~45.79s (gap 44.82 -> 45.86s)
        self.t_end = self.meta["total_s"]       # 71.7252s (71.1752s + 0.55s pad)

        # Internal phrase cues verified directly against scene_8_timeline.json & PCM valleys
        self.t_b1_angles = 2.45                 # "angles" (2.49 -> 3.06s)
        self.t_b1_dist = 3.70                   # "fixed distances" (3.26 -> 4.59s)
        self.t_b1_strip = 7.90                  # "इन exact measurements को हटा दो" (7.52 -> 9.58s)
        self.t_b1_connect = 11.35               # "आपस में कैसे जुड़ी हुई हैं" (11.39 -> 13.20s)
        self.t_b1_topo = 13.80                  # "तो बस यही Topology है" (13.86 -> 15.32s)
        self.t_b1_stretch = 19.60               # "stretch" (19.66 -> 20.09s)
        self.t_b1_twist = 20.08                 # "twist" (20.10 -> 20.41s)
        self.t_b1_bend = 20.52                  # "bend" (20.54 -> 20.78s)

        self.t_b2_no_tear = 26.75               # "तुम किसी भी shape को न तो फाड़ सकते हो" (26.78 -> 28.78s)
        self.t_b2_tear_hit = 28.05              # "फाड़" (28.11 -> 28.37s)
        self.t_b2_no_glue = 29.55               # "और न ही उसके अलग हिस्सों को आपस में चिपका सकते हो" (29.56 -> 35.56s)
        self.t_b2_glue_hit = 33.75              # "चिपका" (33.82 -> 34.54s)
        self.t_b2_equiv = 36.35                 # "अगर इन rules को तोड़े बिना एक shape दूसरी shape में बदल जाए..."
        self.t_b2_equiv_lock = 42.55            # "topologically equivalent माना जाता है" (42.58 -> 44.82s)

        self.t_b3_ignore = 45.86                # "क्योंकि Topology में exact size या angles matter नहीं करते"
        self.t_b3_group = 50.10                 # "इसलिए topologists किसी भी object को mainly इस हिसाब से group करते हैं कि उसमें कितने holes हैं"
        self.t_b3_mug = 56.35                   # "इसी वजह से एक coffee mug..." (56.42 -> 64.20s)
        self.t_b3_morph_st = 58.65              # "...और एक donut, यानी torus, topologically बिल्कुल same हैं"
        self.t_b3_morph_end = 62.25             # morph finishes cleanly on "same हैं"
        self.t_b3_sphere = 64.55                # "वहीं एक solid sphere में zero holes होते हैं..." (64.70 -> 70.88s)
        self.t_b3_diff = 68.35                  # "इसलिए solid sphere और torus बिल्कुल अलग-अलग categories में आते हैं"

        # ── Beat 1: Metric Geometry Triangle + AngleArcs ──
        self.b1_tri = RightTriangle2D(
            x=1305.0,
            y=590.0,
            base=340.0,
            height=230.0,
            orientation=0.0,
            color=STUDIO_GLACIER,
            stroke_color=STUDIO_GLACIER,
            fill=True,
            fill_color=STUDIO_GLACIER,
            fill_opacity=0.11,
            stroke_width=4.0,
            show_right_angle=True,
        )
        # RightTriangle2D (x=1305, y=590, base=340, height=230):
        # A=(1135, 705) right-angle bottom-left, B=(1475, 705) bottom-right, C=(1135, 475) top-left
        self.b1_ang_b = AngleArc(
            vertex=(1475.0, 705.0),
            p1=(1135.0, 705.0),
            p2=(1135.0, 475.0),
            radius=58.0,
            color=STUDIO_AMBER,
            stroke=3.2,
            label="34°",
            font_size=24,
            label_color=STUDIO_AMBER,
        )
        self.b1_ang_c = AngleArc(
            vertex=(1135.0, 475.0),
            p1=(1135.0, 705.0),
            p2=(1475.0, 705.0),
            radius=52.0,
            color=STUDIO_IRIS,
            stroke=3.2,
            label="56°",
            font_size=24,
            label_color=STUDIO_IRIS,
        )
        self.f_b1_d1 = Formula(r"$d_1 = 3.0$", font_size=26, color=STUDIO_GLACIER)
        self.f_b1_d2 = Formula(r"$d_2 = 4.0$", font_size=26, color=STUDIO_GLACIER)
        self.f_b1_d3 = Formula(r"$d_3 = 5.0$", font_size=26, color=STUDIO_AMBER)

        # ── Beat 2: Topological Equivalence Formula ──
        self.f_b2_equiv = (
            Formula(r"$A \cong B$", font_size=52, color=STUDIO_INK_HERO)
            .set_symbol_color(0, STUDIO_GLACIER)
            .set_symbol_color(1, STUDIO_SAGE)
            .set_symbol_color(2, STUDIO_AMBER)
        )
        self.f_b3_mug_torus = Formula(
            r"$\text{MUG} \cong \text{TORUS (DONUT)}$",
            font_size=26,
            color=STUDIO_INK_HERO,
        )

        # ── Beat 3: ModernGL 3D Mug-to-Torus Homeomorphism + Solid Sphere ──
        # Note: camera at z=-840 looking toward +z places +x on screen LEFT and -x on screen RIGHT.
        self.cam3d = GL3DCamera(pos=(0.0, 155.0, -840.0), look_at=(0.0, -10.0, 0.0), fov=45.0)
        self.lights3d = [
            GL3DLight(kind="directional", direction=(0.48, 0.90, -0.78), color=(1.0, 0.96, 0.90), intensity=1.22),
            GL3DLight(kind="directional", direction=(-0.72, 0.35, 0.58), color=(0.48, 0.80, 1.0), intensity=0.72),
        ]
        self.gl3d_scene = GL3DScene(
            width=self.pixel_w,
            height=self.pixel_h,
            camera=self.cam3d,
            lights=self.lights3d,
            contact_shadow=True,
            ground_y=-148.0,
            contact_shadow_alpha=0.45,
        )

        self.current_3d_morph_t = 0.0
        self.surface3d = ParametricSurface3D(
            func=self.mug_torus_parametric,
            u_div=64,
            v_div=42,
            u_step=8,
            v_step=6,
            pos3d=(0.0, 18.0, 0.0),
            show_wireframe=False,
        ).as_ceramic(STUDIO_GLACIER, roughness=0.22)

        self.sphere3d = Sphere3D(
            radius=128,
            lat_div=28,
            lon_div=56,
            pos3d=(-310.0, 18.0, 0.0),
            show_wireframe=False,
        ).as_ceramic(STUDIO_IRIS, roughness=0.20)

        self.gl3d_scene.add(self.surface3d, self.sphere3d)

        # ── Passive Cue Sheet Logging ──
        self.timeline.log_cue(self.t_b1_angles, "sfx", "sfx_geom_angles", label="Metric triangle angles and fixed distances lock")
        self.timeline.log_cue(self.t_b1_strip, "sfx", "sfx_strip_metrics", label="Measurements strip away leaving pure topological connectivity")
        self.timeline.log_cue(self.t_b1_topo, "sfx", "sfx_topology_title", label="TOPOLOGY headline and elastic manifold reveal")
        self.timeline.log_cue(self.t_b2_no_tear, "sfx", "sfx_no_tear_block", label="Rule 01 No Tearing elastic barrier pulses")
        self.timeline.log_cue(self.t_b2_no_glue, "sfx", "sfx_no_glue_block", label="Rule 02 No Gluing repulsion barrier pulses")
        self.timeline.log_cue(self.t_b2_equiv_lock, "sfx", "sfx_equiv_lock", label="Topologically Equivalent A ~= B locks")
        self.timeline.log_cue(self.t_b3_group, "sfx", "sfx_genus_buckets", label="Hole count genus categories (0, 1, 2) appear")
        self.timeline.log_cue(self.t_b3_mug, "sfx", "sfx_3d_mug_in", label="3D Coffee Mug enters ModernGL studio stage")
        self.timeline.log_cue(self.t_b3_morph_st, "sfx", "sfx_mug_to_torus", label="Continuous Mug-to-Torus homeomorphism morph")
        self.timeline.log_cue(self.t_b3_sphere, "sfx", "sfx_sphere_compare", label="Solid Sphere (0 holes) contrasts against Torus (1 hole)")
        save_scene_cues(self, scene_num=8)

    def mug_torus_parametric(self, u_norm: float, v_norm: float):
        """Continuous parametric homeomorphism morphing a ceramic coffee mug (t=0) into a torus (t=1)."""
        u = u_norm * math.tau
        v = v_norm * math.tau
        t = self.current_3d_morph_t

        R_t = 104.0
        r_t = 38.0
        xt = (R_t + r_t * math.cos(v)) * math.cos(u)
        yt = (R_t + r_t * math.cos(v)) * math.sin(u)
        zt = r_t * math.sin(v)

        if t >= 0.9999:
            return (xt, yt, zt)

        et = t * t * (3.0 - 2.0 * t)
        u_c = u if u <= math.pi else u - math.tau

        x_cup = -34.0
        R_out = 74.0
        R_in = 57.0
        H_half = 80.0
        cavity = 128.0 * (1.0 - et)

        u_h = 0.30 * math.pi
        y_att = 48.0
        x_wall = x_cup + R_out
        x_apex = 102.0

        # Ergonomic ceramic C-arch handle
        s_h = max(-1.0, min(1.0, u_c / u_h))
        xh_c = x_wall + (x_apex - x_wall) * math.cos(s_h * 0.5 * math.pi)
        yh_c = y_att * (1.5 * s_h - 0.5 * (s_h ** 3))

        dx_ds = -(x_apex - x_wall) * 0.5 * math.pi * math.sin(s_h * 0.5 * math.pi)
        dy_ds = y_att * (1.5 - 1.5 * s_h * s_h)
        L_h = math.hypot(dx_ds, dy_ds)
        nx_h = -dy_ds / L_h if L_h > 1e-5 else 0.0
        ny_h = dx_ds / L_h if L_h > 1e-5 else (1.0 if s_h >= 0.0 else -1.0)

        r_h_plane = lerp(12.0, 15.0, abs(s_h))
        r_h_z = lerp(10.5, 13.0, abs(s_h))
        xh = xh_c + r_h_plane * math.cos(v) * nx_h
        yh = yh_c + r_h_plane * math.cos(v) * ny_h
        zh = r_h_z * math.sin(v)

        # Cup body with beveled rim and hollow interior cavity that smoothly fills into the torus
        phi = (u_c - math.copysign(u_h, u_c)) / (math.pi - u_h) * math.pi
        if v <= 0.44 * math.pi:
            tv = v / (0.44 * math.pi)
            y_cup = lerp(-H_half, H_half - 6.0, tv)
            r_cup = R_out
        elif v <= 0.56 * math.pi:
            tv = (v - 0.44 * math.pi) / (0.12 * math.pi)
            arim = tv * math.pi
            r_mid = (R_out + R_in) * 0.5
            dr = (R_out - R_in) * 0.5
            r_cup = r_mid + dr * math.cos(arim)
            y_cup = (H_half - 6.0) + 6.0 * math.sin(arim)
        elif v <= math.pi:
            tv = (v - 0.56 * math.pi) / (0.44 * math.pi)
            y_cup = lerp(H_half - 6.0, H_half - cavity, tv)
            r_cup = R_in
        elif v <= 1.5 * math.pi:
            tv = (v - math.pi) / (0.5 * math.pi)
            y_cup = H_half - cavity
            r_cup = lerp(R_in, 0.0, tv)
        else:
            tv = (v - 1.5 * math.pi) / (0.5 * math.pi)
            y_cup = -H_half
            r_cup = lerp(0.0, R_out, tv)

        xc_cup = x_cup + r_cup * math.cos(phi)
        yc_cup = y_cup
        zc_cup = r_cup * math.sin(phi)

        # Smooth Hermite seam blend across u_c = +-u_h to eliminate sharp handle-to-rim notch
        seam_w = 0.065 * math.pi
        if abs(u_c) <= u_h - seam_w:
            xm, ym, zm = xh, yh, zh
        elif abs(u_c) >= u_h + seam_w:
            xm, ym, zm = xc_cup, yc_cup, zc_cup
        else:
            bw = clamp01((abs(u_c) - (u_h - seam_w)) / (2.0 * seam_w))
            bw = bw * bw * (3.0 - 2.0 * bw)
            xm = lerp(xh, xc_cup, bw)
            ym = lerp(yh, yc_cup, bw)
            zm = lerp(zh, zc_cup, bw)

        return (lerp(xm, xt, et), lerp(ym, yt, et), lerp(zm, zt, et))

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
            cx - 195.0 * sc,
            cy + 52.0 * sc,
            cx + 195.0 * sc,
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

    def _draw_beat1_intro(self, t_sec: float) -> None:
        """0.00s -> 22.61s: Metric Geometry -> Strip Measurements -> TOPOLOGY Stretch/Twist/Bend."""
        sc = self.scale
        canvas = self.screen.canvas

        a_in = ease_out(sec_window(t_sec, 0.0, 0.45))
        a_out = 1.0 - ease_io(sec_window(t_sec, self.t_b2 - 0.55, 0.50))
        vis = a_in * a_out
        if vis <= 0.01:
            return

        # Phase 1A (0.00s -> 14.05s): Host Left + Metric Geometry Card Stripping Into Connectivity
        if t_sec < self.t_b1_topo + 0.65:
            host_exit = ease_io(sec_window(t_sec, self.t_b1_topo - 0.20, 0.65))
            host_vis = vis * (1.0 - host_exit)
            if host_vis > 0.01:
                hx = lerp(405.0, 305.0, host_exit)
                rim = STUDIO_GLACIER if t_sec < self.t_b1_strip else STUDIO_IRIS
                self._draw_host(t_sec, hx, host_vis, rim_color=rim)

            card_out = 1.0 - ease_io(sec_window(t_sec, self.t_b1_topo - 0.10, 0.55))
            ca = vis * card_out
            if ca > 0.01:
                strip_u = ease_io(sec_window(t_sec, self.t_b1_strip, 1.60))
                conn_u = ease_io(sec_window(t_sec, self.t_b1_connect - 0.30, 1.15))
                accent_c = STUDIO_IRIS if strip_u > 0.45 else STUDIO_GLACIER

                lay1a = draw_studio_panel(
                    self.screen,
                    (1305.0 * sc, 555.0 * sc),
                    (820.0 * sc, 595.0 * sc),
                    variant="glass_card",
                    accent=accent_c,
                    secondary_accent=STUDIO_SAPPHIRE,
                    eyebrow="CONNECTIVITY ONLY" if strip_u > 0.45 else "METRIC GEOMETRY",
                    title="Connections Preserved" if strip_u > 0.45 else "Angles & Fixed Distances",
                    header_align="center",
                    show_divider=True,
                    alpha=ca,
                    scale=sc,
                    pad_y=30.0,
                    return_layout=True,
                )

                # Metric Geometry Triangle + AngleArcs + Side Distances (fade out cleanly on strip_u)
                metric_a = ca * (1.0 - strip_u)
                if metric_a > 0.01:
                    self.b1_tri.progress = ease_out(sec_window(t_sec, 0.25, 0.85))
                    self.b1_tri.opacity = int(255 * metric_a)
                    with self.logical_canvas():
                        self.b1_tri.draw(self.screen, camera=None)

                    ang_u = ease_out(sec_window(t_sec, self.t_b1_angles - 0.25, 0.65))
                    if ang_u > 0.01:
                        aa = metric_a * ang_u
                        with self.logical_canvas():
                            self.b1_ang_b.progress = ang_u
                            self.b1_ang_b.opacity = int(255 * aa)
                            self.b1_ang_b.draw(self.screen, camera=None)
                            self.b1_ang_c.progress = ang_u
                            self.b1_ang_c.opacity = int(255 * aa)
                            self.b1_ang_c.draw(self.screen, camera=None)
                        self.screen.draw_text("90°", (int(1196.0 * sc), int(658.0 * sc)), font=self.font_label, color=STUDIO_GLACIER, alpha=aa, anchor="center")

                    dist_u = ease_out(sec_window(t_sec, self.t_b1_dist - 0.20, 0.65))
                    if dist_u > 0.01:
                        da = metric_a * dist_u
                        tri_pts = self.b1_tri.get_vertices()
                        tri_area = compute_polygon_area(tri_pts)
                        side_fms = (self.f_b1_d1, self.f_b1_d2, self.f_b1_d3)
                        with self.logical_canvas():
                            for idx_s, sfrm in enumerate(side_fms):
                                sp1, sp2 = tri_pts[idx_s], tri_pts[(idx_s + 1) % 3]
                                smx, smy = (sp1[0] + sp2[0]) * 0.5, (sp1[1] + sp2[1]) * 0.5
                                snx, sny = get_outward_edge_normal(sp1, sp2, tri_area)
                                srot = compute_edge_label_angle_deg(sp1, sp2)
                                slx, sly = compute_label_pos(
                                    smx, smy, snx, sny,
                                    sfrm.get_width(), sfrm.get_height(),
                                    pt_r=2.0, gap=16.0, sc=1.0, rotation_deg=srot,
                                )
                                sfrm.place_centered(slx, sly, optical=False)
                                sfrm.rotation = srot
                                sfrm.opacity = int(255 * da)
                                sfrm.draw(self.screen, camera=None)

                # Elastic Connected Loop fading in as exact measurements strip away
                if strip_u > 0.02:
                    la = ca * strip_u
                    diag_cy1a, badge_cy1a = lay1a.stack_centers_logical([270.0, 60.0], gap=32.0, min_margin_y=14.0)
                    cx_l, cy_l = 1305.0 * sc, diag_cy1a * sc
                    w_amp = (12.0 + 10.0 * conn_u) * sc
                    p_l = lerp(3.8, 2.0, conn_u)
                    w_ph = t_sec * 2.4
                    loop_pts = _sample_loop_points(
                        cx_l, cy_l, 146.0 * sc,
                        p_exp=p_l,
                        sx=1.22, sy=0.84,
                        wave_amp=w_amp, wave_phase=w_ph,
                        max_half_w=335.0 * sc,
                        max_half_h=126.0 * sc,
                    )
                    loop_p = _points_to_closed_path(loop_pts)
                    draw_luminous_gradient_path(
                        canvas, loop_p,
                        (cx_l - 190.0 * sc, cy_l), (cx_l + 190.0 * sc, cy_l),
                        [STUDIO_GLACIER, STUDIO_SAPPHIRE, STUDIO_IRIS],
                        base_width=4.0, alpha=la, scale=sc,
                    )
                    # Connectivity nodes locked directly onto the bounded loop curve
                    n_lp = len(loop_pts)
                    idx_shift = int(round((t_sec * 0.45 / math.tau) * n_lp))
                    for ni in range(4):
                        nx, ny = loop_pts[(ni * (n_lp // 4) + idx_shift) % n_lp]
                        draw_studio_glow_circle(canvas, nx, ny, 20.0 * sc, STUDIO_AMBER, alpha=0.65 * la)
                        canvas.drawCircle(nx, ny, 6.0 * sc, skia.Paint(AntiAlias=True, Color=to_skia(STUDIO_INK_HERO, int(255 * la))))

                    if conn_u > 0.15:
                        pa = la * clamp01((conn_u - 0.15) / 0.85)
                        draw_studio_panel(
                            self.screen, (1305.0 * sc, badge_cy1a * sc), (420.0 * sc, 60.0 * sc),
                            variant="callout_badge", accent=STUDIO_SAGE, alpha=pa, scale=sc, corner_radius=14.0,
                        )
                        self.screen.draw_text("CONNECTED  ·  NO FIXED LENGTHS", (int(1305.0 * sc), int(badge_cy1a * sc)), font=self.font_label, color=STUDIO_SAGE, alpha=pa, anchor="center")

        # Phase 1B (13.75s -> 22.61s): Full-Stage TOPOLOGY Hero + Stretch / Twist / Bend Deformations
        if t_sec >= self.t_b1_topo - 0.10:
            hb_in = ease_out(sec_window(t_sec, self.t_b1_topo - 0.10, 0.55))
            ba = vis * hb_in
            self._draw_heading("TOPOLOGY", ba, accent=STUDIO_GLACIER)

            # Center glass stage card with strictly separated diagram + bottom chips sub-rects
            lay1b = draw_studio_panel(
                self.screen,
                (self.pixel_cx, 565.0 * sc),
                (1280.0 * sc, 620.0 * sc),
                variant="glass_card",
                accent=STUDIO_GLACIER,
                secondary_accent=STUDIO_IRIS,
                eyebrow="CONTINUOUS DEFORMATION",
                title="Shape Changes  ·  Connectivity Stays",
                header_align="center",
                show_divider=True,
                alpha=ba,
                scale=sc,
                pad_y=32.0,
                return_layout=True,
            )
            diag_cy1b, chips_cy1b = lay1b.stack_centers_logical([300.0, 58.0], gap=36.0, min_margin_y=14.0)

            # Compute smooth continuous deformation state synced to "stretch", "twist", "bend"
            stretch_u = math.sin(math.pi * sec_window(t_sec, self.t_b1_stretch - 0.15, 1.45)) if t_sec >= self.t_b1_stretch - 0.15 else 0.0
            twist_u = math.sin(math.pi * sec_window(t_sec, self.t_b1_twist - 0.05, 1.40)) if t_sec >= self.t_b1_twist - 0.05 else 0.0
            bend_u = math.sin(math.pi * sec_window(t_sec, self.t_b1_bend - 0.05, 1.75)) if t_sec >= self.t_b1_bend - 0.05 else 0.0

            base_morph = 0.5 - 0.5 * math.cos(max(0.0, t_sec - self.t_b1_topo) * 1.15)
            p_exp = lerp(7.5, 2.0, base_morph)
            sx = 1.0 + 0.42 * stretch_u - 0.10 * math.sin(t_sec * 1.4)
            sy = 1.0 - 0.24 * stretch_u + 0.08 * math.sin(t_sec * 1.4)
            w_amp = (12.0 + 16.0 * math.sin(base_morph * math.pi)) * sc

            cx_m, cy_m = self.pixel_cx, diag_cy1b * sc
            draw_studio_glow_circle(canvas, cx_m, cy_m, 230.0 * sc, STUDIO_GLACIER, alpha=0.10 * ba)
            hero_loop = _build_loop_path(
                cx_m, cy_m, 138.0 * sc,
                p_exp=p_exp, sx=sx, sy=sy,
                wave_amp=w_amp, wave_phase=t_sec * 2.8,
                twist_u=twist_u, bend_u=bend_u,
                max_half_w=540.0 * sc,
                max_half_h=138.0 * sc,
            )
            draw_luminous_gradient_path(
                canvas, hero_loop,
                (cx_m - 260.0 * sc, cy_m), (cx_m + 260.0 * sc, cy_m),
                [STUDIO_GLACIER, STUDIO_SAPPHIRE, STUDIO_IRIS],
                base_width=4.6, alpha=ba, scale=sc,
            )

            # Action indicator pills aligned horizontally at bottom of hero card
            chips = [
                ("STRETCH", stretch_u > 0.12, STUDIO_GLACIER),
                ("TWIST", twist_u > 0.12, STUDIO_IRIS),
                ("BEND", bend_u > 0.12, STUDIO_AMBER),
                ("1 LOOP  ·  INVARIANT", True, STUDIO_SAGE),
            ]
            xs = [560.0, 775.0, 990.0, 1280.0]
            ws = [180.0, 180.0, 180.0, 320.0]
            for (lbl, active, col), cx_c, cw in zip(chips, xs, ws):
                ca_chip = ba * (1.0 if active else 0.58)
                draw_studio_panel(
                    self.screen, (cx_c * sc, chips_cy1b * sc), (cw * sc, 58.0 * sc),
                    variant="callout_badge",
                    accent=col if active else STUDIO_INK_DIM,
                    alpha=ca_chip,
                    scale=sc,
                    corner_radius=14.0,
                )
                self.screen.draw_text(
                    lbl, (int(cx_c * sc), int(chips_cy1b * sc)),
                    font=self.font_label,
                    color=col if active else STUDIO_INK_DIM,
                    alpha=ca_chip,
                    anchor="center",
                )

    def _draw_beat2_rules(self, t_sec: float, frame: int) -> None:
        """22.61s -> 45.79s: Host Rules Intro -> Visual No-Tear & No-Glue Proofs -> Topologically Equivalent A ~= B."""
        sc = self.scale
        fps = max(1, int(self.fps))
        canvas = self.screen.canvas

        a_in = ease_out(sec_window(t_sec, self.t_b2, 0.45))
        a_out = 1.0 - ease_io(sec_window(t_sec, self.t_b3 - 0.55, 0.50))
        vis = a_in * a_out
        if vis <= 0.01:
            return

        # Phase 2A (22.61s -> 26.85s): Host Left + Right Preview Card ("TWO STRICT RULES")
        if t_sec < self.t_b2_no_tear + 0.55:
            host_exit = ease_io(sec_window(t_sec, self.t_b2_no_tear - 0.25, 0.65))
            host_vis = vis * (1.0 - host_exit)
            if host_vis > 0.01:
                hx = lerp(405.0, 305.0, host_exit)
                self._draw_host(t_sec, hx, host_vis, rim_color=STUDIO_CORAL)

            card_out = 1.0 - ease_io(sec_window(t_sec, self.t_b2_no_tear - 0.15, 0.55))
            ca = vis * card_out
            if ca > 0.01:
                lay = draw_studio_panel(
                    self.screen, (1305.0 * sc, 560.0 * sc), (780.0 * sc, 580.0 * sc),
                    variant="glass_card", accent=STUDIO_CORAL, secondary_accent=STUDIO_AMBER,
                    eyebrow="TOPOLOGY CONSTRAINTS", title="Two Strict Rules",
                    header_align="center", show_divider=True, alpha=ca, scale=sc, pad_y=32.0, return_layout=True,
                )
                y1, y2 = lay.stack_centers_logical([142.0, 142.0], gap=36.0, min_margin_y=28.0)
                for idx, (num_s, title_s, col, cy_r) in enumerate([
                    ("RULE 01", "NO TEARING", STUDIO_CORAL, y1),
                    ("RULE 02", "NO GLUING", STUDIO_AMBER, y2),
                ]):
                    iu = ease_overshoot(sec_window(t_sec, self.t_b2 + 0.45 + idx * 0.65, 0.50))
                    ra = ca * clamp01(iu)
                    if ra <= 0.01:
                        continue
                    draw_studio_panel(
                        self.screen, (1305.0 * sc, cy_r * sc), (660.0 * sc, 142.0 * sc),
                        variant="inset_row", accent=col, alpha=ra, scale=sc, pad_y=20.0,
                    )
                    self.screen.draw_text(num_s, (int(1025.0 * sc), int(cy_r * sc)), font=self.font_badge, color=col, alpha=ra, anchor="midleft")
                    self.screen.draw_text(title_s, (int(1585.0 * sc), int(cy_r * sc)), font=self.font_card_title, color=STUDIO_INK_HERO, alpha=ra, anchor="midright")

        # Phase 2B (26.65s -> 36.45s): Full-Stage Side-by-Side Visual Physics Constraints (No Tear | No Glue)
        if self.t_b2_no_tear - 0.10 <= t_sec < self.t_b2_equiv + 0.55:
            p2b_in = ease_out(sec_window(t_sec, self.t_b2_no_tear - 0.10, 0.50))
            p2b_out = 1.0 - ease_io(sec_window(t_sec, self.t_b2_equiv - 0.10, 0.50))
            ra = vis * p2b_in * p2b_out
            if ra > 0.01:
                self._draw_heading("TOPOLOGY RULES", ra, accent=STUDIO_CORAL)

                # Left Card: Rule 01 — No Tearing (elastic band pulled taut across dashed cut seam, blocked & snaps back)
                lay2l = draw_studio_panel(
                    self.screen, (555.0 * sc, 565.0 * sc), (760.0 * sc, 600.0 * sc),
                    variant="glass_card", accent=STUDIO_CORAL, secondary_accent=STUDIO_GLACIER,
                    eyebrow="RULE 01", title="No Tearing Allowed",
                    header_align="center", show_divider=True, alpha=ra, scale=sc, pad_y=32.0, return_layout=True,
                )
                diag_cy2l, badge_cy2l = lay2l.stack_centers_logical([290.0, 58.0], gap=34.0, min_margin_y=14.0)
                tear_pull = math.sin(math.pi * sec_window(t_sec, self.t_b2_tear_hit - 0.65, 2.20))
                tear_hit = ease_out(sec_window(t_sec, self.t_b2_tear_hit - 0.10, 0.45))
                cx1, cy1 = 555.0 * sc, diag_cy2l * sc
                # Elastic loop pulled taut horizontally, bounded inside diagram sub-rect
                loop1 = _build_loop_path(
                    cx1, cy1, 134.0 * sc, p_exp=2.4,
                    sx=1.30 + 0.34 * tear_pull, sy=0.78 - 0.18 * tear_pull,
                    max_half_w=240.0 * sc, max_half_h=128.0 * sc,
                )
                col_l1 = lerp_color(STUDIO_GLACIER, STUDIO_CORAL, tear_pull)
                draw_luminous_path(canvas, loop1, col_l1, base_width=4.2, alpha=ra, scale=sc)

                # Dashed cut attempt line + opposing pull arrows + Forbidden X
                if tear_pull > 0.05 or tear_hit > 0.01:
                    cut_a = ra * max(tear_pull, 0.72 * tear_hit)
                    cut_p = skia.Path()
                    cut_p.moveTo(cx1, cy1 - 134.0 * sc)
                    cut_p.lineTo(cx1, cy1 + 134.0 * sc)
                    dash_fx = skia.DashPathEffect.Make([10.0 * sc, 10.0 * sc], 0.0)
                    draw_luminous_path(canvas, cut_p, STUDIO_CORAL, base_width=2.8, alpha=0.85 * cut_a, scale=sc, path_effect=dash_fx)
                    # Pulling arrows left & right
                    for sgn in (-1.0, 1.0):
                        ax0 = cx1 + sgn * (250.0 + 18.0 * tear_pull) * sc
                        ax1 = cx1 + sgn * (302.0 + 24.0 * tear_pull) * sc
                        ap = skia.Path()
                        ap.moveTo(ax0, cy1)
                        ap.lineTo(ax1, cy1)
                        ap.moveTo(ax1 - sgn * 14.0 * sc, cy1 - 12.0 * sc)
                        ap.lineTo(ax1, cy1)
                        ap.lineTo(ax1 - sgn * 14.0 * sc, cy1 + 12.0 * sc)
                        draw_luminous_path(canvas, ap, STUDIO_CORAL, base_width=3.2, alpha=cut_a, scale=sc)

                    # Forbidden cut X medallion
                    draw_studio_glow_circle(canvas, cx1, cy1, 46.0 * sc, STUDIO_CORAL, alpha=0.55 * cut_a)
                    canvas.drawCircle(cx1, cy1, 28.0 * sc, skia.Paint(AntiAlias=True, Color=to_skia((28, 16, 22), int(235 * cut_a))))
                    xp = skia.Path()
                    r_x = 12.0 * sc
                    xp.moveTo(cx1 - r_x, cy1 - r_x); xp.lineTo(cx1 + r_x, cy1 + r_x)
                    xp.moveTo(cx1 + r_x, cy1 - r_x); xp.lineTo(cx1 - r_x, cy1 + r_x)
                    draw_luminous_path(canvas, xp, STUDIO_CORAL, base_width=3.6, alpha=cut_a, scale=sc)

                draw_studio_panel(
                    self.screen, (555.0 * sc, badge_cy2l * sc), (370.0 * sc, 58.0 * sc),
                    variant="callout_badge", accent=STUDIO_CORAL, alpha=ra, scale=sc, corner_radius=14.0,
                )
                self.screen.draw_text("NO TEAR  ·  CUT BLOCKED", (int(555.0 * sc), int(badge_cy2l * sc)), font=self.font_label, color=STUDIO_CORAL, alpha=ra, anchor="center")

                # Right Card: Rule 02 — No Gluing (two separate arcs pulled inward, repelled cleanly without overlap)
                g_in = ease_out(sec_window(t_sec, self.t_b2_no_glue - 0.15, 0.55))
                ga = ra * g_in
                if ga > 0.01:
                    lay2r = draw_studio_panel(
                        self.screen, (1365.0 * sc, 565.0 * sc), (760.0 * sc, 600.0 * sc),
                        variant="glass_card", accent=STUDIO_AMBER, secondary_accent=STUDIO_CORAL,
                        eyebrow="RULE 02", title="No Gluing Allowed",
                        header_align="center", show_divider=True, alpha=ga, scale=sc, pad_y=32.0, return_layout=True,
                    )
                    diag_cy2r, badge_cy2r = lay2r.stack_centers_logical([290.0, 58.0], gap=34.0, min_margin_y=14.0)
                    glue_approach = math.sin(math.pi * sec_window(t_sec, self.t_b2_glue_hit - 1.25, 2.80))
                    cx2, cy2 = 1365.0 * sc, diag_cy2r * sc
                    sep = lerp(136.0, 86.0, glue_approach) * sc
                    col_l2 = lerp_color(STUDIO_AMBER, STUDIO_CORAL, glue_approach)
                    # Two separate closed loops that approach the repulsion barrier without overlapping (r=72 < sep=86)
                    l_left = _build_loop_path(cx2 - sep, cy2, 72.0 * sc, p_exp=2.0, sx=0.95, sy=1.05, max_half_h=126.0 * sc)
                    l_right = _build_loop_path(cx2 + sep, cy2, 72.0 * sc, p_exp=2.0, sx=0.95, sy=1.05, max_half_h=126.0 * sc)
                    draw_luminous_path(canvas, l_left, STUDIO_GLACIER, base_width=4.0, alpha=ga, scale=sc)
                    draw_luminous_path(canvas, l_right, STUDIO_AMBER, base_width=4.0, alpha=ga, scale=sc)

                    # Inward pushing arrows on outer flanks
                    arr_a = ga * clamp01(0.35 + 0.65 * glue_approach)
                    for sgn in (-1.0, 1.0):
                        ax0 = cx2 + sgn * (sep + 128.0 * sc)
                        ax1 = cx2 + sgn * (sep + 84.0 * sc)
                        ap = skia.Path()
                        ap.moveTo(ax0, cy2)
                        ap.lineTo(ax1, cy2)
                        ap.moveTo(ax1 + sgn * 13.0 * sc, cy2 - 11.0 * sc)
                        ap.lineTo(ax1, cy2)
                        ap.lineTo(ax1 + sgn * 13.0 * sc, cy2 + 11.0 * sc)
                        draw_luminous_path(canvas, ap, col_l2, base_width=3.0, alpha=arr_a, scale=sc)

                    # Repulsion barrier + forbidden X at center
                    bar_a = ga * clamp01(0.35 + 0.65 * glue_approach)
                    bar_p = skia.Path()
                    bar_p.moveTo(cx2, cy2 - 122.0 * sc)
                    bar_p.lineTo(cx2, cy2 + 122.0 * sc)
                    draw_luminous_path(canvas, bar_p, col_l2, base_width=3.0, alpha=0.80 * bar_a, scale=sc)
                    draw_studio_glow_circle(canvas, cx2, cy2, 46.0 * sc, STUDIO_CORAL, alpha=0.55 * bar_a)
                    canvas.drawCircle(cx2, cy2, 28.0 * sc, skia.Paint(AntiAlias=True, Color=to_skia((28, 16, 22), int(235 * bar_a))))
                    xp2 = skia.Path()
                    r_x = 12.0 * sc
                    xp2.moveTo(cx2 - r_x, cy2 - r_x); xp2.lineTo(cx2 + r_x, cy2 + r_x)
                    xp2.moveTo(cx2 + r_x, cy2 - r_x); xp2.lineTo(cx2 - r_x, cy2 + r_x)
                    draw_luminous_path(canvas, xp2, STUDIO_CORAL, base_width=3.6, alpha=bar_a, scale=sc)

                    draw_studio_panel(
                        self.screen, (1365.0 * sc, badge_cy2r * sc), (395.0 * sc, 58.0 * sc),
                        variant="callout_badge", accent=STUDIO_AMBER, alpha=ga, scale=sc, corner_radius=14.0,
                    )
                    self.screen.draw_text("NO GLUE  ·  FUSION BLOCKED", (int(1365.0 * sc), int(badge_cy2r * sc)), font=self.font_label, color=STUDIO_AMBER, alpha=ga, anchor="center")

        # Phase 2C (36.35s -> 45.79s): Continuous Equivalence Morph A -> B ("Topologically Equivalent")
        if t_sec >= self.t_b2_equiv - 0.10:
            eq_in = ease_out(sec_window(t_sec, self.t_b2_equiv - 0.10, 0.55))
            ea = vis * eq_in
            self._draw_heading("TOPOLOGICAL EQUIVALENCE", ea, accent=STUDIO_SAGE)

            lay2c = draw_studio_panel(
                self.screen, (self.pixel_cx, 568.0 * sc), (1280.0 * sc, 620.0 * sc),
                variant="glass_card", accent=STUDIO_SAGE, secondary_accent=STUDIO_GLACIER,
                eyebrow="HOMEOMORPHISM", title="Unbroken Continuous Transformation",
                header_align="center", show_divider=True, alpha=ea, scale=sc, pad_y=32.0, return_layout=True,
            )
            diag_cy2c, lock_cy2c = lay2c.stack_centers_logical([295.0, 86.0], gap=30.0, min_margin_y=14.0)

            morph_u = ease_io(sec_window(t_sec, self.t_b2_equiv + 0.85, 4.40))
            # Left anchor Shape A, Center live morphing traveler, Right target Shape B
            ax_l, ax_c, ax_r = 560.0 * sc, 960.0 * sc, 1360.0 * sc
            cy_m = (diag_cy2c - 18.0) * sc
            lbl_y2c = (diag_cy2c + 124.0) * sc

            # Shape A (Rounded Square Loop)
            p_a = _build_loop_path(ax_l, cy_m, 108.0 * sc, p_exp=7.5, sx=1.0, sy=1.0, max_half_w=120.0 * sc, max_half_h=112.0 * sc)
            draw_luminous_path(canvas, p_a, STUDIO_GLACIER, base_width=3.6, alpha=0.82 * ea, scale=sc)
            self.screen.draw_text("SHAPE A", (int(ax_l), int(lbl_y2c)), font=self.font_badge, color=STUDIO_GLACIER, alpha=ea, anchor="center")

            # Live Morphing Center Shape (p=7.5 -> organic ripple -> p=2.0 circle), strictly bounded above lock bar
            p_mid = lerp(7.5, 2.0, morph_u)
            w_mid = math.sin(morph_u * math.pi) * 20.0 * sc
            col_mid = lerp_color(STUDIO_GLACIER, STUDIO_AMBER, morph_u)
            p_m = _build_loop_path(
                ax_c, cy_m, 122.0 * sc,
                p_exp=p_mid,
                sx=1.0 + 0.24 * math.sin(morph_u * math.pi),
                sy=1.0 - 0.14 * math.sin(morph_u * math.pi),
                wave_amp=w_mid, wave_phase=t_sec * 3.0,
                max_half_w=160.0 * sc, max_half_h=122.0 * sc,
            )
            draw_studio_glow_circle(canvas, ax_c, cy_m, 180.0 * sc, STUDIO_SAGE, alpha=0.11 * ea)
            draw_luminous_path(canvas, p_m, col_mid, base_width=4.4, alpha=ea, scale=sc)

            # Shape B (Smooth Circle Loop)
            b_vis = ea * clamp01(0.35 + 0.65 * morph_u)
            p_b = _build_loop_path(ax_r, cy_m, 108.0 * sc, p_exp=2.0, sx=1.0, sy=1.0, max_half_w=120.0 * sc, max_half_h=112.0 * sc)
            draw_luminous_path(canvas, p_b, STUDIO_AMBER, base_width=3.6, alpha=b_vis, scale=sc)
            self.screen.draw_text("SHAPE B", (int(ax_r), int(lbl_y2c)), font=self.font_badge, color=STUDIO_AMBER, alpha=b_vis, anchor="center")

            # Arrows connecting A -> Morph -> B
            for x0, x1, prog_arr in [(695.0, 800.0, clamp01(morph_u * 2.2)), (1120.0, 1225.0, clamp01((morph_u - 0.35) * 2.2))]:
                if prog_arr > 0.02:
                    ap = skia.Path()
                    xe = lerp(x0, x1, prog_arr) * sc
                    ap.moveTo(x0 * sc, cy_m)
                    ap.lineTo(xe, cy_m)
                    if prog_arr > 0.35:
                        ap.moveTo(xe - 12.0 * sc, cy_m - 10.0 * sc)
                        ap.lineTo(xe, cy_m)
                        ap.lineTo(xe - 12.0 * sc, cy_m + 10.0 * sc)
                    draw_luminous_path(canvas, ap, STUDIO_SAGE, base_width=3.0, alpha=ea * prog_arr, scale=sc)

            # Bottom Equivalent Lock Panel (42.55s -> 45.79s)
            lock_u = ease_out(sec_window(t_sec, self.t_b2_equiv_lock - 0.40, 0.60))
            if lock_u > 0.01:
                la = ea * lock_u
                draw_studio_panel(
                    self.screen, (self.pixel_cx, lock_cy2c * sc), (840.0 * sc, 86.0 * sc),
                    variant="inset_row", accent=STUDIO_SAGE, alpha=la, scale=sc, pad_y=16.0,
                )
                self.screen.draw_text("TOPOLOGICALLY EQUIVALENT", (int(815.0 * sc), int(lock_cy2c * sc)), font=self.font_badge, color=STUDIO_SAGE, alpha=la, anchor="center")
                with self.logical_canvas():
                    self.f_b2_equiv.place_centered(1220.0, lock_cy2c, optical=True)
                    self.f_b2_equiv.opacity = int(255 * la)
                    self.f_b2_equiv.write(self.screen, frame, int((self.t_b2_equiv_lock - 0.25) * fps), int(0.55 * fps), camera=None, animation_style="spark_trace")

    def _draw_genus_icon(self, cx: float, cy: float, holes: int, col, alpha: float) -> None:
        """Draws a crisp luminous silhouette + inner hole rings for 0, 1, or 2 holes."""
        sc = self.scale
        canvas = self.screen.canvas
        draw_studio_glow_circle(canvas, cx, cy, 130.0 * sc, col, alpha=0.14 * alpha)
        if holes == 0:
            outer = _build_loop_path(cx, cy, 98.0 * sc, p_exp=2.0)
            canvas.drawPath(outer, skia.Paint(AntiAlias=True, Color=to_skia(col, int(36 * alpha))))
            draw_luminous_path(canvas, outer, col, base_width=3.8, alpha=alpha, scale=sc)
        elif holes == 1:
            outer = _build_loop_path(cx, cy, 108.0 * sc, p_exp=2.0, sx=1.18, sy=0.88)
            inner = _build_loop_path(cx, cy, 42.0 * sc, p_exp=2.0, sx=1.18, sy=0.88)
            donut = skia.Path()
            donut.addPath(outer)
            donut.addPath(inner)
            donut.setFillType(skia.PathFillType.kEvenOdd)
            canvas.drawPath(donut, skia.Paint(AntiAlias=True, Color=to_skia(col, int(40 * alpha))))
            draw_luminous_path(canvas, outer, col, base_width=3.6, alpha=alpha, scale=sc)
            draw_luminous_path(canvas, inner, STUDIO_AMBER, base_width=3.2, alpha=alpha, scale=sc)
        else:
            outer = _build_loop_path(cx, cy, 114.0 * sc, p_exp=2.4, sx=1.35, sy=0.82)
            h1 = _build_loop_path(cx - 56.0 * sc, cy, 32.0 * sc, p_exp=2.0)
            h2 = _build_loop_path(cx + 56.0 * sc, cy, 32.0 * sc, p_exp=2.0)
            dbl = skia.Path()
            dbl.addPath(outer)
            dbl.addPath(h1)
            dbl.addPath(h2)
            dbl.setFillType(skia.PathFillType.kEvenOdd)
            canvas.drawPath(dbl, skia.Paint(AntiAlias=True, Color=to_skia(col, int(40 * alpha))))
            draw_luminous_path(canvas, outer, col, base_width=3.6, alpha=alpha, scale=sc)
            draw_luminous_path(canvas, h1, STUDIO_AMBER, base_width=3.0, alpha=alpha, scale=sc)
            draw_luminous_path(canvas, h2, STUDIO_AMBER, base_width=3.0, alpha=alpha, scale=sc)

    def _draw_beat3_mug_torus_sphere(self, t_sec: float) -> None:
        """45.79s -> 71.725s: Host Size/Angle Invariance -> Hole Count Grouping -> 3D Mug Morphs to Torus vs Solid Sphere."""
        sc = self.scale
        canvas = self.screen.canvas

        a_in = ease_out(sec_window(t_sec, self.t_b3, 0.45))
        a_out = 1.0 - ease_io(sec_window(t_sec, self.meta["duration_s"] - 0.15, 0.65))
        vis = a_in * a_out
        if vis <= 0.01:
            return

        # Phase 3A (45.79s -> 50.25s): Host Left + Right Size/Angle Invariance Demo
        if t_sec < self.t_b3_group + 0.55:
            host_exit = ease_io(sec_window(t_sec, self.t_b3_group - 0.30, 0.65))
            host_vis = vis * (1.0 - host_exit)
            if host_vis > 0.01:
                hx = lerp(405.0, 305.0, host_exit)
                self._draw_host(t_sec, hx, host_vis, rim_color=STUDIO_AMBER)

            card_out = 1.0 - ease_io(sec_window(t_sec, self.t_b3_group - 0.15, 0.50))
            ca = vis * card_out
            if ca > 0.01:
                lay3a = draw_studio_panel(
                    self.screen, (1305.0 * sc, 560.0 * sc), (780.0 * sc, 580.0 * sc),
                    variant="glass_card", accent=STUDIO_AMBER, secondary_accent=STUDIO_GLACIER,
                    eyebrow="TOPOLOGICAL INVARIANCE", title="Size & Angles Ignored",
                    header_align="center", show_divider=True, alpha=ca, scale=sc, pad_y=32.0, return_layout=True,
                )
                diag_cy3a, lbl_cy3a = lay3a.stack_centers_logical([295.0, 44.0], gap=28.0, min_margin_y=14.0)
                pulse = 1.0 + 0.24 * math.sin((t_sec - self.t_b3) * 2.4)
                tilt = 0.25 * math.cos((t_sec - self.t_b3) * 1.9)
                cx_p, cy_p = 1305.0 * sc, diag_cy3a * sc
                outer = _build_loop_path(cx_p, cy_p, 118.0 * sc * pulse, p_exp=2.0, sx=1.18 + tilt, sy=0.88 - tilt * 0.5, max_half_w=320.0 * sc, max_half_h=138.0 * sc)
                inner = _build_loop_path(cx_p, cy_p, 44.0 * sc * pulse, p_exp=2.0, sx=1.18 + tilt, sy=0.88 - tilt * 0.5, max_half_w=135.0 * sc, max_half_h=60.0 * sc)
                draw_luminous_path(canvas, outer, STUDIO_GLACIER, base_width=4.0, alpha=ca, scale=sc)
                draw_luminous_path(canvas, inner, STUDIO_AMBER, base_width=3.6, alpha=ca, scale=sc)
                self.screen.draw_text("HOLES = 1  (UNCHANGED)", (int(1305.0 * sc), int(lbl_cy3a * sc)), font=self.font_badge, color=STUDIO_AMBER, alpha=ca, anchor="center")

        # Phase 3B-1 (50.00s -> 56.45s): Hole-Count Classification Buckets (0, 1, 2 Holes)
        if self.t_b3_group - 0.15 <= t_sec < self.t_b3_mug + 0.45:
            b_in = ease_out(sec_window(t_sec, self.t_b3_group - 0.15, 0.50))
            b_out = 1.0 - ease_io(sec_window(t_sec, self.t_b3_mug - 0.15, 0.45))
            ba = vis * b_in * b_out
            if ba > 0.01:
                self._draw_heading("TOPOLOGICAL GENUS", ba, accent=STUDIO_AMBER)
                buckets = [
                    (440.0, 0, "0 HOLES", "Sphere  ·  g = 0", STUDIO_IRIS, 0.0),
                    (960.0, 1, "1 HOLE", "Torus / Mug  ·  g = 1", STUDIO_AMBER, 0.85),
                    (1480.0, 2, "2 HOLES", "Double Torus  ·  g = 2", STUDIO_GLACIER, 1.70),
                ]
                for cx_b, h_cnt, ttl, sub, col, delay in buckets:
                    iu = ease_overshoot(sec_window(t_sec, self.t_b3_group + delay, 0.55))
                    if iu <= 0.01:
                        continue
                    ia = ba * clamp01(iu)
                    draw_studio_panel(
                        self.screen, (cx_b * sc, 565.0 * sc), (455.0 * sc, 540.0 * sc),
                        variant="glass_card", accent=col, eyebrow=f"CLASS {h_cnt}", title=ttl,
                        header_align="center", show_divider=True, alpha=ia, scale=sc, pad_y=30.0,
                    )
                    self._draw_genus_icon(cx_b * sc, 585.0 * sc, h_cnt, col, ia)
                    self.screen.draw_text(sub, (int(cx_b * sc), int(775.0 * sc)), font=self.font_badge, color=col, alpha=ia, anchor="center")

        # Phase 3B-2 (56.20s -> 71.725s): ModernGL 3D Mug -> Torus Homeomorphism + Solid Sphere Comparison
        if t_sec >= self.t_b3_mug - 0.15:
            m_in = ease_out(sec_window(t_sec, self.t_b3_mug - 0.15, 0.55))
            ma = vis * m_in
            self._draw_heading("TOPOLOGICAL GENUS", ma, accent=STUDIO_AMBER)

            # Smoothly morph Mug -> Torus (58.65s -> 62.25s)
            morph_t = ease_io(sec_window(t_sec, self.t_b3_morph_st, self.t_b3_morph_end - self.t_b3_morph_st))
            if abs(self.current_3d_morph_t - morph_t) > 1e-4:
                self.current_3d_morph_t = morph_t
                self.surface3d._rebuild()

            # Smoothly shift Torus from center to screen LEFT (+310 in -z camera) when Sphere enters
            shift_u = ease_io(sec_window(t_sec, self.t_b3_sphere - 0.25, 0.95))
            self.surface3d.set_pos3d(lerp(0.0, 310.0, shift_u), 18.0, 0.0)

            # Update ceramic material tint smoothly from Glacier (Mug) -> Amber (Donut/Torus)
            col_3d = lerp_color(STUDIO_GLACIER, STUDIO_AMBER, morph_t)
            if self.surface3d.material is not None:
                self.surface3d.material.color = (col_3d[0] / 255.0, col_3d[1] / 255.0, col_3d[2] / 255.0, 1.0)
            self.surface3d.fill_color = col_3d
            self.surface3d.opacity = int(255 * ma)
            self.surface3d.set_scale(1.06 - 0.06 * shift_u)

            # Continuous camera orbit & gentle specimen rotation
            orbit_t = max(0.0, t_sec - self.t_b3_mug)
            cam_ang = 0.22 * math.sin(orbit_t * 0.45)
            self.cam3d.pos = (840.0 * math.sin(cam_ang), 155.0 + 18.0 * math.cos(orbit_t * 0.52), -840.0 * math.cos(cam_ang))
            self.cam3d.look_at = (0.0, -10.0, 0.0)

            rot_y = 22.0 + orbit_t * 28.0
            self.surface3d.set_rotation(rx=24.0 + 5.0 * math.sin(orbit_t * 0.9), ry=rot_y, rz=3.0 * math.cos(orbit_t * 0.7))

            # Solid Sphere enters on screen RIGHT (-310 in -z camera) at 64.55s
            sph_u = ease_out(sec_window(t_sec, self.t_b3_sphere - 0.10, 0.75))
            sph_vis = ma * sph_u
            if sph_vis > 0.01:
                self.sphere3d.visible = True
                self.sphere3d.set_rotation(rx=14.0, ry=-rot_y * 0.80, rz=0.0)
                self.sphere3d.set_scale(lerp(0.25, 1.0, sph_u))
                self.sphere3d.opacity = int(255 * sph_vis)
            else:
                self.sphere3d.visible = False

            # Studio ambient glow halos behind 3D solids
            p_mug = self.cam3d.project(*self.surface3d.pos3d, screen_w=self.pixel_w, screen_h=self.pixel_h)
            if p_mug is not None:
                draw_studio_glow_circle(canvas, p_mug[0], p_mug[1], 240.0 * sc, col_3d, alpha=0.12 * ma)
            if sph_vis > 0.01:
                p_sph = self.cam3d.project(*self.sphere3d.pos3d, screen_w=self.pixel_w, screen_h=self.pixel_h)
                if p_sph is not None:
                    draw_studio_glow_circle(canvas, p_sph[0], p_sph[1], 240.0 * sc, STUDIO_IRIS, alpha=0.12 * sph_vis)

            self.gl3d_scene.opacity = int(255 * ma)
            self.gl3d_scene.draw(self.screen)

            # Projected Badge under Mug / Torus
            if p_mug is not None:
                mx_sc = p_mug[0]
                draw_studio_panel(
                    self.screen, (mx_sc, 835.0 * sc), (470.0 * sc, 118.0 * sc),
                    variant="inset_row", accent=col_3d, alpha=ma, scale=sc, pad_y=16.0,
                )
                if morph_t < 0.25:
                    self.screen.draw_text("COFFEE MUG", (int(mx_sc), int(812.0 * sc)), font=self.font_badge, color=STUDIO_INK_HERO, alpha=ma, anchor="center")
                elif shift_u < 0.35:
                    with self.logical_canvas():
                        self.f_b3_mug_torus.place_centered(mx_sc / sc, 812.0, optical=True)
                        self.f_b3_mug_torus.opacity = int(255 * ma)
                        self.f_b3_mug_torus.draw(self.screen, camera=None)
                else:
                    self.screen.draw_text("TORUS (DONUT)", (int(mx_sc), int(812.0 * sc)), font=self.font_badge, color=STUDIO_INK_HERO, alpha=ma, anchor="center")
                self.screen.draw_text("HOLES: 1   ·   GENUS  g = 1", (int(mx_sc), int(858.0 * sc)), font=self.font_label, color=col_3d, alpha=ma, anchor="center")

            # Projected Badge under Solid Sphere
            if sph_vis > 0.01:
                p_sph = self.cam3d.project(*self.sphere3d.pos3d, screen_w=self.pixel_w, screen_h=self.pixel_h)
                if p_sph is not None:
                    sx_sc = p_sph[0]
                    draw_studio_panel(
                        self.screen, (sx_sc, 835.0 * sc), (470.0 * sc, 118.0 * sc),
                        variant="inset_row", accent=STUDIO_IRIS, alpha=sph_vis, scale=sc, pad_y=16.0,
                    )
                    self.screen.draw_text("SOLID SPHERE", (int(sx_sc), int(812.0 * sc)), font=self.font_badge, color=STUDIO_INK_HERO, alpha=sph_vis, anchor="center")
                    self.screen.draw_text("HOLES: 0   ·   GENUS  g = 0", (int(sx_sc), int(858.0 * sc)), font=self.font_label, color=STUDIO_IRIS, alpha=sph_vis, anchor="center")

            # Center Category Inequality Callout ("अलग-अलग categories")
            diff_u = ease_overshoot(sec_window(t_sec, self.t_b3_diff - 0.20, 0.55))
            if diff_u > 0.01:
                da = ma * clamp01(diff_u)
                div_shader = skia.GradientShader.MakeLinear(
                    [skia.Point(self.pixel_cx, 250.0 * sc), skia.Point(self.pixel_cx, 730.0 * sc)],
                    [
                        to_skia(STUDIO_CORAL, 0),
                        to_skia(STUDIO_CORAL, int(135 * da)),
                        to_skia(STUDIO_CORAL, int(135 * da)),
                        to_skia(STUDIO_CORAL, 0),
                    ],
                    [0.0, 0.25, 0.75, 1.0],
                )
                canvas.drawLine(
                    self.pixel_cx, 250.0 * sc,
                    self.pixel_cx, 730.0 * sc,
                    skia.Paint(Shader=div_shader, StrokeWidth=max(1.4, 2.0 * sc), AntiAlias=True),
                )
                draw_studio_panel(
                    self.screen, (self.pixel_cx, 505.0 * sc), (260.0 * sc, 104.0 * sc),
                    variant="callout_badge", accent=STUDIO_CORAL, alpha=da, scale=sc, corner_radius=18.0,
                )
                self.screen.draw_text("g = 1  ≠  g = 0", (int(self.pixel_cx), int(484.0 * sc)), font=self.font_badge, color=STUDIO_CORAL, alpha=da, anchor="center")
                self.screen.draw_text("DIFFERENT GENUS", (int(self.pixel_cx), int(524.0 * sc)), font=self.font_badge_sm, color=STUDIO_INK_PRIMARY, alpha=da, anchor="center")

    def draw(self, frame: int) -> None:
        t_sec = frame / float(max(1, self.fps))
        self.micro_motion(frame)

        draw_void_backdrop(self.screen)
        self.bg_aurora.draw(self.screen, frame)
        self._draw_studio_depth(t_sec)

        if t_sec < self.t_b2:
            self._draw_beat1_intro(t_sec)
        elif t_sec < self.t_b3:
            self._draw_beat2_rules(t_sec, frame)
        else:
            self._draw_beat3_mug_torus_sphere(t_sec)


if __name__ == "__main__":
    Scene8.run()
