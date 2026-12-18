"""Gridnum All of Maths — Scene 10: Applied Mathematics, Kinematics & Information Theory."""

import math
import os
import sys
import skia

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

from clients.gridnum._brand.palette import (
    COLOR_ACCENT_EMERALD,
    COLOR_ACCENT_GOLD,
    COLOR_ALERT,
    COLOR_BG_CARD,
    COLOR_BG_DARK,
    COLOR_BG_SURFACE,
    COLOR_BORDER,
    COLOR_BORDER_HOT,
    COLOR_CYAN_GLOW,
    COLOR_TEXT_DIM,
    COLOR_TEXT_HERO,
    COLOR_TEXT_PRIMARY,
)
from clients.gridnum.videos.all_of_maths._common import (
    draw_luminous_path,
    draw_room_bg,
    ease_io,
    ease_out,
    fade,
    frame_window,
    lerp,
    typewriter,
)
from engine import GameScene, ORIGIN, Rect
from engine.assets import AssetRenderer
from engine.characters import CharacterPresets, Expression, PuppetCharacter
from engine.environment import MathGridBackground
from engine.geometry import Arrow
from engine.geometry.two_d import Circle2D
from engine.typesetting import Formula
from engine.ui import UIRenderer

LOGICAL_W   = 1920
LOGICAL_H   = 1080
FPS         = 30
DURATION    = 75.0
N_FRAMES    = int(DURATION * FPS)

# -- Timings --
T_FADE_IN   = 0
T_A1_START  = int( 0.0 * FPS)   # Classroom: Probability & Bayes theorem on blackboard
T_A2_START  = int(25.0 * FPS)   # Classroom: Kinematics & Projectile motion
T_A3_START  = int(55.0 * FPS)   # Transition to Digital Realm: Information Theory & Data Flow
T_OUT       = N_FRAMES - int(2.5 * FPS) # 72.5s (Smooth cinematic fade out)
T_END       = N_FRAMES

# ── Colours ───────────────────────────────────────────────────────────────────
BG          = COLOR_BG_DARK
BG_GRID     = COLOR_BORDER


class AppliedMathsScene(GameScene):
    def __init__(self, **kwargs):
        kwargs.setdefault('fps', FPS)
        kwargs.setdefault('bg_color', BG)
        super().__init__(**kwargs)
        self.scene_length = N_FRAMES

    def setup(self):
        # Audio schedule (preserved exact sound design)
        self.add_sound("drone_mystery.wav", start_frame=0, gain_db=-2.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A1_START, gain_db=-1.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A2_START, gain_db=-1.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A3_START, gain_db=-1.0)

        self.scene_length = N_FRAMES
        self.ui = UIRenderer(self, use_gl=True)
        self.assets = AssetRenderer(self)

        # Studio Typography Fonts (Pass unscaled logical size per Master Scaling Matrix)
        self.font_tx_rx = self.get_font("Inter_24pt-Bold.ttf", 22)
        self.font_tx_rx_sub = self.get_font("Inter_24pt-Medium.ttf", 15)
        self.font_subtext = self.get_font("Inter_24pt-Medium.ttf", 13)
        self.font_packet = self.get_font("FiraCode-Bold.ttf", 13)

        # Background grid matching physical buffer dimensions
        self.grid = MathGridBackground(
            width=self.pixel_w, height=self.pixel_h,
            bg_color=BG, line_color=BG_GRID,
            cell_size=60, major_every=4,
            minor_opacity=0.08, major_opacity=0.20,
            scale=self.scale, vignette=False, spotlight=False
        )

        # Classroom Scientist Setup (World Space logical coordinates)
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

        setup = r"\usepackage{amsmath}\usepackage{amssymb}\usepackage{xcolor}"

        # ── Animation 1: Probability on blackboard ──
        self.f_prob_title = Formula(
            r"\textbf{Probability}",
            font_size=46,
            color=COLOR_CYAN_GLOW,
            setup=setup,
        )
        self.f_prob_eq = Formula(
            r"P(A|B) = \frac{P(B|A)P(A)}{P(B)}",
            font_size=46,
            color=COLOR_TEXT_PRIMARY,
            setup=setup,
        )

        # ── Animation 2: Kinematics & Projectile on blackboard ──
        self.f_app_title = Formula(
            r"\textbf{Applied Mathematics}",
            font_size=46,
            color=COLOR_CYAN_GLOW,
            setup=setup,
        )
        self.f_kine_eq_1 = Formula(
            r"d = v_0 t + \frac{1}{2} a t^2",
            font_size=52,
            color=COLOR_TEXT_PRIMARY,
            setup=setup,
        )
        self.f_vx = Formula(r"v_x", font_size=32, color=COLOR_ALERT)
        self.f_vy = Formula(r"v_y", font_size=32, color=COLOR_ACCENT_EMERALD)

        self.ball = Circle2D(
            x=0, y=0,
            radius=11,
            color=COLOR_ACCENT_GOLD,
            fill=True,
            fill_opacity=1.0
        )

        # ── Animation 3: Applied Mathematics ──
        self.a3_title = Formula(
            r"\textbf{Applied Mathematics}",
            font_size=72,
            color=COLOR_TEXT_HERO,
            setup=setup,
        )

    def draw_pill_centered(self, surface, text, center_x, center_y, font,
                           bg_color=COLOR_BG_CARD, border_color=COLOR_CYAN_GLOW,
                           text_color=COLOR_CYAN_GLOW, pad_x=24, pad_y=10,
                           border_radius=None, border_width=2.0, alpha=1.0):
        if not text or alpha <= 0.005:
            return
        tw, th = font.text_size(text)
        sc_padx = pad_x * self.scale
        sc_pady = pad_y * self.scale
        pw = float(tw + sc_padx * 2)
        ph = float(th + sc_pady * 2)
        r = float(border_radius) if border_radius is not None else (ph * 0.5)

        cx = float(center_x)
        cy = float(center_y)
        c_border = border_color[:3]
        eff_bw = max(1.0, float(border_width * self.scale))

        self.draw_card(
            target=surface,
            rect=Rect(cx - pw * 0.5, cy - ph * 0.5, pw, ph),
            bg_color=bg_color[:3],
            border_color=c_border,
            border_radius=r,
            border_width=eff_bw,
            alpha=alpha,
            logical=False,
        )

        # Optically Centered Typography (compensating for glyph ink bounding box)
        canvas = surface.canvas
        bounds = skia.Rect()
        font.skia_font.measureText(text, bounds=bounds)
        metrics = font.skia_font.getMetrics()
        total_h = -metrics.fAscent + metrics.fDescent
        baseline = -total_h * 0.5 - metrics.fAscent
        glyph_center_y = baseline + (bounds.top() + bounds.bottom()) * 0.5
        tc = (*text_color[:3], int(255 * alpha))
        font.draw_to_canvas(canvas, text, (cx, cy - glyph_center_y), color=tc, anchor="center", alpha=alpha)

    def draw(self, frame):
        surface = self.screen
        surface.fill(BG)
        self.grid.draw(surface, frame)

        # ── CLASSROOM (ANIMATIONS 1 & 2) ──
        t_board_zoom = ease_io(frame_window(frame, T_A3_START - 60, 60))
        a_classroom = 1.0 - t_board_zoom

        if a_classroom > 0.001:
            cam_zoom = lerp(1.0, 1.8, t_board_zoom) if t_board_zoom > 0 else 1.0

            with surface.save_layer_alpha(alpha=int(255 * a_classroom)):
                if cam_zoom > 1.0:
                    target_focus_x = self.board_cx
                    target_focus_y = self.board_cy
                    cam_x = lerp(self.pixel_cx, target_focus_x, t_board_zoom)
                    cam_y = lerp(self.pixel_cy, target_focus_y, t_board_zoom)
                    surface.canvas.save()
                    surface.canvas.translate(self.pixel_cx, self.pixel_cy)
                    surface.canvas.scale(cam_zoom, cam_zoom)
                    surface.canvas.translate(-cam_x, -cam_y)

                # Room background and blackboard
                draw_room_bg(self, surface, self.pixel_w, self.pixel_h, warm_tint=0.0)
                self.assets.draw_blackboard(
                    self.bx, self.by, self.bw, self.bh,
                    alpha=255, frame_color=(70, 48, 28), board_color=(28, 52, 40),
                    surface=surface, camera=False
                )

                # ── Animation 1: Probability & Bayes Theorem ──
                a_prob = fade(frame, T_A1_START + 60, 30, T_A2_START - 30, 30)
                if a_prob > 0.001:
                    # Heading
                    self.f_prob_title.x = self.logical_board_cx - self.f_prob_title.get_width() // 2
                    self.f_prob_title.y = self.logical_by + 48
                    self.f_prob_title.opacity = int(255 * a_prob)
                    self.f_prob_title.write(surface, frame, T_A1_START + 60, 30)

                    # Equation (Bayes Theorem perfectly centered)
                    self.f_prob_eq.x = self.logical_board_cx - self.f_prob_eq.get_width() // 2
                    self.f_prob_eq.y = self.logical_by + self.logical_bh // 2 - self.f_prob_eq.get_height() // 2 + 30
                    self.f_prob_eq.opacity = int(255 * a_prob)
                    self.f_prob_eq.write(surface, frame, T_A1_START + 110, 60)

                # ── Animation 2: Kinematics & Projectile Motion ──
                a_kine = fade(frame, T_A2_START + 30, 30, T_A3_START - 30, 30)
                if a_kine > 0.001:
                    # Heading
                    self.f_app_title.x = self.logical_board_cx - self.f_app_title.get_width() // 2
                    self.f_app_title.y = self.logical_by + 48
                    self.f_app_title.opacity = int(255 * a_kine)
                    self.f_app_title.write(surface, frame, T_A2_START + 30, 30)

                    # Kinematics equation (early in A2)
                    t_kine_eq = fade(frame, T_A2_START + 60, 30, T_A2_START + 450, 30)
                    if t_kine_eq > 0.001:
                        self.f_kine_eq_1.x = self.logical_board_cx - self.f_kine_eq_1.get_width() // 2
                        self.f_kine_eq_1.y = self.logical_by + self.logical_bh // 2 - self.f_kine_eq_1.get_height() // 2 + 30
                        self.f_kine_eq_1.opacity = int(255 * t_kine_eq * a_kine)
                        self.f_kine_eq_1.write(surface, frame, T_A2_START + 60, 60)

                    # Projectile motion on board
                    t_proj = fade(frame, T_A2_START + 500, 30, T_A3_START - 30, 30)
                    if t_proj > 0.001:
                        board_pad_x = 160.0 * self.scale
                        start_x = float(self.bx) + board_pad_x
                        start_y = float(self.by + self.bh) - 185.0 * self.scale
                        target_range = float(self.bw) - 2.0 * board_pad_x

                        theta = math.radians(50)
                        g = 520.0 * self.scale
                        v0 = math.sqrt(target_range * g / math.sin(2.0 * theta))
                        t_ground = 2.0 * (v0 * math.sin(theta)) / g

                        # Stateless time loop for projectile
                        sim_t = max(0.0, (frame - (T_A2_START + 500)) / float(FPS))
                        proj_cycle = sim_t % (t_ground + 0.8)
                        clamped_t = min(proj_cycle, t_ground)

                        # Full trajectory path (dashed preview arc)
                        path_points = []
                        n_steps = 70
                        for pt in range(n_steps + 1):
                            tt = (pt / float(n_steps)) * t_ground
                            px = start_x + (v0 * math.cos(theta)) * tt
                            py = start_y - (v0 * math.sin(theta) * tt - 0.5 * g * tt * tt)
                            path_points.append((float(px), float(py)))

                        if len(path_points) > 1:
                            dash_alpha = int(t_proj * 140)
                            line_color = (*COLOR_CYAN_GLOW, dash_alpha)
                            line_w = max(1.5, 2.8 * self.scale)
                            for i in range(0, len(path_points) - 1, 3):
                                end_i = min(i + 2, len(path_points) - 1)
                                surface.draw_line(line_color, path_points[i], path_points[end_i], width=line_w)

                        # Current ball position
                        curr_x = start_x + (v0 * math.cos(theta)) * clamped_t
                        curr_y = start_y - (v0 * math.sin(theta) * clamped_t - 0.5 * g * clamped_t * clamped_t)

                        # Ball glow & core
                        self.ball.x = curr_x / self.scale
                        self.ball.y = curr_y / self.scale
                        self.ball.opacity = int(t_proj * 255)
                        self.ball.draw(surface)

                        # Velocity vector arrows
                        if clamped_t > 0.05:
                            vx = v0 * math.cos(theta)
                            vy = -(v0 * math.sin(theta) - g * clamped_t)
                            arrow_scale_len = 0.18

                            board_left = float(self.bx) + 20.0 * self.scale
                            board_right = float(self.bx + self.bw) - 20.0 * self.scale
                            board_top = float(self.by) + 20.0 * self.scale
                            board_bottom = float(self.by + self.bh) - 20.0 * self.scale

                            tip_hx = max(board_left, min(curr_x + vx * arrow_scale_len, board_right))
                            tip_hy = max(board_top, min(curr_y + vy * arrow_scale_len, board_bottom))

                            # Horizontal velocity (ALERT Red)
                            hx_arrow = Arrow(
                                tail=(curr_x, curr_y),
                                tip=(tip_hx, curr_y),
                                color=COLOR_ALERT,
                                stroke=max(2, int(3.5 * self.scale)),
                                head_len=int(14 * self.scale),
                                head_width=int(10 * self.scale)
                            )
                            hx_arrow.opacity = int(t_proj * 255)
                            hx_arrow.draw(surface)

                            self.f_vx.opacity = int(t_proj * 255)
                            self.f_vx.x = ((curr_x + tip_hx) / 2.0) / self.scale - self.f_vx.get_width() / 2.0
                            self.f_vx.y = curr_y / self.scale + 14
                            self.f_vx.draw(surface)

                            # Vertical velocity (EMERALD Green)
                            hy_arrow = Arrow(
                                tail=(curr_x, curr_y),
                                tip=(curr_x, tip_hy),
                                color=COLOR_ACCENT_EMERALD,
                                stroke=max(2, int(3.5 * self.scale)),
                                head_len=int(14 * self.scale),
                                head_width=int(10 * self.scale)
                            )
                            hy_arrow.opacity = int(t_proj * 255)
                            hy_arrow.draw(surface)

                            self.f_vy.opacity = int(t_proj * 255)
                            self.f_vy.x = curr_x / self.scale - self.f_vy.get_width() - 14
                            self.f_vy.y = ((curr_y + tip_hy) / 2.0) / self.scale - self.f_vy.get_height() / 2.0
                            self.f_vy.draw(surface)

                # ── Scientist Gaze & Animation (Classroom) ──
                dt = 1.0 / float(FPS)
                self.scientist.animate_idle(frame * dt)

                # Dynamic eye tracking (Physical screen coordinates match camera-resolved eye origin across all resolutions)
                if a_kine > 0.1 and frame >= T_A2_START + 500:
                    # Gaze tracks projectile ball
                    self.scientist.look_at((self.ball.x * self.scale, (self.ball.y - 180.0) * self.scale), getattr(self, 'camera', None))
                elif a_kine > 0.1 or a_prob > 0.1:
                    # Gaze tracks board center formulas
                    self.scientist.look_at((self.board_cx, self.board_cy - 180.0 * self.scale), getattr(self, 'camera', None))
                else:
                    self.scientist.look_at(None)

                self.scientist.update(dt)
                self.scientist.draw(surface, getattr(self, 'camera', None))

                if cam_zoom > 1.0:
                    surface.canvas.restore()

        # ── DIALOGUE HUD 1 (PROBABILITY) ──
        a_hud1 = fade(frame, T_A1_START + 60, 30, T_A2_START - 30, 30)
        if a_hud1 > 0.001:
            text1 = "Probability calculates uncertainty, but to design physical systems, we use Applied Mathematics."
            rev1 = typewriter(frame, T_A1_START + 60, len(text1), cps=26)
            self.ui.draw_dialogue_hud(
                text=text1, speaker="NARRATOR", revealed_chars=rev1, frame=frame,
                scale=self.scale, pos=None,
                box_w=1400, name_w=250,
                bg_color=(*COLOR_BG_SURFACE, 230),
                border_color=(*COLOR_BORDER_HOT, 220),
                name_bg_color=(*COLOR_BG_DARK, 255),
                name_color=COLOR_CYAN_GLOW,
                alpha=a_hud1
            )

        # ── DIALOGUE HUD 2 (APPLIED MATHEMATICS) ──
        a_hud2 = fade(frame, T_A2_START + 120, 30, T_A3_START - 120, 30)
        if a_hud2 > 0.001:
            text2 = "Equations describe the fundamental principles of the physical world, allowing us to model complex systems."
            rev2 = typewriter(frame, T_A2_START + 120, len(text2), cps=26)
            self.ui.draw_dialogue_hud(
                text=text2, speaker="NARRATOR", revealed_chars=rev2, frame=frame,
                scale=self.scale, pos=None,
                box_w=1400, name_w=250,
                bg_color=(*COLOR_BG_SURFACE, 230),
                border_color=(*COLOR_BORDER_HOT, 220),
                name_bg_color=(*COLOR_BG_DARK, 255),
                name_color=COLOR_CYAN_GLOW,
                alpha=a_hud2
            )

        # ── ANIMATION 3: INFORMATION THEORY & DATA TRANSMISSION ──
        if frame >= T_A3_START - 30:
            a_data = fade(frame, T_A3_START, 30, T_OUT, 30)
            if a_data > 0.001:
                # 1. Main Topic Heading (72pt hero title matching scenes 1-9)
                self.a3_title.opacity = int(a_data * 255)
                self.a3_title.x = int(self.CX - self.a3_title.get_width() // 2)
                self.a3_title.y = 65
                self.a3_title.write(surface, frame, T_A3_START, 45)

                # 2. Transmission Link Geodesic Arc
                LOGICAL_SRC_X = 450.0
                LOGICAL_DST_X = 1470.0
                LOGICAL_NODE_Y = 580.0

                src_x = LOGICAL_SRC_X * self.scale
                dst_x = LOGICAL_DST_X * self.scale
                node_y = LOGICAL_NODE_Y * self.scale
                span_w = dst_x - src_x
                arc_h = 300.0 * self.scale

                arc_points = []
                n_pts = 160
                for i in range(n_pts + 1):
                    p = i / float(n_pts)
                    px = src_x + span_w * p
                    py = node_y - arc_h * math.sin(p * math.pi)
                    arc_points.append((float(px), float(py)))

                # 4-Tier Luminous Vector Synthesis for Dotted Data Channel
                path_arc = skia.Path()
                path_arc.moveTo(arc_points[0][0], arc_points[0][1])
                for pt in arc_points[1:]:
                    path_arc.lineTo(pt[0], pt[1])

                dot_len = max(0.1, 1.0 * self.scale)
                dot_gap = max(14.0, 18.0 * self.scale)
                dot_effect = skia.DashPathEffect.Make([dot_len, dot_gap], 0.0)
                draw_luminous_path(
                    surface.canvas,
                    path_arc,
                    COLOR_CYAN_GLOW,
                    base_width=3.8,
                    alpha=a_data,
                    scale=self.scale,
                    path_effect=dot_effect,
                )

                # 3. Moving Data Packets with Binary Payloads
                n_packets = 5
                dt_packet = (frame - T_A3_START) * 0.022
                payloads = ["1011", "0100", "1101", "0010", "1110"]

                for i in range(n_packets):
                    p_norm = (dt_packet + (i / float(n_packets))) % 1.0
                    px = src_x + span_w * p_norm
                    py = node_y - arc_h * math.sin(p_norm * math.pi)

                    # Velocity tangent for rotation
                    dx = span_w
                    dy = -arc_h * math.pi * math.cos(p_norm * math.pi)
                    rot_deg = math.degrees(math.atan2(dy, dx))

                    pw = int(round(68.0 * self.scale))
                    ph = int(round(28.0 * self.scale))
                    pr = int(round(8.0 * self.scale))

                    surface.canvas.save()
                    surface.canvas.translate(px, py)
                    surface.canvas.rotate(rot_deg)

                    # Packet card body
                    rect_pkt = Rect(-pw // 2, -ph // 2, pw, ph)
                    surface.draw_rect(
                        rect_pkt,
                        fill=(*COLOR_BG_CARD, int(230 * a_data)),
                        stroke=(*COLOR_CYAN_GLOW, int(220 * a_data)),
                        width=max(1.8, 2.0 * self.scale),
                        border_radius=float(pr)
                    )

                    # Binary text inside packet
                    bit_str = payloads[i % len(payloads)]
                    self.font_packet.draw_to_canvas(
                        surface.canvas,
                        bit_str,
                        (0, 0),
                        color=(*COLOR_TEXT_HERO, int(255 * a_data)),
                        anchor="center",
                        alpha=a_data
                    )
                    surface.canvas.restore()

                # 4. Source (TX) & Destination (RX) Glowing Nodes
                # Source Node (Cyan Transmitter) - Enlarged node dot & radar
                pulse_src = (frame * 0.08) % (math.pi * 2)
                radar_r = int(round((64.0 + 18.0 * math.sin(pulse_src)) * self.scale))
                surface.draw_circle((int(round(src_x)), int(round(node_y))), radar_r, color=(*COLOR_CYAN_GLOW, int(50 * a_data)), width=max(1, int(round(2.5 * self.scale))))
                self.draw_glow_circle(
                    center=(LOGICAL_SRC_X, LOGICAL_NODE_Y), radius=48.0,
                    color=COLOR_CYAN_GLOW, alpha=a_data, white_core=True,
                    target=surface
                )

                # Destination Node (Gold Receiver) - Enlarged node dot & radar
                pulse_dst = ((frame + 15) * 0.08) % (math.pi * 2)
                radar_dst_r = int(round((64.0 + 18.0 * math.sin(pulse_dst)) * self.scale))
                surface.draw_circle((int(round(dst_x)), int(round(node_y))), radar_dst_r, color=(*COLOR_ACCENT_GOLD, int(50 * a_data)), width=max(1, int(round(2.5 * self.scale))))
                self.draw_glow_circle(
                    center=(LOGICAL_DST_X, LOGICAL_NODE_Y), radius=48.0,
                    color=COLOR_ACCENT_GOLD, alpha=a_data, white_core=True,
                    target=surface
                )

                # Prominent node badges and sub-metrics
                self.draw_pill_centered(
                    surface=surface,
                    text="TRANSMITTER (TX)",
                    center_x=src_x,
                    center_y=node_y + 108.0 * self.scale,
                    font=self.font_tx_rx,
                    bg_color=COLOR_BG_CARD,
                    border_color=COLOR_CYAN_GLOW,
                    text_color=COLOR_CYAN_GLOW,
                    pad_x=24,
                    pad_y=10,
                    border_width=2.0,
                    alpha=a_data
                )
                self.font_tx_rx_sub.draw_to_canvas(
                    surface.canvas,
                    "100 Mbps · 5 GHz Carrier",
                    (src_x, node_y + 156.0 * self.scale),
                    color=(*COLOR_TEXT_DIM, int(255 * a_data)),
                    anchor="center",
                    alpha=a_data
                )

                self.draw_pill_centered(
                    surface=surface,
                    text="RECEIVER (RX)",
                    center_x=dst_x,
                    center_y=node_y + 108.0 * self.scale,
                    font=self.font_tx_rx,
                    bg_color=COLOR_BG_CARD,
                    border_color=COLOR_ACCENT_GOLD,
                    text_color=COLOR_ACCENT_GOLD,
                    pad_x=24,
                    pad_y=10,
                    border_width=2.0,
                    alpha=a_data
                )
                self.font_tx_rx_sub.draw_to_canvas(
                    surface.canvas,
                    "0.00% BER · Synchronized",
                    (dst_x, node_y + 156.0 * self.scale),
                    color=(*COLOR_TEXT_DIM, int(255 * a_data)),
                    anchor="center",
                    alpha=a_data
                )

            # ── DIALOGUE HUD 3 (INFORMATION THEORY) ──
            a_hud3 = fade(frame, T_A3_START + 60, 30, T_OUT - 30, 30)
            if a_hud3 > 0.001:
                text3 = "Information Theory defines how we quantify and transmit data, converting continuous signals into binary code."
                rev3 = typewriter(frame, T_A3_START + 60, len(text3), cps=26)
                self.ui.draw_dialogue_hud(
                    text=text3, speaker="NARRATOR", revealed_chars=rev3, frame=frame,
                    scale=self.scale, pos=None,
                    box_w=1400, name_w=250,
                    bg_color=(*COLOR_BG_SURFACE, 230),
                    border_color=(*COLOR_BORDER_HOT, 220),
                    name_bg_color=(*COLOR_BG_DARK, 255),
                    name_color=COLOR_CYAN_GLOW,
                    alpha=a_hud3
                )

        # ── CINEMATIC FADES ──
        # Fade in from black
        if frame < 30:
            a_fade_in = 1.0 - ease_out(frame / 30.0)
            surface.draw_rect(Rect(0, 0, self.pixel_w, self.pixel_h), color=(0, 0, 0, int(255 * a_fade_in)))

        # Fade out to black at the end
        if frame >= T_OUT:
            a_fade_out = ease_out((frame - T_OUT) / float(N_FRAMES - T_OUT))
            surface.draw_rect(Rect(0, 0, self.pixel_w, self.pixel_h), color=(0, 0, 0, int(255 * a_fade_out)))


if __name__ == "__main__":
    AppliedMathsScene.run()
