"""Gridnum All of Maths — Scene 8: Topology (Homeomorphism, Genus & Continuous Deformation)."""

import math
import os
import sys
import skia

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

from clients.gridnum._brand.palette import (
    COLOR_ACCENT_GOLD,
    COLOR_ALERT,
    COLOR_BG_CARD,
    COLOR_BG_DARK,
    COLOR_BG_SURFACE,
    COLOR_BORDER,
    COLOR_BORDER_HOT,
    COLOR_CYAN_GLOW,
    COLOR_NEON_BLUE,
    COLOR_TEXT_HERO,
    COLOR_VIOLET_DEPTH,
)
from clients.gridnum.videos.all_of_maths._common import (
    clamp01,
    draw_luminous_path,
    ease_io,
    ease_out,
    fade,
    frame_window,
    lerp,
    lerp_color,
    typewriter,
)
from engine import GameScene, Node, Rect, Surface
from engine.camera import Camera3D
from engine.environment import MathGridBackground
from engine.geometry.three_d import ParametricSurface3D, Sphere3D
from engine.typesetting import Formula
from engine.ui import UIRenderer





LOGICAL_W   = 1920
LOGICAL_H   = 1080
FPS         = 30
DURATION    = 80.0
N_FRAMES    = int(DURATION * FPS)

# -- Timings --
T_FADE_IN       = 0
T_A1_SHAPE_IN   = int(1.0 * FPS)
T_A1_TEXT_IN    = int(9.0 * FPS)
T_MORPH_START   = int(8.0 * FPS)
T_MORPH_END     = int(15.0 * FPS)
T_A1_CLEAR      = int(20.0 * FPS)

T_A2_TEXT_IN    = int(21.0 * FPS)
T_A2_CLEAR      = int(35.0 * FPS)

T_3D_IN         = int(36.0 * FPS)
T_3D_MORPH_ST   = int(39.0 * FPS)
T_3D_MORPH_END  = int(48.0 * FPS)
T_SHIFT_ST      = int(50.0 * FPS)
T_SHIFT_END     = int(52.0 * FPS)
T_TEXT_IN       = int(54.0 * FPS)
T_OUT           = N_FRAMES - 90

# -- Colors --
BG          = COLOR_BG_DARK
BG_GRID     = COLOR_BORDER
C_CYAN      = COLOR_CYAN_GLOW
C_MAGENTA   = COLOR_VIOLET_DEPTH
C_RED       = COLOR_ALERT


def _slice_polyline(pts, t):
    """Truncates a polyline proportionally by cumulative arc length for t in [0, 1]."""
    if t <= 0.0 or len(pts) < 2:
        return []
    if t >= 1.0:
        return pts
    segs = [math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1)]
    total = sum(segs)
    if total <= 1e-6:
        return pts
    target = total * t
    out = [pts[0]]
    acc = 0.0
    for i, seg in enumerate(segs):
        if acc + seg >= target:
            frac = (target - acc) / max(1e-6, seg)
            x = pts[i][0] + (pts[i + 1][0] - pts[i][0]) * frac
            y = pts[i][1] + (pts[i + 1][1] - pts[i][1]) * frac
            out.append((x, y))
            break
        acc += seg
        out.append(pts[i + 1])
    return out


class MWavyLoop2D(Node):
    def __init__(self, x=0, y=0, radius=200, stroke_width=4.0, opacity=255, **kwargs):
        super().__init__(x=x, y=y, opacity=opacity, **kwargs)
        self.radius = radius
        self.stroke_width = stroke_width
        self.progress = 1.0
        self.frame = 0
        self.t_morph = 0.0

    def draw(self, surface: Surface, camera=None) -> None:
        if not self.visible or self.opacity <= 0:
            return

        ep = ease_io(clamp01(self.progress))
        if ep <= 0:
            return

        lx, ly = float(self.x), float(self.y)
        sc = surface.get_width() / float(LOGICAL_W)
        r = float(self.radius)

        # Smooth L_p radial superellipse morphing between rounded-square (p=8) and circle (p=2)
        tm = clamp01(self.t_morph)
        p = 2.0 + 6.0 * (1.0 - tm)
        inv_p = -1.0 / p

        # Traveling harmonic wave perturbations illustrating continuous topological stretching
        wavy_amp = math.sin(tm * math.pi) * 26.0 * sc
        f = float(self.frame)

        n_pts = 420
        pts = []
        for i in range(n_pts):
            theta = (i / n_pts) * 2.0 * math.pi
            c = abs(math.cos(theta))
            s = abs(math.sin(theta))
            r_shape = (c**p + s**p) ** inv_p

            perturb = (
                math.sin(theta * 6.0 + f * 0.18) * wavy_amp +
                math.sin(theta * 3.0 - f * 0.12) * (wavy_amp * 0.35)
            )
            r_eff = r * r_shape + perturb
            px = lx + r_eff * math.cos(theta)
            py = ly + r_eff * math.sin(theta)
            pts.append((px, py))

        pts.append(pts[0])

        color = lerp_color(C_CYAN, C_MAGENTA, tm)
        alpha_f = max(0.0, min(1.0, float(self.opacity) / 255.0))
        sw = max(2.0, float(self.stroke_width))

        pts = _slice_polyline(pts, ep)
        if len(pts) < 2:
            return

        is_closed = False
        if ep >= 0.999:
            is_closed = True
            if math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) < 2.0:
                pts = pts[:-1]

        path = skia.Path()
        path.moveTo(float(pts[0][0]), float(pts[0][1]))
        for pt in pts[1:]:
            path.lineTo(float(pt[0]), float(pt[1]))
        if is_closed:
            path.close()

        draw_luminous_path(
            surface.canvas,
            path,
            color,
            base_width=sw / max(1e-6, sc),
            alpha=alpha_f,
            scale=sc,
        )


class TopologyScene(GameScene):
    def __init__(self, **kwargs):
        kwargs.setdefault('fps', FPS)
        kwargs.setdefault('bg_color', BG)
        super().__init__(**kwargs)
        self.scene_length = N_FRAMES

    def setup(self):
        self.add_sound("drone_mystery.wav", start_frame=0, gain_db=-2.0)
        self.add_sound("whoosh_1.wav", start_frame=T_A1_SHAPE_IN, gain_db=-1.0)
        self.add_sound("typing_data.wav", start_frame=T_A1_TEXT_IN, gain_db=0.0)
        self.add_sound("scifi_scanner.wav", start_frame=T_MORPH_START, gain_db=-1.0)
        self.add_sound("ding.wav", start_frame=T_A1_CLEAR, gain_db=0.0)
        self.add_sound("typing_data.wav", start_frame=T_A2_TEXT_IN, gain_db=0.0)
        self.add_sound("ding.wav", start_frame=T_A2_CLEAR, gain_db=0.0)
        self.add_sound("whoosh_1.wav", start_frame=T_3D_IN, gain_db=-1.0)
        self.add_sound("scifi_scanner.wav", start_frame=T_3D_MORPH_ST, gain_db=-1.0)
        self.add_sound("scifi_scanner.wav", start_frame=T_SHIFT_ST, gain_db=-1.0)
        self.add_sound("typing_data.wav", start_frame=T_TEXT_IN, gain_db=0.0)

        self.scene_length = N_FRAMES

        self.grid = MathGridBackground(
            width=self.pixel_w, height=self.pixel_h, bg_color=BG, line_color=BG_GRID,
            cell_size=60, major_every=4, minor_opacity=0.08, major_opacity=0.20,
            scale=self.scale, vignette=False, spotlight=False
        )

        self.ui = UIRenderer(self, use_gl=True)

        setup = r"\usepackage{amsmath}\usepackage{amssymb}\usepackage{xcolor}"
        self.f_title = Formula(
            r"\textbf{Topology}",
            font_size=72,
            color=COLOR_TEXT_HERO,
            setup=setup,
        )

        self.wavy_loop = MWavyLoop2D(
            x=self.pixel_cx,
            y=float(self.pixel_cy - 25.0 * self.scale),
            radius=250.0 * self.scale,
            stroke_width=max(2.0, 3.0 * self.scale)
        )

        

        self.cam3d = Camera3D(
            pos=(0, 220, -680),
            look_at=(0, 0, 0),
            fov=48.0,
            screen_w=self.pixel_w,
            screen_h=self.pixel_h
        )

        self.current_3d_morph_t = 0.0

        self.surface3d = ParametricSurface3D(
            func=self.mug_torus_parametric,
            u_div=64,
            v_div=44,
            color=COLOR_NEON_BLUE,
            edge_color=COLOR_CYAN_GLOW,
            stroke_width=max(2.2, 2.8 * self.scale),
            grid_width=max(2.2, 2.8 * self.scale),
            grid_alpha=255,
            edge_alpha=255,
            show_wireframe=True,
            cam=self.cam3d,
            pos3d=[0, 0, 0]
        )

        self.sphere3d = Sphere3D(
            radius=140,
            lat_div=20,
            lon_div=28,
            color=COLOR_NEON_BLUE,
            edge_color=COLOR_CYAN_GLOW,
            stroke_width=max(2.2, 2.8 * self.scale),
            grid_width=max(2.2, 2.8 * self.scale),
            grid_alpha=255,
            edge_alpha=255,
            show_wireframe=True,
            cam=self.cam3d,
            pos3d=[-280, 10, 0]
        )

        self.f_holes_torus = Formula(
            r'"No of holes: 1"',
            font_size=52,
            color=COLOR_TEXT_HERO
        )
        self.f_holes_sphere = Formula(
            r'"No of holes: 0"',
            font_size=52,
            color=COLOR_TEXT_HERO
        )

    def mug_torus_parametric(self, u_norm, v_norm):
        u = u_norm * 2.0 * math.pi
        v = v_norm * 2.0 * math.pi
        t = self.current_3d_morph_t

        R_t = 120.0
        r_t = 42.0

        xt = (R_t + r_t * math.cos(v)) * math.cos(u)
        yt = (R_t + r_t * math.cos(v)) * math.sin(u)
        zt = r_t * math.sin(v)

        if t >= 1.0:
            return (xt, yt, zt)

        et = t * t * (3.0 - 2.0 * t)
        u_c = u if u <= math.pi else u - 2.0 * math.pi

        # Heroic, realistic diner coffee mug proportions
        x_cup = -35.0
        R_out = 72.0
        R_in = 56.0
        H_half = 78.0
        cavity = 126.0 * (1.0 - et)

        u_h = 0.30 * math.pi
        y_att = 48.0
        x_wall = x_cup + R_out
        x_apex = 98.0

        # Ergonomic ceramic C-arch handle entering cylinder perpendicularly
        s_h = max(-1.0, min(1.0, u_c / u_h))
        xh_c = x_wall + (x_apex - x_wall) * math.cos(s_h * 0.5 * math.pi)
        yh_c = y_att * (1.5 * s_h - 0.5 * s_h**3)

        dx_ds = -(x_apex - x_wall) * 0.5 * math.pi * math.sin(s_h * 0.5 * math.pi)
        dy_ds = y_att * (1.5 - 1.5 * s_h * s_h)
        L_h = math.hypot(dx_ds, dy_ds)
        nx_h = -dy_ds / L_h if L_h > 1e-5 else 0.0
        ny_h = dx_ds / L_h if L_h > 1e-5 else (1.0 if s_h >= 0 else -1.0)

        r_h_plane = lerp(11.5, 14.5, abs(s_h))
        r_h_z = lerp(10.0, 12.5, abs(s_h))

        xh = xh_c + r_h_plane * math.cos(v) * nx_h
        yh = yh_c + r_h_plane * math.cos(v) * ny_h
        zh = r_h_z * math.sin(v)

        # Cup cylinder with rounded bevel rim and hollow interior cavity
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

        if abs(u_c) <= u_h:
            xm, ym, zm = xh, yh, zh
        else:
            xm, ym, zm = xc_cup, yc_cup, zc_cup

        x = lerp(xm, xt, et)
        y = lerp(ym, yt, et)
        z = lerp(zm, zt, et)
        return (x, y, z)

    def _sync_frame_state(self, frame):
        self._synced_frame = frame
        if frame < T_3D_MORPH_ST:
            target_t = 0.0
        elif frame > T_3D_MORPH_END:
            target_t = 1.0
        else:
            target_t = ease_io(frame_window(frame, T_3D_MORPH_ST, T_3D_MORPH_END - T_3D_MORPH_ST))

        if abs(self.current_3d_morph_t - target_t) > 0.005:
            self.current_3d_morph_t = target_t
            self.surface3d._rebuild()

        if frame >= T_3D_IN:
            rot_y = 20.0 + (frame - T_3D_IN) * 1.5
            self.surface3d.set_rotation(
                rx=26 + 6 * math.sin(frame * 0.03),
                ry=rot_y,
                rz=4 * math.cos(frame * 0.02)
            )
            self.sphere3d.set_rotation(
                rx=25 + 8 * math.sin(frame * 0.03),
                ry=rot_y,
                rz=0
            )

        if frame >= T_SHIFT_ST:
            t_shift = ease_io(frame_window(frame, T_SHIFT_ST, T_SHIFT_END - T_SHIFT_ST))
            self.surface3d.pos3d[0] = lerp(0, 280, t_shift)
            self.surface3d.pos3d[1] = lerp(0, 10, t_shift)
        else:
            self.surface3d.pos3d[0] = 0
            self.surface3d.pos3d[1] = 0

    def update(self, frame):
        self._sync_frame_state(frame)

    def draw(self, frame):
        if getattr(self, "_synced_frame", None) != frame:
            self._sync_frame_state(frame)

        self.screen.fill(BG)
        self.grid.draw(self.screen, frame)

        t_title = ease_out(frame_window(frame, T_FADE_IN, 30))
        if frame < T_OUT and t_title > 0:
            self.f_title.x = int(self.CX - self.f_title.get_width() // 2)
            self.f_title.y = 65
            self.f_title.opacity = int(255 * t_title)
            self.f_title.write(self.screen, frame, T_FADE_IN, 45)

        if frame < T_A2_CLEAR:
            a_anim1 = fade(frame, T_FADE_IN, 30, T_A2_CLEAR - 30, 30)
            if a_anim1 > 0:
                self._draw_anim1(frame, a_anim1)

        if T_3D_IN <= frame < T_OUT:
            self._draw_anim3(frame)

        self._draw_dialogues(frame)

    def _draw_anim1(self, frame, alpha):
        t_draw = ease_out(frame_window(frame, T_A1_SHAPE_IN, 60))
        t_morph_1 = ease_io(frame_window(frame, T_MORPH_START, T_MORPH_END - T_MORPH_START))
        t_morph_2 = ease_io(frame_window(frame, 480, 570 - 480))
        t_morph = t_morph_1 - t_morph_2
        
        self.wavy_loop.x = self.pixel_cx
        self.wavy_loop.y = float(self.pixel_cy - 25.0 * self.scale)
        self.wavy_loop.radius = 250.0 * self.scale
        self.wavy_loop.stroke_width = max(2.0, 3.0 * self.scale)
        self.wavy_loop.progress = t_draw
        self.wavy_loop.opacity = int(255 * alpha)
        self.wavy_loop.t_morph = t_morph
        self.wavy_loop.frame = frame
        self.wavy_loop.draw(self.screen)

    def _draw_anim3(self, frame):
        # Cup/Torus appears at T_3D_IN with 100% opacity and full brightness from frame 1
        self.surface3d.opacity = 255
        self.surface3d.draw(self.screen)

        # Sphere appears at T_SHIFT_END with 100% opacity and full brightness immediately
        if frame >= T_SHIFT_END:
            self.sphere3d.opacity = 255
            self.sphere3d.draw(self.screen)

        # Text formulas appear at T_TEXT_IN and remain at full brightness until T_OUT
        if frame >= T_TEXT_IN:
            self.f_holes_torus.opacity = 255
            self.f_holes_sphere.opacity = 255

            p_torus = self.cam3d.project(self.surface3d.pos3d[0], self.surface3d.pos3d[1], self.surface3d.pos3d[2])
            if p_torus:
                sx, _, _ = p_torus
                self.f_holes_torus.x = int(sx / self.scale - self.f_holes_torus.get_width() // 2)
            self.f_holes_torus.y = int(self.H / 2 + 305)
            self.f_holes_torus.write(self.screen, frame, T_TEXT_IN, 45)

            p_sphere = self.cam3d.project(self.sphere3d.pos3d[0], self.sphere3d.pos3d[1], self.sphere3d.pos3d[2])
            if p_sphere:
                sx, _, _ = p_sphere
                self.f_holes_sphere.x = int(sx / self.scale - self.f_holes_sphere.get_width() // 2)
            self.f_holes_sphere.y = int(self.H / 2 + 305)
            self.f_holes_sphere.write(self.screen, frame, T_TEXT_IN, 45)

    def _draw_dialogues(self, frame):
        # --- HUD OVERLAYS ---
        a_hud1 = fade(frame, T_A1_TEXT_IN, 30, T_A1_CLEAR - 30, 30)

        if a_hud1 > 0:
            text1 = "Topology is the study of spatial properties that stay the same even when you stretch or bend an object."
            rev = typewriter(frame, T_A1_TEXT_IN, len(text1), cps=40, fps=FPS)
            self.ui.draw_dialogue_hud(
                text=text1, speaker="NARRATOR", revealed_chars=rev, frame=frame,
                scale=self.scale, pos=None,
                box_w=1400, name_w=250,
                bg_color=(*COLOR_BG_SURFACE, 230),
                border_color=(*COLOR_BORDER_HOT, 220),
                name_bg_color=(*COLOR_BG_DARK, 255),
                name_color=COLOR_CYAN_GLOW,
                alpha=a_hud1
            )

        # Anim 2 Rules Overlay
        if T_A1_CLEAR <= frame < T_A2_CLEAR:
            a_overlay = fade(frame, T_A1_CLEAR, 30, T_A2_CLEAR - 30, 30)
            if a_overlay > 0:
                self.screen.draw_rect(Rect(0, 0, self.pixel_w, self.pixel_h), color=(0, 0, 0), alpha=210 * a_overlay / 255.0)

                # Rule 1
                self.ui.draw_dynamic_box(
                    text="Rule 1: You cannot tear the structure apart.",
                    frame=frame,
                    start_frame=T_A1_CLEAR + 30,
                    end_frame=T_A2_CLEAR - 30,
                    pos=(int(self.CX - 450), 320),
                    box_w=900, box_h=200,
                    pad_x=35, pad_y=20,
                    font_name="Inter_24pt-Bold.ttf",
                    font_size=46,
                    scale=self.scale,
                    color=COLOR_ACCENT_GOLD,
                    bg_color=COLOR_BG_CARD,
                    anim_sec=1.0,
                    slide_direction="up",
                    word_wrap=True,
                    line_spacing_factor=6
                )

                # Rule 2
                self.ui.draw_dynamic_box(
                    text="Rule 2: You cannot glue new parts together.",
                    frame=frame,
                    start_frame=T_A1_CLEAR + 90,
                    end_frame=T_A2_CLEAR - 30,
                    pos=(int(self.CX - 450), 580),
                    box_w=900, box_h=200,
                    pad_x=35, pad_y=20,
                    font_name="Inter_24pt-Bold.ttf",
                    font_size=46,
                    scale=self.scale,
                    color=COLOR_ACCENT_GOLD,
                    bg_color=COLOR_BG_CARD,
                    anim_sec=1.0,
                    slide_direction="up",
                    word_wrap=True,
                    line_spacing_factor=6
                )


if __name__ == "__main__":
    TopologyScene.run()
