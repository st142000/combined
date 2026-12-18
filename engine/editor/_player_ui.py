"""Vector transport icons, floating chrome bar, tooltips, and studio overlays for VideoPlayer."""

import math
import time
from typing import Dict, List, Optional, Tuple
import skia

from engine.core.rect import Rect
from engine.core.surface import Surface as Surface

__all__ = ["_PlayerUIMixin"]


class _PlayerUIMixin:
    """Mixin rendering VideoPlayer chrome, vector icons, pulses, and studio guides."""

    def draw_icon_play(self, surf, cx, cy, size=12, col=(230, 240, 255)):
        """Draws triangular play icon centered at (cx, cy)."""
        pts = [(cx - size * 0.45, cy - size * 0.6), (cx + size * 0.65, cy), (cx - size * 0.45, cy + size * 0.6)]
        surf.draw_polygon(pts, color=col)

    def draw_icon_pause(self, surf, cx, cy, size=12, col=(230, 240, 255)):
        """Draws dual vertical pause bars centered at (cx, cy)."""
        w, h = max(2.0, float(size * 0.3)), float(size * 1.1)
        gap = max(2.0, float(size * 0.25))
        surf.draw_rect((cx - gap - w, cy - h * 0.5, w, h), color=col, radius=1.0)
        surf.draw_rect((cx + gap, cy - h * 0.5, w, h), color=col, radius=1.0)

    def draw_icon_replay(self, surf, cx, cy, size=11, col=(230, 240, 255)):
        """Draws curved replay arrow icon centered at (cx, cy)."""
        r = int(size * 0.65)
        surf.draw_arc(Rect(cx - r, cy - r, r * 2, r * 2), color=col, start_angle=0.6, stop_angle=2.0 * math.pi - 0.2, width=2)
        ax, ay = cx - r + 1, cy - 2
        surf.draw_polygon([(ax - 3, ay + 4), (ax + 3, ay), (ax + 4, ay + 5)], color=col)

    def draw_icon_step_back(self, surf, cx, cy, size=11, col=(230, 240, 255)):
        """Draws step-backward icon centered at (cx, cy)."""
        s = size * 0.55
        surf.draw_line((cx - s - 1, cy - s), (cx - s - 1, cy + s), color=col, width=2)
        surf.draw_polygon([(cx + s, cy - s), (cx - s + 1, cy), (cx + s, cy + s)], color=col)

    def draw_icon_step_fwd(self, surf, cx, cy, size=11, col=(230, 240, 255)):
        """Draws step-forward icon centered at (cx, cy)."""
        s = size * 0.55
        surf.draw_polygon([(cx - s, cy - s), (cx + s - 1, cy), (cx - s, cy + s)], color=col)
        surf.draw_line((cx + s + 1, cy - s), (cx + s + 1, cy + s), color=col, width=2)

    def draw_icon_volume(self, surf, cx, cy, size=11, col=(230, 240, 255), muted=False):
        """Draws speaker icon with active soundwaves or red mute cross."""
        s = size * 0.5
        pts = [
            (cx - s, cy - s * 0.45), (cx - s * 0.35, cy - s * 0.45), (cx + s * 0.3, cy - s),
            (cx + s * 0.3, cy + s), (cx - s * 0.35, cy + s * 0.45), (cx - s, cy + s * 0.45),
        ]
        surf.draw_polygon(pts, color=col)
        if muted:
            surf.draw_line((cx + s * 0.5, cy - s * 0.6), (cx + s * 1.3, cy + s * 0.6), color=(255, 80, 80), width=2)
            surf.draw_line((cx + s * 1.3, cy - s * 0.6), (cx + s * 0.5, cy + s * 0.6), color=(255, 80, 80), width=2)
        else:
            arc_r = int(s * 0.8)
            surf.draw_arc((cx + s * 0.1, cy - arc_r, arc_r * 2, arc_r * 2), color=col, start_angle=-0.7, stop_angle=0.7, width=2)

    def draw_icon_fullscreen(self, surf, cx, cy, size=11, col=(230, 240, 255)):
        """Draws four-corner fullscreen bracket icon."""
        s = int(size * 0.55)
        d = max(3, s - 3)
        for sx_d, sy_d in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            surf.draw_lines(
                [(cx + sx_d * s, cy + sy_d * (s - d)), (cx + sx_d * s, cy + sy_d * s), (cx + sx_d * (s - d), cy + sy_d * s)],
                color=col, closed=False, width=2,
            )

    def draw_icon_loop(self, surf, cx, cy, size=11, col=(230, 240, 255)):
        """Draws endless loop cycle arrow icon centered at (cx, cy)."""
        w, h = max(4, int(size * 0.65)), max(3, int(size * 0.42))
        surf.draw_lines([(cx - w, cy + 1), (cx - w, cy - h + 2), (cx - w + 2, cy - h), (cx + w - 1, cy - h)], color=col, closed=False, width=2)
        surf.draw_polygon([(cx + w + 3, cy - h), (cx + w - 2, cy - h - 3), (cx + w - 2, cy - h + 3)], color=col)
        surf.draw_lines([(cx + w, cy - 1), (cx + w, cy + h - 2), (cx + w - 2, cy + h), (cx - w + 1, cy + h)], color=col, closed=False, width=2)
        surf.draw_polygon([(cx - w - 3, cy + h), (cx - w + 2, cy + h - 3), (cx - w + 2, cy + h + 3)], color=col)

    @staticmethod
    def _merge_spans(indices) -> List[Tuple[int, int]]:
        """Merges sorted or unsorted integer frame indices into contiguous [start, end] spans."""
        if not indices:
            return []
        s_idx = sorted(indices)
        spans, start, prev = [], s_idx[0], s_idx[0]
        for x in s_idx[1:]:
            if x == prev + 1:
                prev = x
            else:
                spans.append((start, prev))
                start = prev = x
        spans.append((start, prev))
        return spans

    def _draw_chrome_span_bar(self, chrome_surf: Surface, keys, color, track_x0: int, track_w: int, track_y: int, buf_h: int) -> None:
        """Draws merged cached frame spans onto the scrubber track background."""
        for s_start, s_end in self._merge_spans(keys):
            if s_start < self.total_frames:
                bx0 = track_x0 + int((s_start / float(self.total_frames)) * track_w)
                bx1 = track_x0 + int((min(self.total_frames, s_end + 1) / float(self.total_frames)) * track_w)
                chrome_surf.draw_rect((bx0, track_y - buf_h * 0.5, max(2, bx1 - bx0), buf_h), color)

    def _draw_chrome_btn(
        self, chrome_surf: Surface, buttons: Dict[str, Rect], win_h: int,
        mx: int, my: int, name: str, btn_rect: Rect,
    ) -> Tuple[Rect, bool]:
        """Draws hover chrome background for button `name` using precomputed local/global geometry."""
        ct = win_h - self.chrome_h
        local_r = Rect(float(btn_rect.x), float(btn_rect.y - ct), float(btn_rect.w), float(btn_rect.h))
        hov = local_r.collidepoint(mx, my)
        if hov:
            chrome_surf.draw_rect(local_r, (36, 48, 70, 200), radius=6)
            chrome_surf.draw_rect(local_r, (0, 200, 255, 120), width=1, radius=6)
        buttons[name] = btn_rect
        return local_r, hov

    def _compute_chrome_buttons(self, win_w: int, win_h: int) -> Tuple[Dict[str, Rect], bool, int]:
        """Computes responsive transport and control bar hitboxes for wide or narrow viewports."""
        ct, by, bh = win_h - self.chrome_h, 44.0, 26.0
        y0 = int(round(ct + by - bh * 0.5))
        compact = win_w < 680
        if compact:
            buttons = {
                "play": Rect(14, y0, 28, bh), "replay": Rect(46, y0, 26, bh),
                "step_back": Rect(76, y0, 26, bh), "step_fwd": Rect(106, y0, 26, bh),
                "volume": Rect(136, y0, 26, bh), "fullscreen": Rect(win_w - 40, y0, 28, bh),
                "loop": Rect(win_w - 74, y0, 28, bh), "speed": Rect(win_w - 124, y0, 44, bh),
                "proxy": Rect(win_w - 178, y0, 48, bh),
            }
            left_text_x = 170
        else:
            buttons = {
                "play": Rect(20, y0, 32, bh), "replay": Rect(58, y0, 28, bh),
                "step_back": Rect(90, y0, 28, bh), "step_fwd": Rect(122, y0, 28, bh),
                "volume": Rect(154, y0, 28, bh), "fullscreen": Rect(win_w - 48, y0, 30, bh),
                "loop": Rect(win_w - 124, y0, 68, bh), "speed": Rect(win_w - 186, y0, 54, bh),
                "proxy": Rect(win_w - 252, y0, 58, bh),
            }
            left_text_x = 192
        return buttons, compact, left_text_x

    def _draw_chrome_timeline(self, chrome_surf: Surface, win_h: int, track_x0: int, track_w: int, track_y: int) -> None:
        """Renders cache spans, progress bar, and interactive playhead thumb."""
        track_rect = Rect(track_x0, track_y - 8, track_w, 16)
        hov_track = track_rect.collidepoint(self.mouse_pos[0], self.mouse_pos[1] - (win_h - self.chrome_h))
        track_h = 6 if (hov_track or self.is_scrubbing) else 4
        chrome_surf.draw_rect((track_x0, track_y - track_h * 0.5, track_w, track_h), (45, 54, 74), radius=track_h * 0.5)

        if hasattr(self, "_disk_cache") and self._disk_cache.cached_indices:
            with self._disk_cache._lock:
                disk_keys = list(self._disk_cache.cached_indices)
            self._draw_chrome_span_bar(chrome_surf, disk_keys, (80, 130, 220, 180), track_x0, track_w, track_y, max(2, track_h - 2))
        if self._display_cache or self._frame_cache:
            ram_keys = set(self._display_cache.keys()) | set(self._frame_cache.keys())
            self._draw_chrome_span_bar(chrome_surf, ram_keys, (0, 220, 255, 190), track_x0, track_w, track_y, max(2, track_h - 2))

        fill_w = int(track_w * (self.current_frame / max(1, self.total_frames - 1)))
        if fill_w > 0:
            chrome_surf.draw_rect((track_x0, track_y - track_h * 0.5, fill_w, track_h), (255, 64, 129) if self.is_scrubbing else (0, 229, 255), radius=track_h * 0.5)
        thumb_x, thumb_r = track_x0 + fill_w, 8 if (hov_track or self.is_scrubbing) else 6
        if hov_track or self.is_scrubbing:
            chrome_surf.draw_circle((thumb_x, track_y), thumb_r + 4, (0, 229, 255, 90))
        chrome_surf.draw_circle((thumb_x, track_y), thumb_r, (255, 255, 255))

    def _draw_left_controls(
        self, chrome_surf: Surface, buttons: Dict[str, Rect], win_h: int,
        mx: int, my: int, left_text_x: int, max_text_x: int,
    ) -> None:
        """Draws play/pause, step, volume buttons, timecode, and cache telemetry HUD without overlap."""
        by = 44.0
        b_play, h_play = self._draw_chrome_btn(chrome_surf, buttons, win_h, mx, my, "play", buttons["play"])
        col_p = (0, 240, 255) if h_play else (235, 245, 255)
        (self.draw_icon_play if self.paused else self.draw_icon_pause)(chrome_surf, b_play.centerx + (1 if self.paused else 0), b_play.centery, size=13 if self.paused else 12, col=col_p)

        b_rep, h_rep = self._draw_chrome_btn(chrome_surf, buttons, win_h, mx, my, "replay", buttons["replay"])
        self.draw_icon_replay(chrome_surf, b_rep.centerx, b_rep.centery, size=12, col=(0, 240, 255) if h_rep else (210, 225, 240))
        b_sb, h_sb = self._draw_chrome_btn(chrome_surf, buttons, win_h, mx, my, "step_back", buttons["step_back"])
        self.draw_icon_step_back(chrome_surf, b_sb.centerx, b_sb.centery, size=12, col=(0, 240, 255) if h_sb else (210, 225, 240))
        b_sf, h_sf = self._draw_chrome_btn(chrome_surf, buttons, win_h, mx, my, "step_fwd", buttons["step_fwd"])
        self.draw_icon_step_fwd(chrome_surf, b_sf.centerx, b_sf.centery, size=12, col=(0, 240, 255) if h_sf else (210, 225, 240))
        b_vol, h_vol = self._draw_chrome_btn(chrome_surf, buttons, win_h, mx, my, "volume", buttons["volume"])
        v_col = (255, 100, 100) if self.muted else ((0, 240, 255) if h_vol else (210, 225, 240))
        self.draw_icon_volume(chrome_surf, b_vol.centerx - 1, b_vol.centery, size=12, col=v_col, muted=self.muted)

        x_cur = float(left_text_x)
        t_str = f"{self.fmt_time(self.current_frame)} / {self.fmt_time(self.total_frames)}"
        tw, _ = self.font_time.measure(t_str)
        if x_cur + tw > max_text_x:
            t_str = f"{self.fmt_time(self.current_frame).split('.')[0]}/{self.fmt_time(self.total_frames).split('.')[0]}"
            tw, _ = self.font_time.measure(t_str)
        if x_cur + tw <= max_text_x:
            self.font_time.draw_to_canvas(chrome_surf.canvas, t_str, (x_cur, by), color=(230, 240, 255), anchor="midleft")
            x_cur += tw + 10.0

        f_str = f"[F{self.current_frame}/{self.total_frames}]"
        fw, _ = self.font_ui.measure(f_str)
        if x_cur + fw <= max_text_x:
            self.font_ui.draw_to_canvas(chrome_surf.canvas, f_str, (x_cur, by), color=(130, 150, 180), anchor="midleft")
            x_cur += fw + 16.0

        ram_cnt = len(self._frame_cache)
        disk_cnt = len(self._disk_cache.cached_indices) if hasattr(self, "_disk_cache") else 0
        approx_mb = int(ram_cnt * (self.scene_w * self.scene_h * 4 * (self.proxy_scale ** 2)) / (1024 ** 2))
        hud_str = f"RAM: {approx_mb}MB ({ram_cnt}F)" + (f" • SSD: {disk_cnt}F" if disk_cnt > 0 else "")
        hw, _ = self.font_ui.measure(hud_str)
        if x_cur + hw <= max_text_x:
            self.font_ui.draw_to_canvas(chrome_surf.canvas, hud_str, (x_cur, by), color=(0, 215, 240), anchor="midleft")

    def _draw_right_controls(
        self, chrome_surf: Surface, buttons: Dict[str, Rect], win_h: int,
        mx: int, my: int, compact: bool,
    ) -> None:
        """Draws fullscreen, loop, speed, and proxy scale toggle pills."""
        b_fs, h_fs = self._draw_chrome_btn(chrome_surf, buttons, win_h, mx, my, "fullscreen", buttons["fullscreen"])
        self.draw_icon_fullscreen(chrome_surf, b_fs.centerx, b_fs.centery, size=12, col=(0, 240, 255) if h_fs else (210, 225, 240))

        b_loop, h_loop = self._draw_chrome_btn(chrome_surf, buttons, win_h, mx, my, "loop", buttons["loop"])
        loop_col = (0, 229, 255) if (self.loop or h_loop) else (140, 155, 180)
        if self.loop:
            chrome_surf.draw_rect(b_loop, (0, 200, 255, 35), radius=6)
            chrome_surf.draw_rect(b_loop, (0, 220, 255, 160), width=1, radius=6)
        if compact:
            self.draw_icon_loop(chrome_surf, b_loop.centerx, b_loop.centery, size=11, col=loop_col)
        else:
            l_w, _ = self.font_bold.measure("Loop")
            start_x = b_loop.centerx - (14 + 6 + int(l_w)) * 0.5
            self.draw_icon_loop(chrome_surf, start_x + 7, b_loop.centery, size=11, col=loop_col)
            self.font_bold.draw_to_canvas(chrome_surf.canvas, "Loop", (float(start_x + 20), float(b_loop.centery)), color=loop_col, anchor="midleft")

        b_spd, h_spd = self._draw_chrome_btn(chrome_surf, buttons, win_h, mx, my, "speed", buttons["speed"])
        spd_str = f"{self.playback_speed:.2f}".rstrip("0").rstrip(".") + "x"
        self.font_bold.draw_to_canvas(chrome_surf.canvas, spd_str, (float(b_spd.centerx), float(b_spd.centery)), color=(0, 240, 255) if h_spd else (210, 225, 240), anchor="center")

        b_pxy, h_pxy = self._draw_chrome_btn(chrome_surf, buttons, win_h, mx, my, "proxy", buttons["proxy"])
        pxy_col = (0, 240, 255) if h_pxy else ((0, 229, 255) if self.proxy_scale == 1.0 else (255, 190, 60))
        if self.proxy_scale < 1.0 or h_pxy:
            chrome_surf.draw_rect(b_pxy, (255, 180, 0, 30) if self.proxy_scale < 1.0 else (0, 200, 255, 30), radius=6)
            chrome_surf.draw_rect(b_pxy, pxy_col, width=1, radius=6)
        pxy_txt = f"{int(self.proxy_scale * 100)}%" if self.proxy_scale < 1.0 else "100%"
        self.font_bold.draw_to_canvas(chrome_surf.canvas, pxy_txt, (float(b_pxy.centerx), float(b_pxy.centery)), color=pxy_col, anchor="center")

    def render_chrome(self, win_w: int, win_h: int) -> Tuple[Surface, Dict[str, Rect], Tuple[int, int, int]]:
        """Renders the floating control bar and returns hitboxes for interactivity."""
        pad_x, track_y = 22, 15
        track_x0, track_w = pad_x, max(40, win_w - pad_x * 2)
        ct = win_h - self.chrome_h
        buttons, compact, left_text_x = self._compute_chrome_buttons(win_w, win_h)
        if self.chrome_alpha <= 2.0:
            empty_c = getattr(self, "_cached_empty_chrome", None)
            if empty_c is None or empty_c.get_size() != (win_w, self.chrome_h):
                self._cached_empty_chrome = Surface(win_w, self.chrome_h, transparent=True)
            return self._cached_empty_chrome, buttons, (track_x0, track_w, track_y)

        chrome_surf = Surface(win_w, self.chrome_h, transparent=False)
        chrome_surf.clear((10, 14, 22))
        chrome_surf.draw_line((0, 0), (win_w, 0), (40, 56, 85), width=1)
        self._draw_chrome_timeline(chrome_surf, win_h, track_x0, track_w, track_y)
        mx, my = self.mouse_pos[0], self.mouse_pos[1] - ct
        max_text_x = int(buttons["proxy"].x) - 10
        self._draw_left_controls(chrome_surf, buttons, win_h, mx, my, left_text_x, max_text_x)
        self._draw_right_controls(chrome_surf, buttons, win_h, mx, my, compact)
        return chrome_surf, buttons, (track_x0, track_w, track_y)

    def draw_hover_tooltip(self, win_w: int, win_h: int, track_x0: int, track_w: int, track_y: int, target_surf: Optional[Surface] = None):
        """Draws a floating timestamp tooltip above the scrubber track cursor."""
        mx, my = self.mouse_pos
        chrome_top = win_h - self.chrome_h
        if not (track_x0 <= mx <= track_x0 + track_w and chrome_top <= my <= chrome_top + 32):
            return
        ratio = max(0.0, min(1.0, (mx - track_x0) / float(track_w)))
        f_hover = int(round(ratio * (self.total_frames - 1)))
        t_str = f"{self.fmt_time(f_hover)}  (F{f_hover})"
        tw, th = self.font_tooltip.measure(t_str)
        pw, ph = int(math.ceil(tw)) + 16, int(math.ceil(th)) + 8
        px, py = max(10.0, min(win_w - pw - 10.0, mx - pw * 0.5)), chrome_top + track_y - ph - 12
        surf = target_surf or self.window
        surf.draw_rect((px, py, pw, ph), (12, 16, 26, 235), radius=6)
        surf.draw_rect((px, py, pw, ph), (0, 229, 255, 180), width=1, radius=6)
        if hasattr(self.font_tooltip, "draw_to_canvas"):
            self.font_tooltip.draw_to_canvas(surf.canvas, t_str, (float(px + 8), float(py + ph * 0.5)), color=(240, 250, 255), anchor="midleft")
        elif hasattr(surf, "draw_text"):
            surf.draw_text(t_str, (px + 8, py + ph * 0.5), font=self.font_tooltip, color=(240, 250, 255), anchor="midleft")

    def draw_center_pulse(self, win_w: int, win_h: int, target_surf: Optional[Surface] = None):
        """Draws center play/pause animated pulse indicator."""
        if not self.pulse_type:
            return
        dt = time.time() - self.pulse_start_time
        if dt > 0.35:
            self.pulse_type = None
            return
        prog = dt / 0.35
        alpha, size = int(220 * (1.0 - prog)), int(64 + 20 * prog)
        cx, cy = win_w * 0.5, win_h * 0.5
        surf = target_surf or self.window
        surf.draw_circle((cx, cy), size, (12, 16, 26, int(alpha * 0.75)))
        surf.draw_circle((cx, cy), size, (0, 229, 255, int(alpha * 0.9)), width=2)
        icon_col = (255, 255, 255, alpha)
        if self.pulse_type == "PLAY":
            self.draw_icon_play(surf, cx + 2, cy, size=24, col=icon_col)
        elif self.pulse_type in ("RELOAD", "BUFFER"):
            self.draw_icon_replay(surf, cx, cy, size=24, col=icon_col)
        else:
            self.draw_icon_pause(surf, cx, cy, size=24, col=icon_col)

    def _draw_safe_zone_guides(self, canvas: skia.Canvas, draw_x: float, draw_y: float, draw_w: float, draw_h: float) -> None:
        """Draws vertical Shorts HUD safe zones or 16:9 TV title/action safe boxes."""
        if self.scene_h > self.scene_w:
            top_h, bot_h = (140.0 / 1920.0) * draw_h, (360.0 / 1920.0) * draw_h
            rail_w, rail_y0 = (150.0 / 1080.0) * draw_w, draw_y + (900.0 / 1920.0) * draw_h
            rail_h = min((720.0 / 1920.0) * draw_h, max(0.0, (draw_y + draw_h - bot_h) - rail_y0))
            canvas.drawRect(skia.Rect.MakeXYWH(draw_x, draw_y, draw_w, top_h), skia.Paint(Color=skia.ColorSetARGB(70, 255, 60, 60), Style=skia.Paint.kFill_Style))
            canvas.drawRect(skia.Rect.MakeXYWH(draw_x + draw_w - rail_w, rail_y0, rail_w, rail_h), skia.Paint(Color=skia.ColorSetARGB(70, 255, 140, 40), Style=skia.Paint.kFill_Style))
            canvas.drawRect(skia.Rect.MakeXYWH(draw_x, draw_y + draw_h - bot_h, draw_w, bot_h), skia.Paint(Color=skia.ColorSetARGB(80, 255, 60, 60), Style=skia.Paint.kFill_Style))
            safe = skia.Rect.MakeXYWH(draw_x + (80.0 / 1080.0) * draw_w, draw_y + top_h + 10, draw_w - (80.0 / 1080.0) * draw_w - rail_w - 10, draw_h - top_h - bot_h - 20)
            canvas.drawRect(safe, skia.Paint(Color=skia.ColorSetARGB(180, 0, 255, 160), Style=skia.Paint.kStroke_Style, StrokeWidth=1.5, AntiAlias=True))
        else:
            canvas.drawRect(skia.Rect.MakeXYWH(draw_x + draw_w * 0.05, draw_y + draw_h * 0.05, draw_w * 0.90, draw_h * 0.90), skia.Paint(Color=skia.ColorSetARGB(130, 0, 200, 255), Style=skia.Paint.kStroke_Style, StrokeWidth=1.2, AntiAlias=True))
            canvas.drawRect(skia.Rect.MakeXYWH(draw_x + draw_w * 0.10, draw_y + draw_h * 0.10, draw_w * 0.80, draw_h * 0.80), skia.Paint(Color=skia.ColorSetARGB(90, 255, 180, 40), Style=skia.Paint.kStroke_Style, StrokeWidth=1.0, AntiAlias=True))

    def draw_studio_overlays(self, win_w: int, win_h: int, draw_x: float, draw_y: float, draw_w: float, draw_h: float, target_surf: Optional[Surface] = None):
        """Renders rule-of-thirds grid, safe zone guides, and top-left timecode HUD."""
        del win_w, win_h
        surf = target_surf or self.window
        if not hasattr(surf, "canvas"):
            return
        canvas = surf.canvas
        if self.show_grid:
            gp = skia.Paint(Color=skia.ColorSetARGB(65, 0, 220, 255), Style=skia.Paint.kStroke_Style, StrokeWidth=1.0, AntiAlias=True)
            for frac in (1.0 / 3.0, 2.0 / 3.0):
                canvas.drawLine(draw_x + draw_w * frac, draw_y, draw_x + draw_w * frac, draw_y + draw_h, gp)
                canvas.drawLine(draw_x, draw_y + draw_h * frac, draw_x + draw_w, draw_y + draw_h * frac, gp)
            cx, cy = draw_x + draw_w * 0.5, draw_y + draw_h * 0.5
            cp = skia.Paint(Color=skia.ColorSetARGB(130, 0, 220, 255), Style=skia.Paint.kStroke_Style, StrokeWidth=1.5, AntiAlias=True)
            canvas.drawLine(cx - 16, cy, cx + 16, cy, cp)
            canvas.drawLine(cx, cy - 16, cx, cy + 16, cp)
        if self.show_safe_zones:
            self._draw_safe_zone_guides(canvas, draw_x, draw_y, draw_w, draw_h)
        if self.show_hud:
            fps_v = float(self.fps if self.fps > 0 else 30)
            secs = self.current_frame / fps_v
            tc_str = f"{int(secs // 60):02d}:{int(secs % 60):02d}:{int(self.current_frame % fps_v):02d} | F: {self.current_frame:03d}/{self.total_frames:03d} | {self.scene_w}x{self.scene_h} @ {self.fps}fps"
            tc_font = getattr(self, "_hud_tc_font", None)
            if tc_font is None:
                tc_font = skia.Font(skia.Typeface("Consolas") or skia.Typeface.MakeDefault(), 12.0)
                self._hud_tc_font = tc_font
            pill_w = tc_font.measureText(tc_str) + 18.0
            canvas.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(16.0, 16.0, pill_w, 26.0), 6.0, 6.0), skia.Paint(Color=skia.ColorSetARGB(160, 10, 14, 22), Style=skia.Paint.kFill_Style, AntiAlias=True))
            canvas.drawString(tc_str, 25.0, 33.0, tc_font, skia.Paint(Color=skia.ColorSetARGB(220, 180, 210, 245), AntiAlias=True))
