"""Interactive timeline scrubber bar with milestone and keyframe navigation."""

from typing import Dict, List, Optional, Tuple
import skia

from engine.core.surface import Surface as Surface
import engine.core.window as win

__all__ = [
    "HUD_H",
    "HUD_BG",
    "TRACK_BG",
    "TRACK_FG",
    "TRACK_FG_SCR",
    "THUMB_COL",
    "MILESTONE_COL",
    "KEYFRAME_COL",
    "TEXT_COL",
    "PAUSE_COL",
    "PLAY_COL",
    "TimelineScrubber",
]

HUD_H = 64
HUD_BG = (12, 16, 26, 240)
TRACK_BG = (42, 48, 66)
TRACK_FG = (0, 229, 255)
TRACK_FG_SCR = (255, 64, 129)
THUMB_COL = (255, 255, 255)
MILESTONE_COL = (255, 215, 64)
KEYFRAME_COL = (0, 240, 255)
TEXT_COL = (220, 225, 240)
PAUSE_COL = (255, 195, 70)
PLAY_COL = (72, 220, 160)


def _diamond_path(cx: float, cy: float, half_w: float, half_h: float) -> skia.Path:
    """Creates a centered diamond skia.Path around (cx, cy)."""
    path = skia.Path()
    path.moveTo(cx, cy - half_h)
    path.lineTo(cx + half_w, cy)
    path.lineTo(cx, cy + half_h)
    path.lineTo(cx - half_w, cy)
    path.close()
    return path


class TimelineScrubber:
    """Real-time interactive timeline scrubber bar with playhead and keyframe stepping."""

    def __init__(self, total_frames: int, fps: int = 30, milestones: Optional[Dict[str, int]] = None):
        """Initializes scrubber frame range, milestones, and playback state."""
        self.total_frames = max(1, total_frames)
        self.fps = max(1, fps)
        self.milestones = milestones or {}
        self.current_frame = 0
        self.paused = True
        self.is_scrubbing = False
        self._was_playing_before_scrub = False
        self.selected_keyframes: List[int] = []

    def fmt_time(self, f: int) -> str:
        """Formats frame index f as MM:SS.cc timecode string."""
        s = f / self.fps
        m = int(s // 60)
        return f"{m:02d}:{s % 60:05.2f}"

    def get_track_layout(self, win_w: int, win_h: int) -> Tuple[int, int, int, float, float]:
        """Returns (hud_top, track_x0, track_w, track_y, track_h)."""
        hud_top = win_h - HUD_H
        pad_x, time_zone_w, status_zone_w = 24, 170, 120
        track_x0 = pad_x + time_zone_w
        track_w = max(10, (win_w - pad_x - status_zone_w) - track_x0)
        return (hud_top, track_x0, track_w, float(hud_top + HUD_H * 0.5), 6.0)

    def frame_to_x(self, f: int, track_x0: int, track_w: int) -> int:
        """Converts frame index f into horizontal pixel X along the track."""
        ratio = f / max(1, self.total_frames - 1)
        return int(track_x0 + ratio * track_w)

    def x_to_frame(self, mx: int, track_x0: int, track_w: int, snap: bool = True) -> int:
        """Converts horizontal mouse pixel coordinate to snapped frame index."""
        ratio = max(0.0, min(1.0, (mx - track_x0) / float(track_w)))
        frame = int(round(ratio * (self.total_frames - 1)))
        if snap:
            for cand in list(self.milestones.values()) + list(self.selected_keyframes):
                if abs(frame - cand) <= 3:
                    return cand
        return frame

    def handle_mouse_down(self, mouse_pos: Tuple[int, int], win_w: int, win_h: int, snap: bool = True) -> bool:
        """Begins scrubbing if mouse click falls within the bottom scrubber HUD."""
        hud_top, track_x0, track_w, _, _ = self.get_track_layout(win_w, win_h)
        if mouse_pos[1] < hud_top:
            return False
        self.is_scrubbing = True
        self._was_playing_before_scrub = not self.paused
        self.paused = True
        self.current_frame = self.x_to_frame(mouse_pos[0], track_x0, track_w, snap=snap)
        return True

    def handle_mouse_drag(self, mouse_pos: Tuple[int, int], win_w: int, win_h: int, snap: bool = True):
        """Updates current_frame continuously while dragging the scrubber thumb."""
        if self.is_scrubbing:
            _, track_x0, track_w, _, _ = self.get_track_layout(win_w, win_h)
            self.current_frame = self.x_to_frame(mouse_pos[0], track_x0, track_w, snap=snap)

    def handle_mouse_up(self):
        """Finishes scrubbing and resumes playback if previously playing."""
        if self.is_scrubbing:
            self.is_scrubbing = False
            if self._was_playing_before_scrub:
                self.paused = False

    def _jump_to_adjacent(self, candidates: List[int], backward: bool) -> bool:
        """Jumps current_frame to the nearest candidate frame before or after playhead."""
        ordered = sorted(candidates)
        if backward:
            matches = [f for f in ordered if f < self.current_frame]
            if matches:
                self.current_frame = max(matches)
                self.paused = True
            return True
        matches = [f for f in ordered if f > self.current_frame]
        if matches:
            self.current_frame = min(matches)
            self.paused = True
        return True

    def handle_key(self, event: win.Event) -> bool:
        """Handles space, arrow keys, and milestone/keyframe jump shortcuts."""
        key = event.key
        if key == win.K_SPACE:
            self.paused = not self.paused
            return True
        if key in (win.K_LEFT, win.K_RIGHT):
            step = int(self.fps) if (win.window_manager.get_mods() & win.KMOD_SHIFT) else 1
            delta = -step if key == win.K_LEFT else step
            self.current_frame = max(0, min(self.total_frames - 1, self.current_frame + delta))
            self.paused = True
            return True
        if key == win.K_HOME:
            self.current_frame = 0
            return True
        if key == win.K_END:
            self.current_frame = self.total_frames - 1
            return True
        if key in (win.K_PAGEUP, win.K_LEFTBRACKET):
            return self._jump_to_adjacent(list(self.milestones.values()), backward=True)
        if key in (win.K_PAGEDOWN, win.K_RIGHTBRACKET):
            return self._jump_to_adjacent(list(self.milestones.values()), backward=False)
        if key == win.K_j and self.selected_keyframes:
            return self._jump_to_adjacent(self.selected_keyframes, backward=True)
        if key == win.K_l and self.selected_keyframes:
            return self._jump_to_adjacent(self.selected_keyframes, backward=False)
        return False

    def update_tick(self):
        """Advances playback frame if not paused."""
        if not self.paused and not self.is_scrubbing:
            self.current_frame = (self.current_frame + 1) % self.total_frames

    def _draw_track_and_fill(
        self, canvas: skia.Canvas, win_w: int, hud_top: int, track_x0: int, track_w: int, track_y: float, track_h: float, fill_x: int
    ) -> None:
        """Draws the bottom scrubber panel, empty track groove, and active fill bar."""
        bg_paint = skia.Paint(Color=skia.ColorSetARGB(HUD_BG[3], HUD_BG[0], HUD_BG[1], HUD_BG[2]), Style=skia.Paint.kFill_Style, AntiAlias=True)
        canvas.drawRect(skia.Rect.MakeXYWH(0, float(hud_top), float(win_w), float(HUD_H)), bg_paint)
        canvas.drawLine(0.0, float(hud_top), float(win_w), float(hud_top), skia.Paint(Color=skia.ColorSetARGB(255, 50, 60, 85), Style=skia.Paint.kStroke_Style, StrokeWidth=1.0, AntiAlias=True))

        track_paint = skia.Paint(Color=skia.ColorSetARGB(255, *TRACK_BG), Style=skia.Paint.kFill_Style, AntiAlias=True)
        canvas.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(float(track_x0), float(track_y - track_h * 0.5), float(track_w), float(track_h)), 3.0, 3.0), track_paint)

        fill_w = max(0, fill_x - track_x0)
        if fill_w <= 0:
            return
        if self.is_scrubbing:
            fill_paint = skia.Paint(Color=skia.ColorSetARGB(255, *TRACK_FG_SCR), Style=skia.Paint.kFill_Style, AntiAlias=True)
        else:
            shader = skia.GradientShader.MakeLinear(
                ((float(track_x0), float(track_y)), (float(track_x0 + track_w), float(track_y))),
                [skia.ColorSetARGB(255, 0, 229, 255), skia.ColorSetARGB(255, 0, 140, 255)],
                None,
            )
            fill_paint = skia.Paint(Shader=shader, Style=skia.Paint.kFill_Style, AntiAlias=True)
        canvas.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(float(track_x0), float(track_y - track_h * 0.5), float(fill_w), float(track_h)), 3.0, 3.0), fill_paint)

    def _draw_milestones_and_keyframes(
        self, canvas: skia.Canvas, track_x0: int, track_w: int, track_y: float, mouse_pos: Tuple[int, int]
    ) -> Tuple[Optional[str], Optional[int]]:
        """Draws milestone and keyframe diamonds and returns hovered labels."""
        hovered_ms_name: Optional[str] = None
        ms_paint = skia.Paint(Color=skia.ColorSetARGB(255, *MILESTONE_COL), Style=skia.Paint.kFill_Style, AntiAlias=True)
        for ms_name, ms_frame in self.milestones.items():
            if 0 <= ms_frame < self.total_frames:
                mx_pos = self.frame_to_x(ms_frame, track_x0, track_w)
                canvas.drawPath(_diamond_path(float(mx_pos), float(track_y), 4.0, 7.0), ms_paint)
                if abs(mouse_pos[0] - mx_pos) <= 6 and abs(mouse_pos[1] - track_y) <= 12:
                    hovered_ms_name = f"{ms_name} (f: {ms_frame})"

        hovered_kf: Optional[int] = None
        border_paint = skia.Paint(Color=skia.ColorSetARGB(255, 12, 16, 26), Style=skia.Paint.kStroke_Style, StrokeWidth=1.5, AntiAlias=True)
        for kf_f in self.selected_keyframes:
            if 0 <= kf_f < self.total_frames:
                kx_pos = self.frame_to_x(kf_f, track_x0, track_w)
                sz = 8.0 if kf_f == self.current_frame else 6.0
                kf_path = _diamond_path(float(kx_pos), float(track_y), sz * 0.75, sz)
                kf_col = (255, 255, 255) if kf_f == self.current_frame else KEYFRAME_COL
                canvas.drawPath(kf_path, skia.Paint(Color=skia.ColorSetARGB(255, *kf_col), Style=skia.Paint.kFill_Style, AntiAlias=True))
                canvas.drawPath(kf_path, border_paint)
                if abs(mouse_pos[0] - kx_pos) <= 7 and abs(mouse_pos[1] - track_y) <= 12:
                    hovered_kf = kf_f
        return hovered_ms_name, hovered_kf

    def _draw_playhead_and_labels(
        self, surface: Surface, canvas: skia.Canvas, win_w: int, hud_top: int,
        track_y: float, fill_x: int, hovered_ms: Optional[str], hovered_kf: Optional[int], font,
    ) -> None:
        """Draws the glowing playhead thumb and left/right status text readouts."""
        thumb_r = 10 if self.is_scrubbing else 8
        fg_col = TRACK_FG_SCR if self.is_scrubbing else TRACK_FG
        sh_paint = skia.Paint(Color=skia.ColorSetARGB(120, 0, 0, 0), Style=skia.Paint.kFill_Style, AntiAlias=True, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 3.0))
        canvas.drawCircle(float(fill_x), float(track_y + 2), float(thumb_r + 2), sh_paint)
        canvas.drawCircle(float(fill_x), float(track_y), float(thumb_r + 3), skia.Paint(Color=skia.ColorSetARGB(255, *fg_col), Style=skia.Paint.kFill_Style, AntiAlias=True))
        canvas.drawCircle(float(fill_x), float(track_y), float(thumb_r), skia.Paint(Color=skia.ColorSetARGB(255, *THUMB_COL), Style=skia.Paint.kFill_Style, AntiAlias=True))

        if not font:
            return
        pct = 100.0 * self.current_frame / max(1, self.total_frames - 1)
        time_str = f"{self.fmt_time(self.current_frame)} / {self.fmt_time(self.total_frames)}"
        sub_str = f"Frame {self.current_frame} ({pct:.1f}%)"
        if hovered_kf is not None:
            stat_str, stat_col = f"◆ Keyframe: Frame {hovered_kf} ({self.fmt_time(hovered_kf)})", KEYFRAME_COL
        elif hovered_ms:
            stat_str, stat_col = f"Milestone: {hovered_ms}", MILESTONE_COL
        elif self.paused:
            stat_str, stat_col = "PAUSED [Space]", PAUSE_COL
        else:
            stat_str, stat_col = f"PLAYING [{self.fps} FPS]", PLAY_COL

        if hasattr(font, "draw_to_canvas"):
            font.draw_to_canvas(canvas, time_str, (24.0, float(hud_top + 14)), color=TEXT_COL)
            font.draw_to_canvas(canvas, sub_str, (24.0, float(hud_top + 36)), color=(150, 165, 190))
            font.draw_to_canvas(canvas, stat_str, (float(win_w - 24), float(hud_top + 24)), color=stat_col, anchor="topright")
        elif hasattr(surface, "draw_text"):
            surface.draw_text(time_str, (24.0, float(hud_top + 14)), font=font, color=TEXT_COL)
            surface.draw_text(sub_str, (24.0, float(hud_top + 36)), font=font, color=(150, 165, 190))
            surface.draw_text(stat_str, (float(win_w - 24), float(hud_top + 24)), font=font, color=stat_col, anchor="topright")

    def draw(self, surface: Surface, font=None):
        """Renders the complete timeline scrubber overlay onto surface."""
        win_w, win_h = surface.get_size()
        hud_top, track_x0, track_w, track_y, track_h = self.get_track_layout(win_w, win_h)
        fill_x = self.frame_to_x(self.current_frame, track_x0, track_w)
        self._draw_track_and_fill(surface.canvas, win_w, hud_top, track_x0, track_w, track_y, track_h, fill_x)
        hovered_ms, hovered_kf = self._draw_milestones_and_keyframes(surface.canvas, track_x0, track_w, track_y, win.window_manager.get_mouse_pos())
        self._draw_playhead_and_labels(surface, surface.canvas, win_w, hud_top, track_y, fill_x, hovered_ms, hovered_kf, font)
