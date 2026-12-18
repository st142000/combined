"""Interactive real-time GPU/Skia preview player for GameScene animations."""

from contextlib import nullcontext
import os
import threading
import time
from typing import Any, Dict, Optional, Set
import wave
import skia

from engine.core.font import get_font
from engine.core.surface import Surface as Surface
import engine.core.window as win
from engine.editor._player_cache import DiskFrameCache, FrameSnapshot, compute_cache_budget
from engine.editor._player_events import _PlayerEventsMixin
from engine.editor._player_ui import _PlayerUIMixin

__all__ = ["FrameSnapshot", "DiskFrameCache", "VideoPlayer", "run_video_player"]


class VideoPlayer(_PlayerUIMixin, _PlayerEventsMixin):
    """Interactive real-time video player with look-ahead RAM/SSD frame caching."""

    def __init__(
        self,
        scene,
        start_frame: int = 0,
        watch: bool = False,
        scene_class=None,
        scene_kwargs=None,
        watch_file: Optional[str] = None,
    ):
        """Initializes scene preview state, cache budget, window, fonts, and look-ahead worker."""
        self.scene = scene
        self.watch = bool(watch)
        self.scene_class = scene_class or scene.__class__
        self.scene_kwargs = dict(scene_kwargs) if scene_kwargs else {}
        self.watch_file = watch_file
        self.fps = max(1, getattr(scene, "fps", 30))

        if hasattr(scene, "setup") and not getattr(scene, "_setup_done", False):
            try:
                scene.setup()
                scene._setup_done = True
            except (RuntimeError, ValueError, TypeError, AttributeError, OSError) as e:
                print(f"[VideoPlayer] scene.setup() warning: {e}")

        self.scene_w = getattr(scene, "width", getattr(scene, "W", 1920))
        self.scene_h = getattr(scene, "height", getattr(scene, "H", 1080))
        self.total_frames = self._discover_total_frames(scene)
        if not getattr(scene, "scene_length", None):
            scene.scene_length = self.total_frames

        self._init_playback_and_cache_state(start_frame)
        self._init_window_and_fonts()
        self._render_and_cache_frame(self.current_frame)
        ts_fn = win._resolve_shader_hooks().get("thread_safe")
        if ts_fn is None or ts_fn():
            self._worker_thread = threading.Thread(target=self._lookahead_worker, daemon=True)
            self._worker_thread.start()

    def _init_playback_and_cache_state(self, start_frame: int) -> None:
        """Initializes playback transport flags, guides, watcher state, and caches."""
        self.current_frame = min(max(0, start_frame), self.total_frames - 1)
        self.paused = False
        self.loop = True
        self.playback_speed = 1.0
        self.speed_options = [0.25, 0.5, 1.0, 1.25, 1.5, 2.0]
        self.volume, self.muted, self.is_fullscreen = 1.0, False, False
        self.enable_post_in_preview = True
        self.is_scrubbing, self._was_playing_before_scrub = False, False
        self._quit_requested = False
        self.chrome_h, self.chrome_alpha = 72, 255.0
        self.last_mouse_move_time, self.mouse_pos = time.time(), (0, 0)
        self.pulse_type, self.pulse_start_time = None, 0.0

        self.audio_enabled = False
        self.audio_events = getattr(self.scene, "audio_events", [])
        self._audio_durations: Dict[str, Optional[float]] = {}
        self._audio_needs_resync = False
        self._init_audio()

        self.proxy_scale = 1.0
        self.max_frame_cache, self.ram_budget_bytes = compute_cache_budget(self.scene_w, self.scene_h, self.total_frames)
        self.max_display_cache = self.max_cache_frames = self.max_frame_cache
        self._frame_cache: Dict[int, Any] = {}
        self._display_cache: Dict[int, Any] = {}
        self._disk_cache = DiskFrameCache(self.scene_w, self.scene_h)
        self._render_lock = threading.Lock()
        self._is_precaching, self._worker_running = False, True

        self.show_grid = self.show_safe_zones = False
        self.show_hud = True
        self._last_reload_check, self._reload_pending = time.time(), False
        self._watch_files: Set[str] = set()
        self._file_mtimes: Dict[str, float] = {}
        self._observer = None
        if self.watch:
            self._setup_watcher(self.watch_file)

    def _init_window_and_fonts(self) -> None:
        """Initializes GLFW display window, UI overlay surface, and Skia HUD fonts."""
        os.environ.pop("SDL_VIDEODRIVER", None)
        mgr = win.window_manager
        mgr.init()
        try:
            info = mgr.get_display_info()
            self.mon_w, self.mon_h = info.current_w, info.current_h
        except (RuntimeError, AttributeError, OSError):
            self.mon_w, self.mon_h = 1920, 1080

        self.win_scale = min(1.0, max(480, self.mon_w - 60) / float(self.scene_w), max(320, self.mon_h - 100) / float(self.scene_h))
        self.win_w = max(480, int(round(self.scene_w * self.win_scale)))
        self.win_h = max(270, int(round(self.scene_h * self.win_scale)))
        self._windowed_size = (self.win_w, self.win_h)
        self.window = mgr.open((self.win_w, self.win_h), resizable=True)
        mgr.set_title(f"Antigravity Player — {self.scene.__class__.__name__} ({self.scene_w}x{self.scene_h})")
        self.ui_surface = Surface(self.win_w, self.win_h, transparent=True)
        self._reset_playback_clock()

        try:
            self.font_time = get_font("Inter", 13, bold=True)
            self.font_ui = get_font("Inter", 12)
            self.font_bold = get_font("Inter", 12, bold=True)
            self.font_tooltip = get_font("Inter", 11, bold=True)
        except (OSError, RuntimeError, ValueError):
            self.font_time = get_font(None, 14, bold=True)
            self.font_ui = get_font(None, 12)
            self.font_bold = get_font(None, 12, bold=True)
            self.font_tooltip = get_font(None, 11, bold=True)

    def _init_audio(self):
        """Initializes preview audio controller for interactive SFX scrubbing."""
        try:
            win.audio_preview.init()
            win.audio_preview.set_volume(self.volume)
            self.audio_enabled = True
        except (RuntimeError, OSError) as e:
            self.audio_enabled = False
            print(f"[VideoPlayer] Preview audio unavailable: {e}")

    def _resolve_audio_path(self, name: str) -> Optional[str]:
        """Resolves audio file path relative to scene sfx_dir and verifies existence."""
        sfx_dir = getattr(self.scene, "sfx_dir", "")
        path = name if os.path.isabs(name) else os.path.join(sfx_dir, name)
        return path if (path and os.path.exists(path)) else None

    def _get_audio_duration(self, path: str) -> Optional[float]:
        """Returns cached WAV duration in seconds for mid-stream seek eligibility."""
        if path in self._audio_durations:
            return self._audio_durations[path]
        dur: Optional[float] = None
        if path.lower().endswith(".wav"):
            try:
                with wave.open(path, "rb") as wf:
                    rate = wf.getframerate()
                    if rate > 0:
                        dur = wf.getnframes() / float(rate)
            except (OSError, wave.Error, EOFError):
                dur = None
        self._audio_durations[path] = dur
        return dur

    def _play_audio_for_frame(self, frame_idx: int):
        """Triggers scheduled sound effects matching frame_idx if unmuted."""
        if not self.audio_enabled or self.muted or not self.audio_events:
            return
        for event in self.audio_events:
            if event["start_frame"] != frame_idx:
                continue
            path = self._resolve_audio_path(event["name"])
            if path is None:
                continue
            try:
                gain_vol = max(0.0, min(1.0, 10.0 ** (event.get("gain_db", 0.0) / 20.0)))
                win.audio_preview.play_sound(path, volume=gain_vol)
            except (OSError, RuntimeError, ValueError):
                pass

    def _sync_audio_at_playhead(self) -> None:
        """Starts active audio events from their mid-stream offset at current_frame."""
        self._audio_needs_resync = False
        if not self.audio_enabled or self.muted or self.paused or not self.audio_events:
            return
        for event in self.audio_events:
            sf = int(event.get("start_frame", 0))
            if sf > self.current_frame:
                continue
            path = self._resolve_audio_path(event["name"])
            if path is None:
                continue
            offset_sec = (self.current_frame - sf) / float(self.fps)
            dur = self._get_audio_duration(path)
            if offset_sec > 0.02 and (dur is None or offset_sec >= dur):
                continue
            try:
                gain_vol = max(0.0, min(1.0, 10.0 ** (event.get("gain_db", 0.0) / 20.0)))
                win.audio_preview.play_sound(path, volume=gain_vol, offset_sec=offset_sec)
            except (OSError, RuntimeError, ValueError):
                pass

    def fmt_time(self, f: int) -> str:
        """Formats frame index f as MM:SS.cc timecode string."""
        s = f / float(self.fps)
        return f"{int(s // 60):02d}:{s % 60:05.2f}"

    def _reset_playback_clock(self):
        """Anchors wall-clock reference for locked-speed frame progression."""
        self._playback_wall_start = time.perf_counter()
        self._playback_frame_start = self.current_frame

    def _render_lookahead_batch(self, target: int, missing: list) -> None:
        """Renders missing lookahead frames unless playhead jumps away or scrubbing begins."""
        for f in missing:
            if not self._worker_running or self._is_precaching or self.is_scrubbing or abs(self.current_frame - target) > 15:
                break
            with self._render_lock:
                if f not in self._frame_cache:
                    self._render_and_cache_frame(f)
            time.sleep(0.001)

    def _lookahead_worker(self):
        """Pre-renders upcoming frames ahead of playhead on background thread."""
        while self._worker_running:
            try:
                if self._is_precaching or self.is_scrubbing:
                    time.sleep(0.04)
                    continue
                target = self.current_frame
                missing = [
                    f for f in range(target, min(target + 75, self.total_frames))
                    if f not in self._frame_cache and f not in self._disk_cache.cached_indices
                ]
                if not missing:
                    time.sleep(0.015)
                    continue
                self._render_lookahead_batch(target, missing)
            except (RuntimeError, ValueError, TypeError, OSError):
                time.sleep(0.02)

    def _render_and_cache_frame(self, frame_idx: int) -> FrameSnapshot:
        """Renders a single frame, applies post/proxy scaling, and caches snapshot without starving GLFW on CPU work."""
        hooks = win._resolve_shader_hooks()
        shared_ctx = hooks.get("shared_ctx")
        # Internal GPU passes (GL3D, GL2D, post-processing, motion blur) acquire shared_gl_context() per GPU step
        # so the GLFW presentation thread does not stall waiting on CPU Skia/XPBD simulation work.
        legacy_ctx = (hooks.get("lock") or nullcontext()) if not callable(shared_ctx) else nullcontext()
        with legacy_ctx:
            if not callable(shared_ctx):
                make_curr = hooks.get("make_current")
                if callable(make_curr):
                    make_curr()
            self.scene.screen.clear(self.scene.bg_color)
            if hasattr(self.scene, "render_frame"):
                self.scene.render_frame(frame_idx)
            elif hasattr(self.scene, "update_frame"):
                self.scene.update_frame(frame_idx)
            else:
                if hasattr(self.scene, "update"):
                    self.scene.update(frame_idx)
                if hasattr(self.scene, "draw"):
                    self.scene.draw(frame_idx)

            out_surf = self.scene.get_output_surface() if hasattr(self.scene, "get_output_surface") else self.scene.screen
            snap_img = out_surf.surface.makeImageSnapshot()
            apply_post = (
                self.enable_post_in_preview and not self.is_scrubbing
                and getattr(self.scene, "enable_post_processing", False)
                and getattr(self.scene, "post_processor", None) is not None
            )
            if apply_post:
                em_surf = self.scene.get_emissive_surface() if hasattr(self.scene, "get_emissive_surface") else None
                processed = self.scene.post_processor.process_surface(
                    out_surf, time_sec=frame_idx / float(getattr(self.scene, "fps", 30)), emissive_surface=em_surf
                )
                if hasattr(processed, "surface"):
                    snap_img = processed.surface.makeImageSnapshot()

        if self.proxy_scale < 1.0:
            pw, ph = max(16, int(round(self.scene_w * self.proxy_scale))), max(16, int(round(self.scene_h * self.proxy_scale)))
            proxy_surf = skia.Surface.MakeRaster(skia.ImageInfo.Make(pw, ph, skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType))
            proxy_surf.getCanvas().drawImageRect(
                snap_img, skia.Rect.MakeXYWH(0, 0, float(self.scene_w), float(self.scene_h)),
                skia.Rect.MakeXYWH(0, 0, float(pw), float(ph)), skia.SamplingOptions(skia.FilterMode.kLinear),
            )
            snap = FrameSnapshot(proxy_surf.makeImageSnapshot(), logical_w=self.scene_w, logical_h=self.scene_h)
        else:
            snap = FrameSnapshot(snap_img, logical_w=self.scene_w, logical_h=self.scene_h)

        self._evict_if_needed()
        self._frame_cache[frame_idx] = snap
        return snap

    def _evict_if_needed(self):
        """Spills the frame furthest from playhead to SSD cache when RAM budget fills."""
        if len(self._frame_cache) >= self.max_frame_cache:
            cur = self.current_frame
            furthest = max(self._frame_cache.keys(), key=lambda f: abs(f - cur))
            self._disk_cache.put(furthest, self._frame_cache.pop(furthest))

    def _reset_frame_caches(self) -> None:
        """Clears RAM caches and cycles DiskFrameCache with current scene dimensions."""
        self._frame_cache.clear()
        self._display_cache.clear()
        if getattr(self, "_disk_cache", None) is not None:
            self._disk_cache.clear()
        self._disk_cache = DiskFrameCache(self.scene_w, self.scene_h)

    def set_proxy_scale(self, scale: float):
        """Switches timeline proxy resolution scale and flushes stale cached frames."""
        if scale == self.proxy_scale:
            return
        self.proxy_scale = scale
        with self._render_lock:
            self._reset_frame_caches()
        pct = int(scale * 100)
        self.trigger_pulse(f"PROXY {pct}%")
        print(f"[VideoPlayer] Timeline Proxy Resolution set to {pct}% ({int(self.scene_w * scale)}x{int(self.scene_h * scale)}). Cache flushed.")

    def get_frame_surface(self, frame_idx: int) -> Any:
        """Returns cached or freshly rendered FrameSnapshot for frame_idx."""
        frame_idx = max(0, min(self.total_frames - 1, frame_idx))
        snap = self._frame_cache.get(frame_idx)
        if snap is not None:
            return snap
        with self._render_lock:
            if frame_idx in self._frame_cache:
                return self._frame_cache[frame_idx]
            disk_snap = self._disk_cache.get(frame_idx)
            if disk_snap is not None:
                self._evict_if_needed()
                self._frame_cache[frame_idx] = disk_snap
                return disk_snap
            return self._render_and_cache_frame(frame_idx)

    def get_display_surface(self, frame_idx: int, target_w: int, target_h: int) -> Any:
        """Returns frame scaled to viewport dimensions with caching."""
        frame_idx = max(0, min(self.total_frames - 1, frame_idx))
        if frame_idx in self._display_cache:
            disp = self._display_cache[frame_idx]
            if disp.get_width() == target_w and disp.get_height() == target_h:
                return disp
        raw_surf = self.get_frame_surface(frame_idx)
        if raw_surf.get_width() == target_w and raw_surf.get_height() == target_h:
            disp_surf = raw_surf
        else:
            disp_surf = Surface(target_w, target_h)
            disp_surf.canvas.drawImageRect(
                raw_surf.image,
                skia.Rect.MakeXYWH(0, 0, float(raw_surf.image.width()), float(raw_surf.image.height())),
                skia.Rect.MakeXYWH(0, 0, float(target_w), float(target_h)),
                skia.SamplingOptions(skia.FilterMode.kLinear),
            )
        if len(self._display_cache) > self.max_display_cache:
            del self._display_cache[next(iter(self._display_cache))]
        self._display_cache[frame_idx] = disp_surf
        return disp_surf

    def _draw_precache_progress(self, f: int, raw_surf: Any, win_w: int, win_h: int, draw_box: tuple) -> None:
        """Updates overlay progress card while buffering all frames."""
        if getattr(self, "ui_surface", None) is None or self.ui_surface.get_size() != (win_w, win_h):
            self.ui_surface = Surface(win_w, win_h, transparent=True)
        self.ui_surface.canvas.clear(skia.ColorSetARGB(0, 0, 0, 0))
        prog, card_w, card_h = (f + 1) / float(self.total_frames), 340.0, 68.0
        card_x, card_y = (win_w - card_w) * 0.5, (win_h - card_h) * 0.5
        self.ui_surface.draw_rect((card_x, card_y, card_w, card_h), (10, 14, 24, 235), radius=8.0)
        self.ui_surface.draw_rect((card_x, card_y, card_w, card_h), (0, 229, 255, 180), width=1.0, radius=8.0)
        txt = f"RAM Preview Buffering: {f + 1}/{self.total_frames} ({int(prog * 100)}%)"
        if hasattr(self.font_bold, "draw_to_canvas"):
            self.font_bold.draw_to_canvas(self.ui_surface.canvas, txt, (float(card_x + card_w * 0.5), float(card_y + 14.0)), color=(240, 245, 255), anchor="midtop")
        elif hasattr(self.ui_surface, "draw_text"):
            self.ui_surface.draw_text(txt, (card_x + card_w * 0.5, card_y + 14.0), font=self.font_bold, color=(240, 245, 255), anchor="midtop")
        bar_w = card_w - 40.0
        self.ui_surface.draw_rect((card_x + 20.0, card_y + 44.0, bar_w, 8.0), (36, 46, 68), radius=4.0)
        self.ui_surface.draw_rect((card_x + 20.0, card_y + 44.0, max(4.0, bar_w * prog), 8.0), (0, 229, 255), radius=4.0)
        win.window_manager.present_preview(raw_surf, self.ui_surface, letterbox=draw_box, bg_color=(8, 10, 16))

    def precache_all_frames(self):
        """Pre-renders all frames into RAM cache for locked real-time playback."""
        print(f"[VideoPlayer] Pre-caching {self.total_frames} frames into RAM (RAM Preview)...")
        self.trigger_pulse("BUFFER")
        self._is_precaching, self.paused = True, True
        win_w, win_h = self.window.get_size()
        fit_s = min(win_w / float(self.scene_w), win_h / float(self.scene_h))
        draw_box = ((win_w - self.scene_w * fit_s) * 0.5, (win_h - self.scene_h * fit_s) * 0.5, self.scene_w * fit_s, self.scene_h * fit_s)
        interval = max(1, self.total_frames // 25)
        try:
            for f in range(self.total_frames):
                for ev in win.window_manager.poll_events():
                    if ev.type == win.QUIT or (ev.type == win.KEYDOWN and ev.key == win.K_q):
                        self.current_frame = f
                        self._quit_requested = True
                        return
                    if ev.type == win.KEYDOWN and ev.key in (win.K_ESCAPE, win.K_SPACE):
                        self.current_frame = f
                        return
                    if ev.type == win.VIDEORESIZE:
                        win_w, win_h = max(1, ev.w), max(1, ev.h)
                        self.window = win.window_manager.get_surface() or self.window
                        fit_s = min(win_w / float(self.scene_w), win_h / float(self.scene_h))
                        draw_box = ((win_w - self.scene_w * fit_s) * 0.5, (win_h - self.scene_h * fit_s) * 0.5, self.scene_w * fit_s, self.scene_h * fit_s)
                raw_surf = self.get_frame_surface(f)
                if f % interval == 0 or f == self.total_frames - 1:
                    self._draw_precache_progress(f, raw_surf, win_w, win_h, draw_box)
            self.current_frame, self.paused = 0, False
            self._reset_playback_clock()
            if self.audio_enabled:
                win.audio_preview.stop()
                self._sync_audio_at_playhead()
            print(f"[VideoPlayer] All {self.total_frames} frames buffered successfully.")
        finally:
            self._is_precaching = False

    def trigger_pulse(self, ptype: str):
        """Triggers animated center overlay icon pulse."""
        self.pulse_type = ptype
        self.pulse_start_time = time.time()

    def _advance_playback_clock(self) -> None:
        """Advances current_frame to match wall-clock elapsed time without dropping uncached frames."""
        if self.paused or self.is_scrubbing:
            return
        elapsed = (time.perf_counter() - self._playback_wall_start) * self.playback_speed
        target_frame = self._playback_frame_start + int(round(elapsed * self.fps))
        if target_frame >= self.total_frames:
            if self.loop:
                self.current_frame = 0
                self._reset_playback_clock()
                if self.audio_enabled:
                    win.audio_preview.stop()
                    self._sync_audio_at_playhead()
            else:
                self.current_frame, self.paused = self.total_frames - 1, True
        elif target_frame != self.current_frame:
            has_live_audio = bool(self.audio_enabled and not self.muted and self.audio_events)
            if (
                not has_live_audio
                and target_frame > self.current_frame + 1
                and (self.current_frame + 1) not in self._frame_cache
                and target_frame not in self._frame_cache
            ):
                self.current_frame += 1
                self._play_audio_for_frame(self.current_frame)
                self._reset_playback_clock()
                return
            step = 1 if target_frame > self.current_frame else -1
            for f_idx in range(self.current_frame + step, target_frame + step, step):
                self._play_audio_for_frame(f_idx)
            self.current_frame = target_frame

    def _cleanup_player(self) -> None:
        """Shuts down watcher observer, look-ahead thread, disk cache, audio, and window."""
        if getattr(self, "_observer", None):
            try:
                self._observer.stop()
                self._observer.join(timeout=0.2)
            except (RuntimeError, OSError):
                pass
        self._worker_running = False
        if hasattr(self, "_worker_thread") and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.5)
        with self._render_lock:
            pass
        if hasattr(self, "_disk_cache"):
            self._disk_cache.clear()
        if self.audio_enabled:
            try:
                win.audio_preview.quit()
            except (RuntimeError, OSError):
                pass
        win.window_manager.quit()
        win.window_manager.init()
        print("[VideoPlayer] Player closed cleanly.")

    def run(self):
        """Runs the interactive video player loop until window close or exit key."""
        print(f"{'=' * 70}\nANTIGRAVITY REAL-TIME VIDEO PLAYER\n{'=' * 70}")
        print(f"Scene: {self.scene.__class__.__name__} | {self.scene_w}x{self.scene_h} @ {self.fps}fps ({self.total_frames} frames)")
        print("  Space/K: Play/Pause | Drag: Scrub | B: RAM Preview | 1/2/4: Proxy | P/T/G/S/H: FX/Guides | Q/Esc: Exit")
        print(f"{'=' * 70}\n")

        mgr = win.window_manager
        clock, running, last_size = win.FrameClock(), True, (self.win_w, self.win_h)
        self._reset_playback_clock()
        self._sync_audio_at_playhead()
        while running:
            self._check_hot_reload()
            clock.tick(60)
            win_w, win_h = self.window.get_size()
            buttons, _, _ = self._compute_chrome_buttons(win_w, win_h)
            track_x0, track_w, chrome_top = 22, max(40, win_w - 44), win_h - self.chrome_h
            running = self._process_player_events(buttons, track_x0, track_w, chrome_top)
            if not running or getattr(self, "_quit_requested", False):
                break

            win_w, win_h = self.window.get_size()
            if (win_w, win_h) != last_size:
                self._display_cache.clear()
                self.ui_surface = Surface(win_w, win_h, transparent=True)
                last_size = (win_w, win_h)
            self.mouse_pos = mgr.get_mouse_pos()
            self._advance_playback_clock()

            fit_s = min(win_w / float(self.scene_w), win_h / float(self.scene_h))
            draw_w, draw_h = float(self.scene_w * fit_s), float(self.scene_h * fit_s)
            draw_x, draw_y = (win_w - draw_w) * 0.5, (win_h - draw_h) * 0.5
            raw_surf = self.get_frame_surface(self.current_frame)

            if getattr(self, "ui_surface", None) is None or self.ui_surface.get_size() != (win_w, win_h):
                self.ui_surface = Surface(win_w, win_h, transparent=True)
            self.ui_surface.canvas.clear(skia.ColorSetARGB(0, 0, 0, 0))
            self.draw_studio_overlays(win_w, win_h, draw_x, draw_y, draw_w, draw_h, target_surf=self.ui_surface)

            chrome_top = win_h - self.chrome_h
            active = self.paused or self.is_scrubbing or self.mouse_pos[1] >= chrome_top - 15 or (time.time() - self.last_mouse_move_time < 2.2)
            mgr.set_cursor_visible(active)
            self.chrome_alpha += ((255.0 if active else 0.0) - self.chrome_alpha) * 0.22
            chrome_surf, buttons, (track_x0, track_w, track_y) = self.render_chrome(win_w, win_h)
            if self.chrome_alpha > 5:
                chrome_img = chrome_surf.to_image() if hasattr(chrome_surf, "to_image") else chrome_surf.surface.makeImageSnapshot()
                self.ui_surface.canvas.drawImage(chrome_img, 0.0, float(chrome_top), skia.SamplingOptions(), skia.Paint(Alphaf=self.chrome_alpha / 255.0))
                self.draw_hover_tooltip(win_w, win_h, track_x0, track_w, track_y, target_surf=self.ui_surface)
            self.draw_center_pulse(win_w, win_h, target_surf=self.ui_surface)
            mgr.present_preview(raw_surf, self.ui_surface, letterbox=(draw_x, draw_y, draw_w, draw_h), bg_color=(8, 10, 16))
        self._cleanup_player()


def run_video_player(
    scene,
    start_frame: int = 0,
    watch: bool = False,
    scene_class=None,
    scene_kwargs=None,
    watch_file: Optional[str] = None,
):
    """Entry point launching the interactive VideoPlayer for any GameScene."""
    VideoPlayer(scene, start_frame=start_frame, watch=watch, scene_class=scene_class, scene_kwargs=scene_kwargs, watch_file=watch_file).run()
