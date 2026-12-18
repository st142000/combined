"""Hot-reload file watcher and mouse/keyboard event dispatch for VideoPlayer."""

import importlib
import os
import sys
import time
import traceback
from typing import Dict, Optional, Tuple

from engine.core.rect import Rect
from engine.core.surface import Surface as Surface
import engine.core.window as win

try:
    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import Observer
except ImportError:
    FileSystemEventHandler = object  # type: ignore[misc,assignment]
    Observer = None  # type: ignore[misc,assignment]

__all__ = ["_PlayerEventsMixin"]

_FRAME_ATTRS = ("scene_length", "N_FRAMES", "TOTAL_SCENE_FRAMES", "TOTAL_FRAMES", "SCENE_LENGTH")


class _HotReloadHandler(FileSystemEventHandler):
    """Watchdog event handler flagging pending scene hot-reload on monitored files."""

    def __init__(self, player_ref):
        """Stores parent player reference for dirty reload notifications."""
        self._player = player_ref

    def on_modified(self, event):
        """Marks reload pending when an observed non-directory file changes."""
        if not event.is_directory and os.path.abspath(event.src_path) in self._player._watch_files:
            self._player._reload_pending = True


class _PlayerEventsMixin:
    """Mixin supplying hot-reload monitoring, frame discovery, and input event handlers."""

    def _setup_watcher(self, watch_file: Optional[str] = None) -> None:
        """Configures mtime polling and optional watchdog OS observer for hot-reload."""
        candidates = [watch_file] if watch_file else []
        if hasattr(self.scene_class, "__module__"):
            mod = sys.modules.get(self.scene_class.__module__)
            if mod and getattr(mod, "__file__", None):
                candidates.append(mod.__file__)
        if sys.argv and sys.argv[0]:
            candidates.append(sys.argv[0])

        for c in candidates:
            if not (c and os.path.exists(c)):
                continue
            abs_p = os.path.abspath(c)
            self._watch_files.add(abs_p)
            try:
                self._file_mtimes[abs_p] = os.path.getmtime(abs_p)
            except OSError:
                pass

        if Observer is not None and self._watch_files:
            try:
                self._observer = Observer()
                handler = _HotReloadHandler(self)
                for d in {os.path.dirname(f) for f in self._watch_files if os.path.isdir(os.path.dirname(f))}:
                    self._observer.schedule(handler, d, recursive=False)
                self._observer.daemon = True
                self._observer.start()
            except (OSError, RuntimeError):
                self._observer = None

        if self._watch_files:
            print(f"[VideoPlayer] Live Hot-Reload Watcher active. Monitoring: {', '.join(os.path.basename(f) for f in self._watch_files)}")

    def _check_hot_reload(self) -> None:
        """Polls monitored file mtimes and invokes reload_scene() on edits."""
        if not self.watch or not self._watch_files:
            return
        now = time.time()
        if now - self._last_reload_check < 0.15:
            return
        self._last_reload_check = now

        trigger = bool(self._reload_pending)
        self._reload_pending = False
        if not trigger:
            for fpath in list(self._watch_files):
                try:
                    mtime = os.path.getmtime(fpath)
                    if mtime > self._file_mtimes.get(fpath, 0.0):
                        self._file_mtimes[fpath] = mtime
                        trigger = True
                except OSError:
                    pass
        if not trigger:
            return
        time.sleep(0.06)
        for fpath in list(self._watch_files):
            try:
                self._file_mtimes[fpath] = os.path.getmtime(fpath)
            except OSError:
                pass
        self.reload_scene()

    def _discover_total_frames(self, scene) -> int:
        """Discovers scene frame count from instance, class, or module constants."""
        tf = getattr(scene, "scene_length", getattr(scene, "total_frames", None))
        if tf and tf > 0:
            return max(1, int(tf))
        if getattr(scene, "end_frame", None):
            return max(1, int(scene.end_frame))
        if getattr(scene, "duration", None):
            return max(1, int(scene.duration * self.fps))

        cls = getattr(scene, "__class__", None)
        mod = sys.modules.get(cls.__module__) if cls and hasattr(cls, "__module__") else None
        for src in (cls, mod):
            if src is None:
                continue
            for attr in _FRAME_ATTRS:
                val = getattr(src, attr, None)
                if isinstance(val, (int, float)) and val > 0:
                    return max(1, int(val))
            dur = getattr(src, "DURATION", None) or getattr(src, "duration", None)
            if isinstance(dur, (int, float)) and dur > 0:
                return max(1, int(dur * self.fps))
        return max(1, int(getattr(self, "total_frames", 630)))

    def _exec_module_file(self, mod, file_path: str, restore_name: str) -> None:
        """Re-executes scene module source file safely without triggering __main__ entry point."""
        with open(file_path, "r", encoding="utf-8") as f:
            code_obj = compile(f.read(), file_path, "exec")
        orig_name = mod.__dict__.get("__name__", restore_name)
        try:
            mod.__dict__["__name__"] = "__hot_reload__"
            exec(code_obj, mod.__dict__)
        finally:
            mod.__dict__["__name__"] = orig_name

    def _reload_scene_module(self) -> None:
        """Reloads scene class module from disk if available."""
        mod_name = getattr(self.scene_class, "__module__", None)
        if not (mod_name and mod_name in sys.modules):
            return
        mod = sys.modules[mod_name]
        file_path = getattr(mod, "__file__", None) or (sys.argv[0] if sys.argv else None)
        if mod_name == "__main__" and file_path and os.path.exists(file_path):
            self._exec_module_file(mod, file_path, "__main__")
        else:
            try:
                importlib.reload(mod)
            except (ImportError, OSError, SyntaxError, RuntimeError):
                if file_path and os.path.exists(file_path):
                    self._exec_module_file(mod, file_path, mod_name)
        new_cls = getattr(mod, self.scene_class.__name__, None)
        if new_cls:
            self.scene_class = new_cls

    def reload_scene(self) -> bool:
        """Hot-reloads scene module and rebuilds cached scene state."""
        t0 = time.time()
        try:
            self._reload_scene_module()
            new_scene = self.scene_class(**self.scene_kwargs)
            if hasattr(new_scene, "setup"):
                new_scene.setup()
                new_scene._setup_done = True
            if hasattr(new_scene, "layout"):
                try:
                    new_scene.layout.apply()
                    new_scene._layout_applied = True
                except (KeyError, ValueError, TypeError, AttributeError, OSError):
                    pass
            with self._render_lock:
                self.scene = new_scene
                self.fps = max(1, getattr(new_scene, "fps", self.fps))
                self.scene_w = getattr(new_scene, "width", getattr(new_scene, "W", self.scene_w))
                self.scene_h = getattr(new_scene, "height", getattr(new_scene, "H", self.scene_h))
                self.total_frames = self._discover_total_frames(new_scene)
                self.current_frame = min(self.current_frame, self.total_frames - 1)
                self.audio_events = getattr(new_scene, "audio_events", [])
                if hasattr(self, "_audio_durations"):
                    self._audio_durations.clear()
                self._reset_frame_caches()
            if getattr(self, "audio_enabled", False):
                win.audio_preview.stop()
                if self.paused:
                    self._audio_needs_resync = True
                elif hasattr(self, "_sync_audio_at_playhead"):
                    self._sync_audio_at_playhead()
            self.trigger_pulse("RELOAD")
            print(f"\n[HOT-RELOAD] Reloaded {self.scene_class.__name__} in {(time.time() - t0) * 1000.0:.1f}ms (Frame {self.current_frame}/{self.total_frames})")
            return True
        except (OSError, SyntaxError, ImportError, RuntimeError, TypeError, ValueError, AttributeError) as e:
            print(f"\n[HOT-RELOAD ERROR] Could not reload scene: {e}")
            traceback.print_exc()
            self.trigger_pulse("ERR")
            return False

    def _toggle_play_pause(self) -> None:
        """Toggles playback state, syncs clock, and updates audio/pulse."""
        self.paused = not self.paused
        if not self.paused:
            self._reset_playback_clock()
        self.trigger_pulse("PAUSE" if self.paused else "PLAY")
        if self.audio_enabled:
            if self.paused:
                win.audio_preview.pause()
            elif getattr(self, "_audio_needs_resync", False):
                self._sync_audio_at_playhead()
            else:
                win.audio_preview.unpause()

    def _toggle_fullscreen(self) -> None:
        """Toggles fullscreen/windowed mode and updates backing UI surface."""
        self.is_fullscreen = not self.is_fullscreen
        if self.is_fullscreen:
            cur_w, cur_h = self.window.get_size() if self.window else (self.win_w, self.win_h)
            self._windowed_size = (cur_w, cur_h)
            self.window = win.window_manager.open((self.mon_w, self.mon_h), resizable=False, fullscreen=True)
        else:
            rw, rh = getattr(self, "_windowed_size", (self.win_w, self.win_h))
            self.win_w, self.win_h = rw, rh
            self.window = win.window_manager.open((rw, rh), resizable=True)
        self._display_cache.clear()
        self.ui_surface = Surface(self.window.get_width(), self.window.get_height(), transparent=True)

    def _step_to_frame(self, frame_idx: int, pause: bool) -> None:
        """Jumps playhead to clamped frame_idx, resets clock, and syncs preview audio."""
        self.current_frame = max(0, min(self.total_frames - 1, frame_idx))
        self.paused = pause
        self._reset_playback_clock()
        if self.audio_enabled:
            win.audio_preview.stop()
            if pause:
                self._audio_needs_resync = True
            else:
                self._sync_audio_at_playhead()

    def _toggle_mute(self) -> None:
        """Toggles audio mute and halts or resyncs active preview audio."""
        self.muted = not self.muted
        if self.audio_enabled:
            if self.muted:
                win.audio_preview.stop()
                self._audio_needs_resync = True
            elif not self.paused:
                self._sync_audio_at_playhead()

    def _cycle_speed(self, step_dir: int = 1, wrap: bool = False) -> None:
        """Steps playback speed option up or down."""
        idx = self.speed_options.index(self.playback_speed) + step_dir
        idx = (idx % len(self.speed_options)) if wrap else max(0, min(len(self.speed_options) - 1, idx))
        self.playback_speed = self.speed_options[idx]
        self._reset_playback_clock()

    def _handle_button_click(self, pos: Tuple[int, int], buttons: Dict[str, Rect]) -> bool:
        """Handles clicks inside control bar buttons; returns True if matched."""
        if buttons["play"].collidepoint(pos):
            self._toggle_play_pause()
            return True
        if buttons["replay"].collidepoint(pos):
            self._step_to_frame(0, pause=False)
            self.trigger_pulse("PLAY")
            return True
        if buttons["step_back"].collidepoint(pos) or buttons["step_fwd"].collidepoint(pos):
            step = self.fps if (win.window_manager.get_mods() & win.KMOD_SHIFT) else 1
            delta = -step if buttons["step_back"].collidepoint(pos) else step
            self._step_to_frame(self.current_frame + delta, pause=True)
            return True
        if buttons["volume"].collidepoint(pos):
            self._toggle_mute()
            return True
        if buttons["loop"].collidepoint(pos):
            self.loop = not self.loop
            return True
        if buttons["speed"].collidepoint(pos):
            self._cycle_speed(1, wrap=True)
            return True
        if buttons.get("proxy") and buttons["proxy"].collidepoint(pos):
            self.set_proxy_scale({1.0: 0.5, 0.5: 0.25, 0.25: 1.0}.get(self.proxy_scale, 1.0))
            return True
        if buttons["fullscreen"].collidepoint(pos):
            self._toggle_fullscreen()
            return True
        return False

    def _handle_mouse_down(self, pos: Tuple[int, int], buttons: Dict[str, Rect], track_x0: int, track_w: int, chrome_top: int) -> None:
        """Processes left-click on scrubber bar, control chrome buttons, or video canvas."""
        if track_x0 <= pos[0] <= track_x0 + track_w and chrome_top <= pos[1] <= chrome_top + 28:
            self.is_scrubbing = True
            self._was_playing_before_scrub = not self.paused
            ratio = max(0.0, min(1.0, (pos[0] - track_x0) / float(track_w)))
            self._step_to_frame(int(round(ratio * (self.total_frames - 1))), pause=True)
            return
        if not self._handle_button_click(pos, buttons) and pos[1] < chrome_top:
            self._toggle_play_pause()

    def _handle_fx_or_view_key(self, key: int) -> bool:
        """Handles FX/overlay toggles and proxy scale hotkeys; returns True if consumed."""
        if key == win.K_p:
            self.enable_post_in_preview = not self.enable_post_in_preview
            with self._render_lock:
                self._reset_frame_caches()
            st = "ON" if self.enable_post_in_preview else "OFF"
            self.trigger_pulse(f"FX {st}")
            print(f"[VideoPlayer] Post-Processing preview: {st}")
            return True
        if key == win.K_t:
            if not hasattr(self.scene, "enable_motion_blur"):
                self.trigger_pulse("NO BLUR")
                return True
            mb_on = not getattr(self.scene, "motion_blur_enabled", False)
            self.scene.enable_motion_blur(samples=4) if mb_on else self.scene.disable_motion_blur()
            with self._render_lock:
                self._reset_frame_caches()
            st = "ON" if mb_on else "OFF"
            self.trigger_pulse(f"BLUR {st}")
            print(f"[VideoPlayer] Temporal Motion Blur: {st}")
            return True
        toggle_map = {
            win.K_g: ("show_grid", "GRID ON", "GRID OFF"),
            win.K_s: ("show_safe_zones", "SAFE ON", "SAFE OFF"),
            win.K_h: ("show_hud", "HUD ON", "HUD OFF"),
        }
        if key in toggle_map:
            attr, on_lbl, off_lbl = toggle_map[key]
            val = not getattr(self, attr)
            setattr(self, attr, val)
            self.trigger_pulse(on_lbl if val else off_lbl)
            return True
        proxy_map = {win.K_1: 1.0, win.K_KP1: 1.0, win.K_2: 0.5, win.K_KP2: 0.5, win.K_4: 0.25, win.K_KP4: 0.25}
        if key in proxy_map:
            self.set_proxy_scale(proxy_map[key])
            return True
        return False

    def _handle_nav_or_audio_key(self, key: int, mods: int) -> None:
        """Handles navigation, volume, loop, speed, and fullscreen shortcuts."""
        if key in (win.K_SPACE, win.K_k):
            self._toggle_play_pause()
            return
        if key in (win.K_r, win.K_HOME, win.K_0) and not (mods & win.KMOD_CTRL):
            self._step_to_frame(0, pause=False)
            self.trigger_pulse("PLAY")
            return
        if key == win.K_END:
            self._step_to_frame(self.total_frames - 1, pause=True)
            return
        if key in (win.K_LEFT, win.K_RIGHT):
            step = 1 if (mods & win.KMOD_SHIFT) else max(1, int(self.fps * 5))
            self._step_to_frame(self.current_frame + (-step if key == win.K_LEFT else step), pause=self.paused)
            return
        if key in (win.K_UP, win.K_DOWN):
            self.volume = min(1.0, self.volume + 0.1) if key == win.K_UP else max(0.0, self.volume - 0.1)
            self.muted = False if key == win.K_UP else self.muted
            if self.audio_enabled:
                win.audio_preview.set_volume(self.volume)
            return
        if key == win.K_m:
            self._toggle_mute()
        elif key == win.K_l:
            self.loop = not self.loop
        elif key in (win.K_f, win.K_F11):
            self._toggle_fullscreen()
        elif key in (win.K_LEFTBRACKET, win.K_RIGHTBRACKET):
            self._cycle_speed(-1 if key == win.K_LEFTBRACKET else 1, wrap=False)

    def _handle_keydown(self, key: int) -> bool:
        """Handles player keyboard shortcuts; returns False to signal exit."""
        if key in (win.K_ESCAPE, win.K_q):
            return False
        mods = win.window_manager.get_mods()
        if key == win.K_F5 or (key == win.K_r and (mods & win.KMOD_CTRL)):
            self.reload_scene()
            self._reset_playback_clock()
        elif key == win.K_b:
            self.precache_all_frames()
            self._reset_playback_clock()
        elif not self._handle_fx_or_view_key(key):
            self._handle_nav_or_audio_key(key, mods)
        return True

    def _dispatch_single_event(self, event: win.Event, buttons: Dict[str, Rect], track_x0: int, track_w: int, chrome_top: int) -> bool:
        """Handles a single queued window event; returns False if exit requested."""
        if event.type == win.QUIT:
            return False
        if event.type == win.VIDEORESIZE:
            rw, rh = max(1, event.w), max(1, event.h)
            if not self.is_fullscreen:
                self.win_w, self.win_h = rw, rh
                self._windowed_size = (rw, rh)
            self.window = win.window_manager.get_surface() or Surface(rw, rh, transparent=False)
            self.ui_surface = Surface(rw, rh, transparent=True)
            self._display_cache.clear()
        elif event.type == win.MOUSEBUTTONDOWN and event.button == 1:
            self.last_mouse_move_time = time.time()
            self._handle_mouse_down(event.pos, buttons, track_x0, track_w, chrome_top)
        elif event.type == win.MOUSEBUTTONUP and event.button == 1 and self.is_scrubbing:
            self.is_scrubbing = False
            if self._was_playing_before_scrub:
                self.paused = False
                self._sync_audio_at_playhead()
            self._reset_playback_clock()
        elif event.type == win.KEYDOWN:
            self.last_mouse_move_time = time.time()
            return self._handle_keydown(event.key)
        return True

    def _process_player_events(self, buttons: Dict[str, Rect], track_x0: int, track_w: int, chrome_top: int) -> bool:
        """Consumes queued window events with debounced mouse-motion scrubbing."""
        events = win.window_manager.poll_events()
        motion_events = [ev for ev in events if ev.type == win.MOUSEMOTION]
        if motion_events:
            last_m = motion_events[-1]
            self.last_mouse_move_time, self.mouse_pos = time.time(), last_m.pos
            if self.is_scrubbing:
                self.current_frame = int(round(max(0.0, min(1.0, (last_m.pos[0] - track_x0) / float(track_w))) * (self.total_frames - 1)))
                self._reset_playback_clock()
        return all(self._dispatch_single_event(ev, buttons, track_x0, track_w, chrome_top) for ev in events)
