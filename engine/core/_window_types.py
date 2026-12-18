"""Native GLFW window input event, display metadata, clock, and audio preview types."""

import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import List, Optional

__all__ = ["DisplayInfo", "Event", "FrameClock", "PreviewAudio"]


class Event:
    """Native window input event record."""

    def __init__(self, event_type: int, **attrs):
        """Initialize an input event with ``event_type`` and event attributes."""
        self.type = event_type
        self.__dict__.update(attrs)

    def __repr__(self) -> str:
        """Return developer summary string for this event."""
        attrs = ", ".join(f"{k}={v}" for k, v in self.__dict__.items() if k != "type")
        return f"<Event({self.type} {attrs})>"


class DisplayInfo:
    """Monitor resolution dimensions in pixels."""

    def __init__(self, width: int, height: int):
        """Store current display width and height in pixels."""
        self.current_w = int(width)
        self.current_h = int(height)


class FrameClock:
    """High-precision frame-pacing timer using sleep and spin refinement."""

    def __init__(self):
        """Initialize baseline frame timestamp."""
        self._last = time.perf_counter()
        self._fps = 30.0

    def tick(self, framerate: int = 0) -> int:
        """Advance clock and optionally pace execution to ``framerate`` Hz."""
        now = time.perf_counter()
        delta = now - self._last
        if framerate > 0:
            target = 1.0 / float(framerate)
            if delta < target:
                sleep_s = target - delta
                if sleep_s > 0.0015:
                    time.sleep(sleep_s - 0.001)
                while (time.perf_counter() - self._last) < target:
                    # Yield GIL cleanly so look-ahead background rendering continues uninterrupted.
                    time.sleep(0.0001)
                now = time.perf_counter()
                delta = now - self._last
        self._last = now
        self._fps = 1.0 / max(0.0001, delta)
        return int(round(delta * 1000.0))

    def get_fps(self) -> float:
        """Return the most recently measured frame rate in frames per second."""
        return self._fps


class PreviewAudio:
    """Subprocess-backed (ffplay) audio controller for interactive preview with headless fallback."""

    def __init__(self) -> None:
        """Initialize disconnected audio state and process pool."""
        self._ffplay: Optional[str] = None
        self._enabled: bool = False
        self._volume: float = 1.0
        self._paused: bool = False
        self._procs: List[subprocess.Popen] = []
        self._lock = threading.Lock()

    def _prune_locked(self) -> None:
        """Drop finished ffplay subprocess handles while holding _lock."""
        self._procs = [p for p in self._procs if p.poll() is None]

    def init(self) -> None:
        """Initialize preview audio controller when a desktop audio driver and ffplay exist."""
        with self._lock:
            self._ffplay = shutil.which("ffplay")
            has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY") or sys.platform in ("win32", "darwin"))
            is_dummy = os.environ.get("SDL_AUDIODRIVER", "").strip().lower() == "dummy"
            self._enabled = bool(self._ffplay and has_display and not is_dummy)
            self._paused = False

    def quit(self) -> None:
        """Shut down preview audio controller and terminate active sound processes."""
        self.stop()
        with self._lock:
            self._enabled = False

    def stop(self) -> None:
        """Stop all active preview sound channels immediately."""
        with self._lock:
            procs = self._procs
            self._procs = []
            self._paused = False
        for proc in procs:
            if proc.poll() is not None:
                continue
            try:
                if sys.platform != "win32":
                    proc.send_signal(signal.SIGCONT)
                proc.terminate()
                proc.wait(timeout=0.15)
            except (OSError, subprocess.SubprocessError):
                try:
                    proc.kill()
                except OSError:
                    pass

    def pause(self) -> None:
        """Pause active preview audio streams on POSIX systems."""
        with self._lock:
            self._paused = True
            self._prune_locked()
            if sys.platform == "win32":
                return
            for proc in self._procs:
                try:
                    proc.send_signal(signal.SIGSTOP)
                except OSError:
                    pass

    def unpause(self) -> None:
        """Resume paused preview audio streams on POSIX systems."""
        with self._lock:
            self._paused = False
            self._prune_locked()
            if sys.platform == "win32":
                return
            for proc in self._procs:
                try:
                    proc.send_signal(signal.SIGCONT)
                except OSError:
                    pass

    def set_volume(self, volume: float) -> None:
        """Set preview master volume clamped to [0.0, 1.0]."""
        self._volume = max(0.0, min(1.0, float(volume)))

    def play_sound(self, path: str, volume: float = 1.0, offset_sec: float = 0.0) -> None:
        """Launch non-blocking preview audio playback for ``path`` at ``offset_sec`` when enabled."""
        if not self._enabled or not self._ffplay or not path or not os.path.exists(path):
            return
        eff_vol = max(0, min(100, int(round(float(volume) * self._volume * 100.0))))
        if eff_vol <= 0:
            return
        cmd = [self._ffplay, "-nodisp", "-autoexit", "-loglevel", "quiet", "-volume", str(eff_vol)]
        if offset_sec > 0.02:
            cmd.extend(["-ss", f"{float(offset_sec):.3f}"])
        cmd.append(path)
        try:
            proc = subprocess.Popen(
                cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError):
            return
        with self._lock:
            self._prune_locked()
            self._procs.append(proc)
            if self._paused and sys.platform != "win32":
                try:
                    proc.send_signal(signal.SIGSTOP)
                except OSError:
                    pass
